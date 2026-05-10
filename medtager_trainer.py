import os
import torch
import torch.nn as nn
import wandb
import argparse
import datetime
import evaluate
import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict
from datasets import load_dataset, DatasetDict, Dataset
from transformers import AutoTokenizer, DataCollatorWithPadding, AutoModelForSequenceClassification, TrainingArguments, Trainer

f1_score = evaluate.load("f1")

class CustomTrainer(Trainer):
    def __init__(self, class_weights, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
        labels = inputs.pop("labels")
        # forward pass
        outputs = model(**inputs)
        logits = outputs.get("logits")
        # compute custom loss (suppose one has 2 labels with different weights)
        loss_fct = nn.CrossEntropyLoss(weight=torch.tensor(self.class_weights, dtype=torch.float, device=model.device))
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

# @dataclass
# class Config:
#     model: str
#     data_dir: str
#     out_dir: str
#     batch_size: int = 128
#     grad_acc_steps: int = 1
#     num_epochs: int = 100
#     max_steps: int = 10000
#     warmup_steps: int = 0
#     learning_rate: float = 1e-6
#     save_total_limit: int = 3
#     save_eval_steps: int = 100

#     def finalize(self):
#         os.makedirs(self.out_dir, exist_ok=True)    

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="distilbert", type=str, help="Type of model distilbert|herbert|biobert")
    parser.add_argument("--dataset", default="usg", type=str, help="Type of dataset")
    parser.add_argument("--batch_size", default=512, type=int, help="batch size")
    parser.add_argument("--grad_acc_steps", default=1, type=int, help="gradient accumulation steps")
    parser.add_argument("--num_epochs", default=100, type=int, help="# of epochs")
    parser.add_argument("--max_steps", default=-1, type=int, help="maximal # of steps for the training")
    parser.add_argument("--warmup_steps", default=0, type=int, help="")
    parser.add_argument("--learning_rate", default=1e-6, type=float)
    # parser.add_argument("--generation_max_length", default=225, type=int, help="max. length of generation")
    parser.add_argument("--save_total_limit", default=3, type=int, help="# of checkpoints saved from a training")
    parser.add_argument("--save_eval_steps", default=100, type=int, help="# steps for evaluation and saving models")
    parser.add_argument("--logging_steps", default=1, type=int)
    # parser.add_argument("--deepspeed", default=None, help="deepspeed config")
    # parser.add_argument("--local_rank", type=int, default=0)

    args = parser.parse_args()
    return args

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    # print(f"Predictions array: {predictions[0]}")
    predictions = np.argmax(predictions, axis=1)

    # print(f"Predictions: {predictions[0]}")
    # print("\n---------------------------------------------------\n")
    # print(f"Labels: {labels[0]}")

    return f1_score.compute(predictions=predictions, references=labels, average='weighted')


def get_dataset(train_filename, test_filename):
    # dataset = load_dataset("csv", data_files={"train": train_filename, "test": test_filename}, delimiter=';')

    train_df = pd.read_csv(train_filename, delimiter=";", header=0)
    test_df = pd.read_csv(test_filename, delimiter=";", header=0)
    
    train_df = train_df.dropna()
    test_df = test_df.dropna()

    train_labels = train_df["label"].drop_duplicates().tolist()
    test_labels = test_df["label"].drop_duplicates().tolist()
    train_labels.extend(test_labels)

    num_labels = len(set(train_labels))

    train_labels = train_df["label"].drop_duplicates().tolist()
    print(f"num_labels = {num_labels}")
    print(f"train_labels = {train_labels}")
    print(f"test_labels = {test_labels}")

    dataset = DatasetDict()
    # print(train_labels)
    # print(min(train_labels))
    # print(max(train_labels))
    # dataset["train"] = Dataset.from_pandas(train_df).remove_columns(["__index_level_0__", "label_name"])
    if "label_name" in train_df.columns:
        dataset["train"] = Dataset.from_pandas(train_df).remove_columns("label_name")
        dataset["test"] = Dataset.from_pandas(test_df).remove_columns("label_name")
    else:
        dataset["train"] = Dataset.from_pandas(train_df)
        dataset["test"] = Dataset.from_pandas(test_df)       

    class_weights = []

    for label_id in range(num_labels):
        class_occ = train_df["label"].value_counts()[label_id]
        class_weight = len(train_df.index) / (num_labels*class_occ)
        class_weights.append(class_weight)

    return dataset, num_labels, class_weights


if __name__ == "__main__":
    args = parse_arguments()

    if args.model == "distilbert":
        model_type = "distilbert-base-multilingual-cased"
        tokenizer = AutoTokenizer.from_pretrained(model_type)
        max_cutoff_len = 512 # distilbert-base-multilingual-cased
    elif args.model == "herbert":
        model_type = "allegro/herbert-base-cased"
        tokenizer = AutoTokenizer.from_pretrained(model_type)
        max_cutoff_len = 514 # allegro/herbert-base-cased
    elif args.model == "biobert":
        model_type = "dmis-lab/biobert-base-cased-v1.1"
        tokenizer = AutoTokenizer.from_pretrained(model_type)
        max_cutoff_len = 512 # dmis-lab/biobert-base-cased-v1.1
    else:
        raise SystemExit("Wrong --model argument - no such BERT model found!")
    
    dataset_type = args.dataset
    test_dataset_type = dataset_type.split("_")[0]

    run_name = model_type.split("/")[-1] + "_" + dataset_type + f"_grad_acc_{args.grad_acc_steps}" + f"_bs_{args.batch_size}" +  f"_lr_{args.learning_rate}" + "_" + str(datetime.date.today())

    wandb.init(project=model_type.split("/")[-1] + "_" + dataset_type, name=run_name)

    medical_dataset, num_labels, class_weights = get_dataset(f"data/labels/{dataset_type}_train_data.csv", f"data/labels/{test_dataset_type}_test_data.csv")

    def preprocess_function(examples):
        return tokenizer(examples["text"], padding="max_length", max_length=max_cutoff_len, truncation=True)

    id2label = {0: "NEGATIVE", 1: "POSITIVE"}
    label2id = {"NEGATIVE": 0, "POSITIVE": 1}

    tokenized_medical_dataset = medical_dataset.map(preprocess_function, batched=True, num_proc=24)

    # print(tokenized_medical_dataset)

    # print("Len of the input text (0 idx)", len(tokenized_medical_dataset["train"]["text"][0]))
    # print("Len of the tokenized input text (0 idx)", len(tokenized_medical_dataset["train"]["input_ids"][0]))
    # print(tokenized_medical_dataset["train"]["attention_mask"][0])
    # print(max([len(tokenized_medical_dataset["train"]["input_ids"][i]) for i in range(len(tokenized_medical_dataset["train"]["input_ids"]))]))
    # print(min([len(tokenized_medical_dataset["train"]["input_ids"][i]) for i in range(len(tokenized_medical_dataset["train"]["input_ids"]))]))

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)


    # print(data_collator(tokenized_medical_dataset["train"]["input_ids"][0]))

    model = AutoModelForSequenceClassification.from_pretrained(model_type, num_labels=num_labels)#, id2label=id2label, label2id=label2id)

    # model.config.forced_decoder_ids = None
    # model.config.suppress_tokens = []
    # model.config.dropout = 0.1

    # model_cfg = Config()

    training_args = TrainingArguments(
            output_dir="./" + run_name,  # change to a repo name of your choice
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_acc_steps,  # increase by 2x for every 2x decrease in batch size
            learning_rate=args.learning_rate,
            # warmup_steps=args.warmup_steps, # default to 0
            max_steps=args.max_steps,
            num_train_epochs=args.num_epochs,
            gradient_checkpointing=True,
            fp16=True,
            eval_strategy="epoch",
            save_strategy="best",
            logging_strategy="epoch",
            per_device_eval_batch_size=args.batch_size // 2,
            save_total_limit=args.save_total_limit,
            # save_steps=args.save_eval_steps,
            # eval_steps=args.save_eval_steps,
            # logging_steps=args.logging_steps,
            # report_to=["none"],
            report_to=["wandb"],
            skip_memory_metrics=True,
            load_best_model_at_end=True,
            greater_is_better=True,
            metric_for_best_model="f1",
            push_to_hub=False,  # if one does not want to upload the model checkpoints to the Hub, set False
    )

    trainer = CustomTrainer(
        model=model,
        class_weights=class_weights,
        args=training_args,
        train_dataset=tokenized_medical_dataset["train"],
        eval_dataset=tokenized_medical_dataset["test"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()