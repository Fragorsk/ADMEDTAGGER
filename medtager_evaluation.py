import os
import time
import torch
import evaluate
import numpy as np
import pandas as pd

from tqdm import tqdm
from torch.utils.data import DataLoader
from datasets import Dataset
from transformers import AutoTokenizer, DataCollatorWithPadding, AutoModelForSequenceClassification

# model_path = "polish-roberta-large-v2_usg_class_weights_grad_acc_1_bs_128_lr_1e-05_2024-09-23/checkpoint-600/"

def get_dataset(train_filename, test_filename):
    train_df = pd.read_csv(train_filename, delimiter=";", header=0)
    test_df = pd.read_csv(test_filename, delimiter=";", header=0)
    
    train_df = train_df.dropna()
    test_df = test_df.dropna()

    train_labels = train_df["label"].drop_duplicates().tolist()
    test_labels = test_df["label"].drop_duplicates().tolist()
    # train_labels.extend(test_labels)

    num_labels = len(train_labels)

    id2labels = {}

    for label_id in train_labels:
        row_idx = test_df[test_df["label"] == label_id].index[0]
        label_name = test_df["label_name"][row_idx]
        # print(label_name)
        id2labels[label_id] = label_name

    test_data = Dataset.from_pandas(test_df)#.remove_columns("label_name")

    return test_data, num_labels, id2labels


def evaluate_model(model_path, dataset_name, max_cutoff_len = 512):
    model_name = model_path.split("_")[0]
    test_dataset_name = dataset_name.split("_")[0]

    output_filename = "_".join(model_path.split("/"))

    test_data, num_labels, id2labels = get_dataset(f"data/labels/{dataset_name}_train_data.csv", f"data/labels/{test_dataset_name}_test_data.csv")
    # print(num_labels)

    model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=num_labels)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model.eval()

    pred_results = {"Text": [], "Pred_ID": [], "Pred_Label": [], "GT_ID": [], "GT_Label": []}

    # for test_sample, i in zip(test_data, tqdm(range(len(test_data)))):
    for i in tqdm(range(len(test_data))):
        # print(f"Sample {i} ...")
        input_text = test_data["text"][i]
        gt_id = test_data["label"][i]
        gt_label = test_data["label_name"][i]

        inputs = tokenizer(input_text, return_tensors="pt", max_length=max_cutoff_len, truncation=True)
        # inputs = tokenizer(input_text, 'padding=True', 'truncation=True', return_tensors="pt")

        with torch.no_grad():
            logits = model(**inputs).logits

        pred_label_id = logits.argmax().item()
        pred_label = id2labels[pred_label_id]

        pred_results["Text"].append(input_text)

        pred_results["Pred_ID"].append(pred_label_id)
        pred_results["Pred_Label"].append(pred_label)

        pred_results["GT_ID"].append(gt_id)
        pred_results["GT_Label"].append(gt_label)        


    pred_results_df = pd.DataFrame(pred_results)

    if not os.path.exists("tag_results"):
        os.mkdir("tag_results")

    pred_results_df.to_csv(f"tag_results/{output_filename}.csv", sep=";", columns=list(pred_results_df.keys()), index=False)


def evaluate_medtager(predictions_dataset, validation_dataset):
    validation_df = pd.read_csv(validation_dataset, delimiter=";", header=0)
    predictions_df = pd.read_csv(predictions_dataset, delimiter=";", header=0)

    rouge = evaluate.load('rouge')
    input_texts_df = validation_df["Full text"].drop_duplicates()

    all_corr = 0
    pred_texts = []
    gt_texts = []

    for idx in input_texts_df.index:
        gt_labels = validation_df[validation_df["Full text"] == input_texts_df[idx]]["label"].to_list()
        pred_labels = predictions_df[predictions_df["Full text"] == input_texts_df[idx]]["label"].to_list()
        
        if sorted(pred_labels) == sorted(gt_labels):
            # print(pred_labels)
            # print(gt_labels)

            gt_texts.extend(sorted(validation_df[validation_df["Full text"] == input_texts_df[idx]]["Annotated Text"].to_list()))
            pred_texts.extend(sorted(predictions_df[predictions_df["Full text"] == input_texts_df[idx]]["Annotated Text"].to_list()))

            all_corr += 1

    acc = all_corr / len(input_texts_df.index)

    rouge_score = rouge.compute(predictions=pred_texts, references=gt_texts)
    print(f"Accuracy: {acc}")
    print(f"ROUGE:\n{rouge_score}")


# test_data, num_labels, id2labels = get_dataset("data/labels/usg_train_data.csv", "data/labels/usg_test_data.csv")
# print(id2labels)
# evaluate_medtager("data/labels/wywiad_label_studio_labels_Bielik-11B-v2.3.csv", "data/labels/wywiad_label_studio_data.csv")
# evaluate_medtager("data/labels/wywiad_label_studio_labels_llama3.1-8B.csv", "data/labels/wywiad_label_studio_data.csv")


# DistilBERT evaluation
# evaluate_model("distilbert-base-multilingual-cased_onkologia_grad_acc_1_bs_512_lr_1e-06_2025-10-25/checkpoint-11160", "onkologia", max_cutoff_len = 512)
# evaluate_model("../../ADMEDVOICE/admedvoice_openllama/distilbert-base-multilingual-cased_echo_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-06/checkpoint-2400", "echo", max_cutoff_len = 512)
# evaluate_model("../../ADMEDVOICE/admedvoice_openllama/distilbert-base-multilingual-cased_patomorfologia_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-06/checkpoint-1800", "patomorfologia", max_cutoff_len = 512)
# evaluate_model("../../ADMEDVOICE/admedvoice_openllama/distilbert-base-multilingual-cased_usg_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-10-28/checkpoint-8300", "usg", max_cutoff_len = 512)
evaluate_model("../../ADMEDVOICE/admedvoice_openllama/distilbert-base-multilingual-cased_wywiad_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-03/checkpoint-3600", "wywiad", max_cutoff_len = 512)

# HerBERT evaluation
# evaluate_model("herbert-base-cased_usg_grad_acc_1_bs_512_lr_1e-06_2025-10-19/checkpoint-1330", "usg", max_cutoff_len = 514)
# evaluate_model("herbert-base-cased_wywiad_grad_acc_1_bs_512_lr_1e-06_2025-10-19/checkpoint-291", "wywiad", max_cutoff_len = 514)
# evaluate_model("herbert-base-cased_patomorfologia_grad_acc_1_bs_512_lr_1e-06_2025-10-19/checkpoint-528", "patomorfologia", max_cutoff_len = 514)
# evaluate_model("herbert-base-cased_echo_grad_acc_1_bs_512_lr_1e-06_2025-10-21/checkpoint-616", "echo", max_cutoff_len = 514)
# evaluate_model("herbert-base-cased_onkologia_grad_acc_1_bs_512_lr_1e-06_2025-10-26/checkpoint-12090", "onkologia", max_cutoff_len = 514)

# BioBERT evaluation
# evaluate_model("biobert-base-cased-v1.1_usg_grad_acc_1_bs_512_lr_1e-06_2025-10-19/checkpoint-1344", "usg", max_cutoff_len = 512)
# evaluate_model("biobert-base-cased-v1.1_wywiad_grad_acc_1_bs_512_lr_1e-06_2025-10-19/checkpoint-276", "wywiad", max_cutoff_len = 512)
# evaluate_model("biobert-base-cased-v1.1_patomorfologia_grad_acc_1_bs_512_lr_1e-06_2025-10-19/checkpoint-546", "patomorfologia", max_cutoff_len = 512)
# evaluate_model("biobert-base-cased-v1.1_echo_grad_acc_1_bs_512_lr_1e-06_2025-10-21/checkpoint-693", "echo", max_cutoff_len = 512)
# evaluate_model("biobert-base-cased-v1.1_onkologia_grad_acc_1_bs_512_lr_1e-06_2025-10-26/checkpoint-14508", "onkologia", max_cutoff_len = 512)