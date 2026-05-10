import os
import torch
import argparse
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers

model_path = "meta-llama/Meta-Llama-3.1-70B-Instruct"

pipeline = transformers.pipeline(
    "text-generation",
    model=model_path,
    model_kwargs={"torch_dtype": torch.bfloat16},
    device_map="auto",
)

terminators = [
    pipeline.tokenizer.eos_token_id,
    pipeline.tokenizer.convert_tokens_to_ids("<|eot_id|>")
]


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="onkologia", type=str, help="Type of dataset")
    parser.add_argument("--start", default=0, type=int, help="Start index in a dataset")
    args = parser.parse_args()
    return args


def create_prompt(dataset):
    # labels = ", ".join(pd.read_csv(f"tag_outputs/{dataset}_test.csv", delimiter=";", header=0, names=["Label", "Text"])["Label"].unique())
    labels = ", ".join(pd.read_csv(f"tag_outputs/{dataset}_test.csv", delimiter=";", header=0)["Label"].unique())
    f1 = open(f"templates/{dataset}_prompt_template_llama.txt")
    prompt_template = f1.read()
    ### Prompt with all examples is too long for context length!!!!!!
    f2 = open(f"tag_outputs/{dataset}_examples_llama.txt")
    prompt_example = f2.read()
    system_prompt = prompt_template.replace('[[LABELS]]', labels).replace('[[EXAMPLE]]', prompt_example)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": ""},
    ]
    # full_prompt = prompt
    f1.close()
    f2.close()

    return messages


args = parse_arguments()

os.makedirs("llm_pretags_outputs", exist_ok=True)

full_dataset_df = pd.read_csv(f"data/teksty/{args.dataset}.csv", delimiter=";", header=0)
# dataset_df = pd.read_csv("data/teksty/wywiad-nadcisnienie.csv", delimiter=";", header=0)
output_file = f"llm_pretags_outputs/{args.dataset}_Llama3.1-70B.csv"

inputs = []
list_outputs = []

messages = create_prompt(args.dataset)
start_point = args.start

dataset_df = full_dataset_df.iloc[start_point:]
dedup_dataset_df = dataset_df['Full text'].drop_duplicates()
final_dataset_df = full_dataset_df.iloc[dedup_dataset_df.index]

for ind in final_dataset_df.index[:5000]:

    text = dataset_df['Full text'][ind]
    # Append a text
    inputs.append(text)

    messages[1]["content"] = "Dokonaj adnotacji następujacego tekstu: " + text

    prompt = pipeline.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    print(len(prompt))
    outputs = pipeline(
        prompt,
        max_new_tokens=2048,
        eos_token_id=terminators,
        temperature=0,
        do_sample=False
    )

    # print(outputs[0]["generated_text"])
    # break
    # Append an output - tags from a model
    list_outputs.append(outputs[0]["generated_text"].split("<|end_header_id|>")[-1])

    if ind % 100 == 0:
        print(f"##################### (Sample no. == {ind}) Saving data batch to the file #####################")
        result_df = pd.DataFrame({
            "Text": inputs,
            "Output": list_outputs,
        })
        if not os.path.exists(output_file):
            result_df.to_csv(output_file, sep=";", columns=list(result_df.keys()), index=False)
        else:
            result_df.to_csv(output_file, sep=";", mode='a', index=False, header=False)

        inputs = []
        list_outputs = []

result_df.to_csv(output_file, sep=";", mode='a', index=False, header=False)