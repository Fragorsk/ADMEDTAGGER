import os
import time
import argparse

import torch
import pandas as pd
import transformers
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

# ============================================================
#  UTYLITY: POMIAR CZASU I VRAM
# ============================================================
def measure_gpu_inference(fn, *args, **kwargs):
    """
    Uruchamia fn(*args, **kwargs) mierząc:
      - czas ścienny (wall time)
      - zużycie VRAM (peak) na każdej dostępnej karcie GPU

    Zwraca: (result, elapsed_seconds, vram_dict)
    vram_dict: { "cuda:0": MB, "cuda:1": MB, ... } lub {} jeśli brak CUDA.
    """
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        # wyczyść statystyki dla każdego urządzenia
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)
        torch.cuda.synchronize()

    start = time.perf_counter()
    result = fn(*args, **kwargs)
    if use_cuda:
        torch.cuda.synchronize()
    end = time.perf_counter()

    elapsed = end - start
    vram_usage = {}
    if use_cuda:
        for i in range(torch.cuda.device_count()):
            peak_bytes = torch.cuda.max_memory_allocated(i)
            vram_usage[f"cuda:{i}"] = peak_bytes / (1024 ** 2)  # MB

    return result, elapsed, vram_usage


# ============================================================
#  CZĘŚĆ LLAMA (na podstawie llama3_medtager.py)
# ============================================================

LLAMA_MODEL_PATH = "meta-llama/Meta-Llama-3.1-70B-Instruct"


def create_llama_prompt_messages(dataset: str):
    """
    Kopia logiki z create_prompt() z llama3_medtager.py:
    - wczytanie wszystkich labeli z tag_outputs/{dataset}_test.csv
    - wczytanie template + przykłady
    - zbudowanie system_prompt + pusty user
    """
    labels = ", ".join(
        pd.read_csv(
            f"tag_outputs/{dataset}_test.csv",
            delimiter=";",
            header=0
        )["Label"].unique()
    )
    with open(f"templates/{dataset}_prompt_template_llama.txt") as f1:
        prompt_template = f1.read()
    with open(f"tag_outputs/{dataset}_examples_llama.txt") as f2:
        prompt_example = f2.read()

    system_prompt = (
        prompt_template
        .replace('[[LABELS]]', labels)
        .replace('[[EXAMPLE]]', prompt_example)
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": ""},
    ]
    return messages


def get_single_llama_text_sample(dataset: str, start_index: int = 0) -> str:
    """
    Upraszcza logikę z głównej pętli w llama3_medtager.py:
    - wczytuje data/teksty/{dataset}.csv
    - usuwa duplikaty tekstów
    - zwraca pierwszy tekst po deduplikacji, zaczynając od start_index
    """
    full_dataset_df = pd.read_csv(
        f"data/teksty/{dataset}.csv",
        delimiter=";",
        header=0
    )

    dataset_df = full_dataset_df.iloc[start_index:]
    if dataset == "onkologia":
        dedup_dataset_df = dataset_df["Full text"].drop_duplicates()
    else:
        dedup_dataset_df = dataset_df["tresc"].drop_duplicates()
    final_dataset_df = full_dataset_df.iloc[dedup_dataset_df.index]

    # bierzemy pierwszy indeks z final_dataset_df
    first_ind = final_dataset_df.index[0]
    if dataset == "onkologia":
        text = dataset_df["Full text"][first_ind]
    else:
        text = dataset_df["tresc"][first_ind]
        
    return text


def build_llama_pipeline():
    """
    Tworzy pipeline tak jak w llama3_medtager.py, z device_map='auto'
    """
    model_path = LLAMA_MODEL_PATH
    pipe = transformers.pipeline(
        "text-generation",
        model=model_path,
        model_kwargs={"torch_dtype": torch.bfloat16},
        device_map="auto",
    )
    return pipe


def run_single_llama_inference(start_index: int = 0, max_new_tokens: int = 512):
    """
    Wykonuje JEDNĄ inferencję LLaMA:
    - tworzy pipeline
    - buduje prompt na bazie templates + examples
    - wstawia pojedynczy tekst
    - mierzy czas + VRAM
    """

    # 1. Pipeline
    llama_pipeline = build_llama_pipeline()
    terminators = [
        llama_pipeline.tokenizer.eos_token_id,
        llama_pipeline.tokenizer.convert_tokens_to_ids("<|eot_id|>")
    ]

    results = {"Clinical Type": [], "VRAM Usage": [], "Inference time": []}
    for dataset in ["echo", "wywiad", "usg", "patomorfologia", "onkologia"]:
        print(f"=== LLaMA inference dla dataset='{dataset}', start_index={start_index} ===")
        results["Clinical Type"].append(dataset)
        # 2. Tekst wejściowy (po logice deduplikacji z oryginalnego skryptu)
        text = get_single_llama_text_sample(dataset, start_index)

        # 3. Prompt jako chat
        messages = create_llama_prompt_messages(dataset)
        messages[1]["content"] = "Dokonaj adnotacji następujacego tekstu: " + text

        prompt = llama_pipeline.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        print(f"Długość promptu (znaki): {len(prompt)}")

        def _inference():
            return llama_pipeline(
                prompt,
                max_new_tokens=max_new_tokens,
                eos_token_id=terminators,
                temperature=0.0,
                do_sample=False,
            )

        outputs, elapsed, vram_usage = measure_gpu_inference(_inference)

        results["Inference time"].append(elapsed)
        # prosty postprocessing jak w oryginalnym kodzie
        generated = outputs[0]["generated_text"]
        # jeżeli jest separator "<|end_header_id|>", bierzemy część po nim
        if "<|end_header_id|>" in generated:
            generated_clean = generated.split("<|end_header_id|>")[-1].strip()
        else:
            generated_clean = generated.strip()

        print("\n--- WYNIK LLaMA ---")
        print(f"Czas inferencji: {elapsed:.4f} s")
        if vram_usage:
            all_vram_usage = 0
            for dev, mb in vram_usage.items():
                all_vram_usage += mb
                print(f"Peak VRAM {dev}: {mb:.2f} MB")

            results["VRAM Usage"].append(all_vram_usage)
        else:
            print("Brak CUDA – nie mierzę VRAM, tylko czas CPU.")
        # print("\nFragment wygenerowanej odpowiedzi:")
        # print(generated_clean[:500])  # tylko kawałek żeby nie zalać logów

    results_df = pd.DataFrame(results)
    results_df.to_latex("latex_tabels/llm_inference_metrics.tex", float_format="%.2f", index=False)
    # return {
    #     "elapsed": elapsed,
    #     "vram_mb": vram_usage,
    #     "output": generated_clean,
    #     "input_text": text,
    # }


# ============================================================
#  CZĘŚĆ BERT/ROBERTA (na podstawie medtager_evaluation.py)
# ============================================================

def get_dataset_for_classifier(train_filename: str, test_filename: str):
    """
    Prawie 1:1 skopiowane z get_dataset() z medtager_evaluation.py,
    tylko zwracamy to, czego faktycznie potrzebujemy.
    """
    train_df = pd.read_csv(train_filename, delimiter=";", header=0)
    test_df = pd.read_csv(test_filename, delimiter=";", header=0)

    train_df = train_df.dropna()
    test_df = test_df.dropna()

    train_labels = train_df["label"].drop_duplicates().tolist()
    test_labels = test_df["label"].drop_duplicates().tolist()

    num_labels = len(train_labels)
    id2labels = {}

    for label_id in train_labels:
        row_idx = test_df[test_df["label"] == label_id].index[0]
        label_name = test_df["label_name"][row_idx]
        id2labels[label_id] = label_name

    test_data = Dataset.from_pandas(test_df)
    return test_data, num_labels, id2labels


# def run_single_classifier_inference(model_path: str, max_cutoff_len: int = 512):
def run_single_classifier_inference():
    """
    Wykonuje inferencję modelu klasyfikacyjnego (np. DistilBERT, HerBERT, BioBERT)
    dla wszystkich wierszy z tym samym pierwszym tekstem wejściowym:

    - wczytuje dane z pretags_results/{dataset_name}_tags.csv
    - znajduje wszystkie wiersze z tym samym "Input Text" (pierwszym tekstem)
    - wykonuje inferencję batch lub w pętli dla wszystkich tych wierszy
    - mierzy czas + VRAM GPU całej operacji
    """
    model_paths = {
        "distilbert": {
                "echo": "models/distilbert-base-multilingual-cased_echo_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-06/checkpoint-2400",
                "wywiad": "models/distilbert-base-multilingual-cased_wywiad_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-03/checkpoint-3600",
                "usg": "models/distilbert-base-multilingual-cased_usg_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-10-28/checkpoint-8300",
                "patomorfologia": "models/distilbert-base-multilingual-cased_patomorfologia_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-06/checkpoint-1800",
                "onkologia": "models/distilbert-base-multilingual-cased_onkologia_grad_acc_1_bs_512_lr_1e-06_2025-10-25/checkpoint-11160"
        },
        "biobert": {
                "echo": "models/biobert-base-cased-v1.1_echo_grad_acc_1_bs_512_lr_1e-06_2025-10-21/checkpoint-693",
                "wywiad": "models/biobert-base-cased-v1.1_wywiad_grad_acc_1_bs_512_lr_1e-06_2025-10-19/checkpoint-276",
                "usg": "models/biobert-base-cased-v1.1_usg_grad_acc_1_bs_512_lr_1e-06_2025-10-19/checkpoint-1344",
                "patomorfologia": "models/biobert-base-cased-v1.1_patomorfologia_grad_acc_1_bs_512_lr_1e-06_2025-10-19/checkpoint-546",
                "onkologia": "models/biobert-base-cased-v1.1_onkologia_grad_acc_1_bs_512_lr_1e-06_2025-10-26/checkpoint-14508"
        },
        "herbert": {
                "echo": "models/herbert-base-cased_echo_grad_acc_1_bs_512_lr_1e-06_2025-10-21/checkpoint-616",
                "wywiad": "models/herbert-base-cased_wywiad_grad_acc_1_bs_512_lr_1e-06_2025-10-19/checkpoint-291",
                "usg": "models/herbert-base-cased_usg_grad_acc_1_bs_512_lr_1e-06_2025-10-19/checkpoint-1330",
                "patomorfologia": "models/herbert-base-cased_patomorfologia_grad_acc_1_bs_512_lr_1e-06_2025-10-19/checkpoint-528",
                "onkologia": "models/herbert-base-cased_onkologia_grad_acc_1_bs_512_lr_1e-06_2025-10-26/checkpoint-12090"
        }
    }
    
    results = {"Model":[], "Clinical Type": [], "VRAM Usage": [], "Inference time": []}
    for model_name, max_cutoff_len in zip(["distilbert", "biobert", "herbert"], [512, 512, 514]):
        for dataset_name in ["echo", "wywiad", "usg", "patomorfologia", "onkologia"]:
            results["Model"].append(model_name)
            results["Clinical Type"].append(dataset_name)
            # Wczytanie danych z pretags_results
            csv_path = f"pretags_results/{dataset_name}_tags.csv"
            df = pd.read_csv(csv_path, delimiter=";", header=0)
            
            model_path = model_paths[model_name][dataset_name]
            print(f"=== Classifier inference dla modelu='{model_path}', dataset='{dataset_name}' ===")
            # Znajdź pierwszy unikalny "Input Text"
            first_input_text = df["Input Text"].iloc[0]

            # Znajdź wszystkie wiersze z tym samym "Input Text"
            same_input_mask = df["Input Text"] == first_input_text
            same_input_df = df[same_input_mask].copy()

            print(f"Znaleziono {len(same_input_df)} wierszy z tym samym tekstem wejściowym")
            print(f"Fragment tekstu wejściowego: {first_input_text[:100]}...")

            # Przygotuj etykiety (Labels to nazwy kategorii)
            # Musimy stworzyć mapowanie label_name -> label_id
            # unique_labels = same_input_df["Labels"].unique()
            unique_labels = pd.read_csv(f"tag_outputs/{dataset_name}_test.csv", delimiter=";", header=0)["Label"].unique()
            label2id = {label: idx for idx, label in enumerate(sorted(unique_labels))}
            id2label = {idx: label for label, idx in label2id.items()}
            num_labels = len(unique_labels)

            print(f"Liczba unikalnych etykiet: {num_labels}")
            print(f"Etykiety: {list(id2label.values())}")

            # model + tokenizer
            model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=num_labels)
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model.eval()

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)

            # Przygotuj teksty do inferencji - każdy wiersz zawiera "Annotated Text"
            # który jest fragmentem do klasyfikacji
            annotated_texts = same_input_df["Annotated Text"].tolist()
            gt_labels = same_input_df["Labels"].tolist()

            print(f"Przykładowe zaannotowane teksty:")
            for i, text in enumerate(annotated_texts[:3]):
                print(f"  [{i}] {gt_labels[i]}: {text[:80]}...")

            def _batch_inference():
                """
                Wykonuje inferencję batch dla wszystkich zaannotowanych tekstów
                """
                # Tokenizacja batch
                inputs = tokenizer(
                    annotated_texts,
                    return_tensors="pt",
                    max_length=max_cutoff_len,
                    truncation=True,
                    padding=True,
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}

                # Forward pass
                with torch.no_grad():
                    outputs = model(**inputs)
                    logits = outputs.logits

                # Predykcje
                pred_label_ids = logits.argmax(dim=1).cpu().tolist()
                pred_labels = [id2label[pred_id] for pred_id in pred_label_ids]

                return {
                    "pred_label_ids": pred_label_ids,
                    "pred_labels": pred_labels,
                }

            # Wykonaj inferencję z pomiarem
            result, elapsed, vram_usage = measure_gpu_inference(_batch_inference)

            results["Inference time"].append(elapsed)
            print("\n--- WYNIK CLASSIFIER (BATCH) ---")
            print(f"Liczba przetworzonych próbek: {len(annotated_texts)}")
            print(f"Czas inferencji: {elapsed:.4f} s")
            print(f"Średni czas na próbkę: {elapsed / len(annotated_texts):.4f} s")

            if vram_usage:
                total_vram = 0
                for dev, mb in vram_usage.items():
                    total_vram += mb
                    print(f"Peak VRAM {dev}: {mb:.2f} MB")
                print(f"Całkowite zużycie VRAM: {total_vram:.2f} MB")
                results["VRAM Usage"].append(total_vram / 1024)
            else:
                print("Brak CUDA – nie mierzę VRAM, tylko czas CPU.")

            # Porównaj predykcje z ground truth
            print("\n--- PORÓWNANIE PREDYKCJI ---")
            correct = 0
            for i, (gt_label, pred_label) in enumerate(zip(gt_labels, result["pred_labels"])):
                match = "✓" if gt_label == pred_label else "✗"
                print(f"  [{i}] GT: {gt_label:30s} | PRED: {pred_label:30s} {match}")
                if gt_label == pred_label:
                    correct += 1

            accuracy = correct / len(gt_labels) if len(gt_labels) > 0 else 0
            print(f"\nDokładność: {correct}/{len(gt_labels)} = {accuracy:.2%}")

            # return {
            #     "elapsed": elapsed,
            #     "vram_mb": vram_usage,
            #     "num_samples": len(annotated_texts),
            #     "avg_time_per_sample": elapsed / len(annotated_texts),
            # }
    results_df = pd.DataFrame(results)
    results_df.to_latex("latex_tabels/classifier_inference_metrics.tex", float_format="%.2f", index=False)


# ============================================================
#  MAIN / CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Pomiar czasu i VRAM dla LLaMA i klasyfikatora BERT.")
    parser.add_argument(
        "--task",
        choices=["llama", "classifier", "both"],
        default="both",
        help="Co mierzyć: tylko LLaMA, tylko classifier, czy oba."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="onkologia",
        help="Nazwa zbioru (dla LLaMA: data/teksty/{dataset}.csv, templates, tag_outputs; dla classifier: {dataset}_train_data.csv)."
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Początkowy indeks w zbiorze LLaMA (jak w oryginalnym skrypcie)."
    )
    parser.add_argument(
        "--llama_max_new_tokens",
        type=int,
        default=512,
        help="Maksymalna liczba nowych tokenów generowanych przez LLaMA (dla pomiaru)."
    )
    parser.add_argument(
        "--classifier_model_path",
        type=str,
        default="../../ADMEDVOICE/admedvoice_openllama/distilbert-base-multilingual-cased_wywiad_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-03/checkpoint-3600",
        help="Ścieżka do modelu klasyfikacyjnego (jak w medtager_evaluation.py)."
    )
    parser.add_argument(
        "--classifier_max_len",
        type=int,
        default=512,
        help="Maksymalna długość sekwencji wejściowej dla klasyfikatora."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.task in ["llama", "both"]:
        run_single_llama_inference(
            # dataset=args.dataset,
            start_index=args.start,
            max_new_tokens=args.llama_max_new_tokens,
        )

    if args.task in ["classifier", "both"]:
        run_single_classifier_inference(
            # model_path=args.classifier_model_path,
            # dataset_name=args.dataset,
            # max_cutoff_len=args.classifier_max_len,
        )


if __name__ == "__main__":
    main()
