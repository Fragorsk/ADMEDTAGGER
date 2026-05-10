import os
import re
import csv
import math
import glob

# import evaluate_llama
import pandas
import numpy as np
import pandas as pd

from matplotlib import pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, confusion_matrix, ConfusionMatrixDisplay

from datasets import load_dataset, Dataset, DatasetDict, Audio


def prepareDataset():
    admed_pd = pd.read_csv("metadata/Whisper_admed_all_predictions.csv", delimiter=";", header=0, names=['Mistakes', 'Original'])

    test_admed_pd = admed_pd.sample(frac=0.1)
    train_admed_pd = admed_pd.drop(index=test_admed_pd.index)
    val_admed_pd = train_admed_pd.sample(frac=0.1)
    train_admed_pd = train_admed_pd.drop(index=val_admed_pd.index)

    train_admed_pd.to_csv("metadata/train_admedvoice_transcriptions.csv", sep=";", columns=['Mistakes', 'Original'], index=False)
    val_admed_pd.to_csv("metadata/val_admedvoice_transcriptions.csv", sep=";", columns=['Mistakes', 'Original'], index=False)
    test_admed_pd.to_csv("metadata/test_admedvoice_transcriptions.csv", sep=";", columns=['Mistakes', 'Original'], index=False)


def checkNans():
    train_admed_pd = pd.read_csv("metadata/train_admedvoice_transcriptions.csv", delimiter=";", header=0, names=['Mistakes', 'Original'])
    val_admed_pd = pd.read_csv("metadata/val_admedvoice_transcriptions.csv", delimiter=";", header=0, names=['Mistakes', 'Original'])
    test_admed_pd = pd.read_csv("metadata/test_admedvoice_transcriptions.csv", delimiter=";", header=0, names=['Mistakes', 'Original'])

    nan_in_train = train_admed_pd.isnull().sum().any()
    nan_in_val = val_admed_pd.isnull().sum().any()
    nan_in_test = test_admed_pd.isnull().sum().any()

    # print("Is Nan in train dataset: ", nan_in_train)
    # print("Is Nan in val dataset: ", nan_in_val)
    # print("Is Nan in test dataset: ", nan_in_test)

    print(train_admed_pd['Mistakes'][0])

    print(train_admed_pd[train_admed_pd['Mistakes'].isnull()])
    print(train_admed_pd[train_admed_pd['Original'].isnull()])

    print(test_admed_pd[test_admed_pd['Mistakes'].isnull()])
    print(test_admed_pd[test_admed_pd['Original'].isnull()])


def merge_outputs():
    all_outputs = glob.glob("outputs/*.csv")

    first_df = pd.read_csv(all_outputs[0], delimiter=";", header=0)

    for model_output in all_outputs[1:]:
        model_df = pd.read_csv(model_output, delimiter=";", header=0)
        model_name = model_output.split("/")[-1].split("_")[-1].split(".")[0]

        first_df[model_name] = model_df["Output"]

    first_df.to_csv("outputs/all_outputs.csv", sep=";", columns=list(first_df.columns), index=False)


def plot_results():
    test_df = pd.read_csv("data/labels/usg_test_data.csv", delimiter=";", header=0)
    results_df = pd.read_csv("tag_results/pl_roberta_large_class_weights_test_tags.csv", delimiter=";", header=0)

    labels = test_df["label_name"].drop_duplicates().tolist()
    # print(labels)
    gt_dict = {}
    results_dict = {}

    desc_fontsize = 15

    for label in labels:
        gt_label_cnt = test_df["label_name"].value_counts()[label]
        label_cnt = results_df["Label_name"].value_counts()[label]

        # print(f"Label: {label}, GT: {gt_label_cnt}, Pred: {label_cnt}")
        gt_dict[label] = gt_label_cnt
        results_dict[label] = label_cnt

    keys = list(results_dict.keys())
    values = list(results_dict.values())
    sorted_value_index = np.argsort(values)
    sorted_results_dict = {keys[i]: values[i] for i in sorted_value_index} 

    keys = list(gt_dict.keys())
    values = list(gt_dict.values())
    # sorted_value_index = np.argsort(values)
    sorted_gt_dict = {keys[i]: values[i] for i in sorted_value_index}

   

    ind = np.arange(len(labels))
    width = 0.4

    fig, ax = plt.subplots(figsize =(16, 9))
    ax.barh(ind + width, list(sorted_results_dict.values()), width, color='red', label='PL-RoBERTa-large-v2')
    ax.barh(ind, list(sorted_gt_dict.values()), width, color='blue', label='GT Labels')

    ax.set(yticks=ind + width, yticklabels=list(sorted_results_dict.keys()))
    # ax.set_xlabel(fontweight ='bold')
    # ax.set_ylabel(fontweight ='bold')
    ax.set_title("PL-RoBERTa-large-v2 [with class_weights] predictions vs GT labels", fontweight ='bold')
    ax.legend()

    # plt.show()

    plt.savefig(f"plots/Model_class_weights_evaluation_usg.pdf")
    plt.savefig(f"plots/Model_class_weights_evaluation_usg.png")


def analyse_test_dataset(dataset_filename):
    test_df = pd.read_csv(dataset_filename, delimiter=";", header=0)
    labels = test_df["label_name"].drop_duplicates().tolist()

    all_examples_words = []
    labels_words_examples_dict = {}

    for label in labels:
        label_examples = test_df[test_df["label_name"] == label]
        for idx in label_examples.index:
            example_words = label_examples["text"][idx].split(" ")
            all_examples_words.extend(example_words)

        all_examples_words_set = list(set(all_examples_words))
        # labels_words_examples_dict[label] = ", ".join(all_examples_words_set)
        labels_words_examples_dict[label] = [all_examples_words_set]
        # print(f"Unique words for {label}: {len(list(all_examples_words_set))}")

    # common_words_set = labels_words_examples_dict[labels[0]]
    # # print(common_words_set)
    # for label in labels:
    #     common_words_set = common_words_set.intersection(labels_words_examples_dict[label])
    
    # print(f"No. of common words between labels: {len(list(common_words_set))}")

    # print(common_words_set)
    # labels_words_examples_df = pd.DataFrame(labels_words_examples_dict)

    # for examples_word in all_examples_words_set:
        # word_count = all_examples_words.count(examples_word)
        # print(f"{examples_word}: {word_count}")
    # print(words_count)
    # print(labels_words_examples_dict)
    labels_words_examples_df = pd.DataFrame(labels_words_examples_dict)
    labels_words_examples_df.to_csv("wywiad_all_phrases.csv", sep=";", columns=list(labels_words_examples_df.keys()), index=False)


def calculate_conf_matrix(results_filename):
    results_df = pd.read_csv(results_filename, delimiter=";", header=0)
    fragments = results_filename.split("/")[-1].split("_")
    model_name = fragments[0]

    dataset_name = fragments[1]

    if dataset_name == 'usg':
        dataset_name = 'radiologia'

    elif dataset_name == 'echo':
        dataset_name = 'kardiologia'

    dataset_name = dataset_name.upper()
    # if fragments[2] != "after":
    #     dataset = fragments[1] + "_" + fragments[2]
    # else:
    #     dataset = fragments[1] + "_llama3.1"

    labels = results_df["GT_ID"].drop_duplicates().tolist()
    id2labels = {}

    for label_id in labels:
        row_idx = results_df[results_df["GT_ID"] == label_id].index[0]
        label_name = results_df["GT_Label"][row_idx]
        id2labels[label_id] = label_name

    sorted_keys = sorted(list(id2labels.keys()))
    sorted_values = [id2labels[key] for key in sorted_keys]
    # print(id2labels)
    # print(sorted_values)

    cm = confusion_matrix(results_df["GT_ID"], results_df["Pred_ID"])#, labels=list(id2labels.values()))
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(19,12))
    im = ax.imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Purples)
    ax.figure.colorbar(im, ax=ax)

    # We want to show all ticks and label them with the respective list entries
    ax.set(xticks=np.arange(cm.shape[1]),
       yticks=np.arange(cm.shape[0]),
       xticklabels=sorted_values, yticklabels=sorted_values,)
    #    title=f'Macierz pomyłek: {dataset_name}',
    #    ylabel='Tagi referencyjne',
    #    xlabel='Tagi wygenerowane')

    # Rotate the tick labels and set their alignment
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
         rotation_mode="anchor")

    # Loop over data dimensions and create text annotations
    fmt = '.2f'
    thresh = cm_norm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm_norm[i, j], fmt),
                ha="center", va="center",
                color="white" if cm_norm[i, j] > thresh else "black")
    
    plt.xticks(fontsize=15)#, fontweight ='bold')
    plt.yticks(fontsize=15)#, fontweight ='bold')

    plt.title(f'Macierz pomyłek: {dataset_name}', fontsize=15, fontweight ='bold')
    plt.ylabel('Tagi referencyjne', fontsize=15, fontweight ='bold')
    plt.xlabel('Tagi wygenerowane', fontsize=15, fontweight ='bold')

    fig.tight_layout()
    # plt.show()
    plt.savefig(f"plots/conf_matrix/Confusion_matrix_{model_name}_{dataset_name}.png")

def calculate_metrics():
    results_filenames = ["tag_results/distilbert-base-multilingual-cased_echo_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-06_checkpoint-2400.csv",
                         "tag_results/distilbert-base-multilingual-cased_patomorfologia_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-06_checkpoint-1800.csv",
                         "tag_results/reduced-distilbert-base-multilingual-cased_wywiad_bielik_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-03_checkpoint-2800.csv",
                         "tag_results/reduced-distilbert-base-multilingual-cased_usg_after_dedup_class_weights_grad_acc_1_bs_128_lr_1e-06_2024-10-28_checkpoint-8300.csv",
                         "tag_results/distilbert-base-multilingual-cased_onkologia_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-10_checkpoint-5800.csv"
                         ]
    
    if not os.path.exists("metrics"):
        os.mkdir("metrics")

    metrics_dict = {"Sytuacja kliczna": [], "Dokładność": []}

    for results_filename in results_filenames:
        results_df = pd.read_csv(results_filename, delimiter=";", header=0)
        fragments = results_filename.split("/")[-1].split("_")
        
        dataset_name = fragments[1]

        labels = results_df["GT_ID"].drop_duplicates().tolist()
        id2labels = {}

        for label_id in labels:
            row_idx = results_df[results_df["GT_ID"] == label_id].index[0]
            label_name = results_df["GT_Label"][row_idx]
            id2labels[label_id] = label_name

        # f1_result = f1_score(y_true = results_df["GT_ID"], y_pred = results_df["Pred_ID"], average=None)
        # precision_result = precision_score(y_true = results_df["GT_ID"], y_pred = results_df["Pred_ID"], average=None)
        # recall_result = recall_score(y_true = results_df["GT_ID"], y_pred = results_df["Pred_ID"], average=None)
        accuracy_result = accuracy_score(y_true = results_df["GT_ID"], y_pred = results_df["Pred_ID"])

        metrics_dict["Sytuacja kliczna"].append(dataset_name)
        metrics_dict["Dokładność"].append(accuracy_result)

    metrics_df = pd.DataFrame(metrics_dict)

    metrics_df.to_csv("metrics/accuracy_all.csv", sep=";", columns=list(metrics_df.keys()), index=False)

def plot_pie_dataset_chart(dataset_filename):
    data_df = pd.read_csv(dataset_filename, delimiter=";", header=0)

    dataset_name = dataset_filename.split("/")[-1].split("_")[0] + "_" + dataset_filename.split("/")[-1].split("_")[1]

    data_value_counts_df = data_df["label_name"].value_counts()
    labels = list(data_value_counts_df.keys())
    labels_counts = list(data_value_counts_df.values)

    def func(pct, allvalues):
        absolute = int(pct / 100.*np.sum(allvalues))
        return absolute

    # print(labels)
    # print(labels_counts)
    # Creating plot
    fig, ax = plt.subplots(figsize=(12, 10))
    wedges, texts, autotexts = plt.pie(labels_counts, labels=labels, autopct=lambda pct: func(pct, labels_counts))

    # ax.legend(wedges, labels,
    #       title="Tagi",
    #       loc="center left",
    #       bbox_to_anchor=(1, 0, 0.5, 1))

    plt.setp(autotexts, size=10, weight="bold")
    plt.setp(texts, size=12)#, weight="bold")
    ax.set_title(f"{dataset_name} - podział zbioru na tagi", fontsize=20, fontweight="bold")

    # show plot
    # plt.show()
    plt.savefig(f"plots/dataset_split_pie_plots/{dataset_name}_labels_split_plot.png")


def plot_bar_dataset_chart(dataset_filename, dataset_name, dataset_type):
    # dataset_name = dataset_filename.split("/")[-1].split("_")[0]
    # dataset_type = dataset_filename.split("/")[-1].split("_")[-2]
    df = pd.read_csv(dataset_filename, delimiter=";", header=0)

    # if dataset_name == 'usg':
    #     dataset_name = 'radiologia'

    # elif dataset_name == 'echo':
    #     dataset_name = 'kardiologia'    

    # dataset_name = dataset_name.upper() + '_' + dataset_type.upper()

    class_dist = dict(df["label_name"].value_counts())
    # test_class_dist = dict(test_pd["label_name"].value_counts())

    # print(dict(train_class_dist))
    # print(test_class_dist)
    # Figure Size
    fig, ax = plt.subplots(figsize =(24, 10))

    # Horizontal Bar Plot
    ax.barh(list(class_dist.keys()), list(class_dist.values()))

    # Remove axes splines
    for s in ['top', 'bottom', 'left', 'right']:
        ax.spines[s].set_visible(False)

    # Remove x, y Ticks
    ax.xaxis.set_ticks_position('none')
    ax.yaxis.set_ticks_position('none')

    # Add padding between axes and labels
    ax.xaxis.set_tick_params(pad = 5)
    ax.yaxis.set_tick_params(pad = 10)

    # Add x, y gridlines
    ax.grid(color ='grey',
        linestyle ='-.', linewidth = 0.5,
        alpha = 0.2)

    # Show top values 
    ax.invert_yaxis()

    # Add annotation to bars
    for i in ax.patches:
        plt.text(i.get_width()+0.2, i.get_y()+0.5, 
             str(round((i.get_width()), 2)),
             fontsize = 15, fontweight ='bold',
             color ='black')

    # Add Plot Title
    ax.set_title(f'{dataset_name} {dataset_type} labels distribution',
             loc ='left', fontsize=20, fontweight ='bold')

    plt.yticks(fontsize=15, fontweight ='bold')
    # Add Text watermark
    # fig.text(0.9, 0.15, 'Jeeteshgavande30', fontsize = 12,
    #      color ='grey', ha ='right', va ='bottom',
    #      alpha = 0.7)
    plt.tight_layout()

    plt.savefig(f"plots/{dataset_name}_{dataset_type}_labels_distribution.pdf")
    # Show Plot
    # plt.show()


def plot_bar_multiple_datasets(dataset_files, dataset_names, dataset_types):
    """
    Rysuje wiele wykresów (max 3 na wiersz) na jednym obrazie.
    Każdy wykres przedstawia rozkład etykiet w danym zbiorze.

    Parametry:
    - dataset_files: lista ścieżek do plików CSV
    - dataset_names: lista nazw datasetów
    - dataset_types: lista typów datasetów
    """

    n = len(dataset_files)
    cols = 3
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, 6 * rows))
    axes = axes.flatten()  # spłaszczamy, by łatwiej iterować

    for idx, (dataset_filename, dataset_name, dataset_type) in enumerate(zip(dataset_files, dataset_names, dataset_types)):
        df = pd.read_csv(dataset_filename, delimiter=";", header=0)
        class_dist = dict(df["label_name"].value_counts())

        ax = axes[idx]
        ax.barh(list(class_dist.keys()), list(class_dist.values()), color="steelblue")

        # Styl
        for s in ['top', 'bottom', 'left', 'right']:
            ax.spines[s].set_visible(False)
        ax.xaxis.set_ticks_position('none')
        ax.yaxis.set_ticks_position('none')
        ax.xaxis.set_tick_params(pad=5)
        ax.yaxis.set_tick_params(pad=10)
        ax.grid(color='grey', linestyle='-.', linewidth=0.5, alpha=0.2)
        ax.invert_yaxis()

        # Wartości na słupkach
        for i in ax.patches:
            ax.text(i.get_width() + 0.2, i.get_y() + 0.5, 
                    str(round(i.get_width(), 2)),
                    fontsize=10, fontweight='bold', color='black')

        # Tytuł
        ax.set_title(f'{dataset_name.upper()} {dataset_type.upper()} - labels distribution',
                     loc='left', fontsize=14, fontweight='bold')
        ax.tick_params(axis='y', labelsize=10)

    # Ukryj puste osie (jeśli np. mamy 5 wykresów, a 6. oś jest pusta)
    for j in range(idx + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.savefig("plots/all_datasets_labels_distribution.pdf")
    plt.show()


def dataset_details(dataset_filename):
    dataset_name = dataset_filename.split("/")[-1].split("_")[0]
    # dataset_type = dataset_filename.split("/")[-1].split("_")[-2]
    train_pd = pd.read_csv(dataset_filename, delimiter=";", header=0)
    test_pd = pd.read_csv(f"data/labels/{dataset_name}_test_data.csv", delimiter=";", header=0)

    # if dataset_name == 'usg':
    #     dataset_name = 'radiologia'

    # elif dataset_name == 'echo':
    #     dataset_name = 'kardiologia'    

    # dataset_name = dataset_name.upper() + '_' + dataset_type.upper()

    dataset_dict = {"Tag/Etykieta": [], "Zbiór treningowy": [], "Zbiór testowy": []}

    labels = train_pd["label_name"].drop_duplicates().tolist()
    train_class_dist = dict(train_pd["label_name"].value_counts())
    test_class_dist = dict(test_pd["label_name"].value_counts())

    for label in labels:
        dataset_dict["Tag/Etykieta"].append(label.replace(":", ""))
        dataset_dict["Zbiór treningowy"].append(train_class_dist[label])
        dataset_dict["Zbiór testowy"].append(test_class_dist[label.replace(":", "")])
 
    dataset_df = pd.DataFrame(dataset_dict)
    dataset_df.to_csv(f"datasets/{dataset_name}_details.csv", sep=";", columns=list(dataset_df.keys()), index=False)


def select_validation_subset(results_filename):
    model_name = results_filename.split("/")[-1]
    dataset_name = results_filename.split("/")[-1].split("_")[1]
    results_df = pd.read_csv(results_filename, delimiter=";", header=0)

    correct_results = results_df[results_df["Pred_ID"] == results_df["GT_ID"]]
    incorrect_results = results_df[results_df["Pred_ID"] != results_df["GT_ID"]]

    new_incorrect_results = incorrect_results.sample(frac=0.2)

    new_results_df = pd.concat([correct_results, new_incorrect_results])

    new_val_df = pd.DataFrame({"text": new_results_df["Text"].to_list(), "label_name": new_results_df["GT_Label"].to_list(), "label": new_results_df["GT_ID"].to_list()})

    new_results_df.to_csv(f"tag_results/reduced-{model_name}", sep=";", columns=list(new_results_df.keys()), index=False)
    new_val_df.to_csv(f"data/labels/{dataset_name}_test_data.csv", sep=";", columns=list(new_val_df.keys()), index=False)

    # pred_results = result_df["Pred_ID"].to_list()
    # gt_results = result_df["GT_ID"].to_list()


def count_texts():
    filepaths = glob.glob("data/teksty/*.csv")

    total_texts = 0
    for filepath in filepaths:
        df = pd.read_csv(filepath, delimiter=";")
        domain = filepath.split("/")[-1].split(".csv")[0]
        print(f"[INFO] Number of texts for the domain {domain}: ", len(df.index))
        total_texts += len(df.index)

    print(f"[INFO] Total number of texts: ", total_texts)


count_texts()
# calculate_conf_matrix("tag_results/reduced-distilbert-base-multilingual-cased_usg_after_dedup_class_weights_grad_acc_1_bs_128_lr_1e-06_2024-10-28_checkpoint-8300.csv")
# calculate_conf_matrix("tag_results/reduced-distilbert-base-multilingual-cased_wywiad_bielik_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-03_checkpoint-2800.csv")

# plot_bar_dataset_chart("data/labels/usg_test_data.csv")
# plot_bar_dataset_chart("data/labels/wywiad_test_data.csv")

# select_validation_subset("tag_results/distilbert-base-multilingual-cased_wywiad_bielik_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-03_checkpoint-2800.csv")
# select_validation_subset("tag_results/distilbert-base-multilingual-cased_usg_after_dedup_class_weights_grad_acc_1_bs_128_lr_1e-06_2024-10-28_checkpoint-8300.csv")


# dataset_details("data/labels/usg_train_data.csv")
# dataset_details("data/labels/wywiad_bielik_train_data.csv")
# dataset_details("data/labels/onkologia_train_data.csv")
# dataset_details("data/labels/echo_train_data.csv")
# dataset_details("data/labels/patomorfologia_train_data.csv")
# calculate_metrics()

# calculate_conf_matrix("tag_results/distilbert-base-multilingual-cased_echo_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-06_checkpoint-2400.csv")
# calculate_conf_matrix("tag_results/distilbert-base-multilingual-cased_patomorfologia_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-06_checkpoint-1800.csv")
# calculate_conf_matrix("tag_results/distilbert-base-multilingual-cased_wywiad_bielik_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-03_checkpoint-2800.csv")
# calculate_conf_matrix("tag_results/distilbert-base-multilingual-cased_usg_after_dedup_class_weights_grad_acc_1_bs_128_lr_1e-06_2024-10-28_checkpoint-8300.csv")
# calculate_conf_matrix("tag_results/distilbert-base-multilingual-cased_onkologia_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-10_checkpoint-5800.csv")

# calculate_metrics("tag_results/distilbert-base-multilingual-cased_usg_after_dedup_class_weights_grad_acc_1_bs_128_lr_1e-06_2024-10-28_checkpoint-8300.csv")
# calculate_conf_matrix("tag_results/distilbert-base-multilingual-cased_echo_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-06_checkpoint-2400.csv")
# calculate_conf_matrix("tag_results/distilbert-base-multilingual-cased_patomorfologia_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-06_checkpoint-1800.csv")
# calculate_conf_matrix("tag_results/distilbert-base-multilingual-cased_wywiad_class_weights_test_tags.csv")
# calculate_conf_matrix("tag_results/distilbert-base-multilingual-cased_usg_bielik_class_weights_test_tags.csv")
# calculate_conf_matrix("tag_results/distilbert-base-multilingual-cased_usg_after_dedup_class_weights_grad_acc_1_bs_128_lr_1e-06_2024-10-28_checkpoint-8300.csv")
# calculate_conf_matrix("tag_results/distilbert-base-uncased_onkologia_class_weights_test_tags.csv")

# plot_bar_dataset_chart("data/labels/usg_train_data.csv")
# plot_bar_dataset_chart("data/labels/usg_bielik_train_data.csv")
# plot_bar_dataset_chart("data/labels/wywiad_train_data.csv")
# plot_bar_dataset_chart("data/labels/wywiad_bielik_train_data.csv")
# plot_bar_dataset_chart("data/labels/onkologia_train_data.csv")
# plot_bar_dataset_chart("data/labels/echo_train_data.csv")
# plot_bar_dataset_chart("data/labels/patomorfologia_train_data.csv")

# plot_bar_dataset_chart("data/labels/onkologia_test_data.csv")
# plot_bar_dataset_chart("data/labels/echo_test_data.csv")
# plot_bar_dataset_chart("data/labels/patomorfologia_test_data.csv")

# plot_bar_multiple_datasets(
#     dataset_files=[
#         "data/labels/usg_train_data.csv",
#         "datasets/usg_test.csv",
#         "datasets/echo_train.csv",
#         "datasets/echo_test.csv",
#         "datasets/xray_train.csv"
#     ],
#     dataset_names=["usg", "usg", "echo", "echo", "xray"],
#     dataset_types=["train", "test", "train", "test", "train"]
# )

# calculate_metrics("tag_results/distilbert-base-multilingual-cased_usg_class_weights_test_tags.csv")

# check_statistics("stats/Statystyki_slow_usg.csv")
# analyse_datasets("data/labels/usg_train_data.csv", "data/labels/usg_test_data.csv")
# analyse_datasets("data/labels/wywiad_train_data.csv", "data/labels/wywiad_test_data.csv")
# merge_outputs()

# prepareDataset()
# checkNans()
# plot_results()
# analyse_test_dataset("data/labels/wywiad_test_data.csv")
