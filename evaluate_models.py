# Adjust to support either `GT Label` or `GT_Label` (and similarly for Pred)
import os
import glob
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, precision_score, recall_score, roc_auc_score

os.makedirs("latex_tabels", exist_ok=True)
metrics = {
            "distilbert": {"Clinical Type": [], "F1 score":[], "AUROC": [], "Accuracy": []},
            "biobert": {"Clinical Type": [], "F1 score":[], "AUROC": [], "Accuracy": []},
            "herbert": {"Clinical Type": [], "F1 score":[], "AUROC": [], "Accuracy": []}
           }

labels_mapping = {
    "Cardiology": {
        'BUDOWA_OGOLNA': 'GENERAL_STRUCTURE',
        'INFORMACJE_TECHNICZNE': 'TECHNICAL_INFORMATION',
        'PATOLOGIE': 'PATHOLOGIES',
        'TETNICA_PLUCNA': 'PULMONARY_ARTERY',
        'TETNICE_WIENCOWE_AORTA_CIESN': 'CORONARY_ARTERIES_AORTA_ISTHMUS',
        'WKF_JAM_SERCA': 'CARDIAC_CHAMBERS_FUNCTION',
        'WNIOSEK': 'CONCLUSION',
        'WYNIKI_LECZENIA': 'TREATMENT_RESULTS',
        'ZASTAWKI': 'VALVES'
    },
    "Hypertension": {
        'BAD_DOD': 'ADDITIONAL_EXAM',
        'BAD_FIZ': 'PHYSICAL_EXAM',
        'INNE': 'OTHER',
        'ROZP': 'DIAGNOSIS',
        'WYWIAD': 'MEDICAL_HISTORY',
        'ZAL_INNE': 'OTHER_RECOMMENDATIONS',
        'ZAL_LEK': 'MEDICATION_RECOMMENDATIONS'
    },
    "Oncology": {
        'Głowa i szyja': 'HEAD_AND_NECK',
        'Inne': 'OTHER',
        'Jama brzuszna i miednica': 'ABDOMEN_AND_PELVIS',
        'Klatka piersiowa': 'CHEST',
        'Wnioski': 'CONCLUSIONS',
        'Węzły chłonne': 'LYMPH_NODES'
    },
    "Radiology": {
        'BIRADS': 'BIRADS',
        'BUDOWA_G': 'GLANDULAR',
        'BUDOWA_G-TŁ': 'GLANDULAR_ADIPOSE',
        'BUDOWA_TŁ': 'ADIPOSE',
        'BUDOWA_TŁ-G': 'ADIPOSE_GLANDULAR',
        'LEWA': 'LEFT',
        'L_BIRADS': 'L_BIRADS',
        'OBIE': 'BOTH',
        'PRAWA': 'RIGHT',
        'PRZEW_NIEPOSZERZ': 'DUCT_NOT_DILATED',
        'PRZEW_POSZERZ': 'DUCT_DILATED',
        'P_BIRADS': 'R_BIRADS',
        'UWAGI': 'NOTES',
        'WĘZŁY_NIEPOD': 'NODES_NOT_SUSPICIOUS',
        'WĘZŁY_POD': 'NODES_SUSPICIOUS',
        'ZALECENIA': 'RECOMMENDATIONS'
    },
    "Pathology": {
        'KOMPL': 'COMPLICATIONS',
        'MARG': 'MARGINS',
        'MAT_DOD_WYM': 'ADDITIONAL_MATERIAL_DIMENSIONS',
        'MAT_OPIS': 'MATERIAL_DESCRIPTION',
        'MAT_RODZ': 'MATERIAL_TYPE',
        'MAT_WYM': 'MATERIAL_DIMENSIONS',
        'NAZ_LOK_WYCIN': 'SECTION_LOCATION_NAME',
        'OPIS_PRZEKR': 'CROSS_SECTION_DESC',
        'OTUSZ': 'INKING',
        'OZN': 'MARKING'
    }
}

def calculate_metrics(model_results_path, raw_type, clinical_type):
    os.makedirs("plots", exist_ok=True)
    model_type = model_results_path.split("/")[-1].split("-")[0]
    metrics[model_type]["Clinical Type"].append(clinical_type)

    # if model_type == "distilbert":
    #     all_files = glob.glob(f"tag_results/distilbert-base-multilingual-cased_{raw_type}*.csv")
    #     best_file_path = ""
    #     best_f1 = 0.0

    #     for file_path in all_files:
    #         df = pd.read_csv(file_path, sep=";")
    #         y_true = df["Pred_ID"].astype(int)
    #         y_pred = df["GT_ID"].astype(int)
    #         f1 = f1_score(y_true, y_pred, average='weighted')

    #         if f1 > best_f1:
    #             best_f1 = f1
    #             best_file_path = file_path

    #     print(f"Best F1-score is {best_f1} for results file:\n{best_file_path}")

    #     df = pd.read_csv(best_file_path, sep=";")
    # else:
    df = pd.read_csv(model_results_path, sep=";")

    y_true_ids = df["Pred_ID"].astype(int)
    y_pred_ids = df["GT_ID"].astype(int)

    labels = sorted(pd.Index(y_true_ids).union(pd.Index(y_pred_ids)).unique())
    n_classes = len(labels)

    one_hot_y_pred = np.eye(n_classes)[y_pred_ids]
    one_hot_y_true = np.eye(n_classes)[y_true_ids]

    f1 = f1_score(y_true_ids, y_pred_ids, average='macro') # average='weighted'
    accuracy = accuracy_score(y_true_ids, y_pred_ids)
    precision = precision_score(y_true_ids, y_pred_ids, average='macro') # average='weighted'
    recall = recall_score(y_true_ids, y_pred_ids, average='macro') # average='weighted'
    auroc = roc_auc_score(one_hot_y_true, one_hot_y_pred, average='macro', multi_class='ovr') # average='weighted'

    metrics[model_type]["F1 score"].append(round(f1, 2))
    metrics[model_type]["AUROC"].append(round(auroc, 2))
    metrics[model_type]["Accuracy"].append(round(accuracy, 2))
    # metrics[model_type]["Precision"].append(round(precision, 2))
    # metrics[model_type]["Recall"].append(round(recall, 2))

    pred_col = "Pred_Label"
    gt_col = "GT_Label"
    
    y_true = df[gt_col].astype(str).str.strip()
    y_pred = df[pred_col].astype(str).str.strip()
    labels = sorted(pd.Index(y_true).union(pd.Index(y_pred)).unique())

    # label_counts.to_latex(f"latex_tabels/{clinical_type}_test_set.tex", index=False, caption=f"{clinical_type} test dataset labels distribution", label=f"tab:{clinical_type}_test_set")

    cm = confusion_matrix(y_true, y_pred)#, labels=labels)

    with np.errstate(all='ignore'):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    cm_norm = np.nan_to_num(cm_norm, nan=0.0)

    # plt.figure(figsize=(max(6, len(labels) * 1.2), max(5, len(labels) * 1.2)))
    plt.figure(figsize=(16, 16))
    # fig2, plt = plt.subplots(figsize=(max(6, len(labels) * 0.8), max(5, len(labels) * 0.8)))

    # cmap="Blues", "Greens", "magma", "plasma", "inferno" itd.
    colors = {
        "Cardiology": "Greens",
        "Oncology": "Purples",
        "Radiology": "Blues",
        "Hypertension": "Reds",
        "Pathology": "Oranges"
    }

    clinical_labels_mapping = labels_mapping[clinical_type]
    translated_labels = []
    for label in labels:
        translated_labels.append(clinical_labels_mapping[label])
    
    plt.imshow(cm_norm, interpolation='nearest', cmap=colors[clinical_type])
    plt.xticks(np.arange(len(labels)), translated_labels, rotation=45, ha="right", fontsize=20)
    plt.yticks(np.arange(len(labels)), translated_labels, fontsize=20)
    plt.xlabel("Predicted labels", fontsize=30, fontweight="bold")
    plt.ylabel("GT labels", fontsize=30, fontweight="bold")
    plt.title(clinical_type, fontsize=30, fontweight="bold")

    plt.colorbar()

    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            if i == j:
                plt.text(j, i, f"{cm_norm[i, j]:.2f}", fontsize=15, color="white", ha="center", va="center")
            else:
                plt.text(j, i, f"{cm_norm[i, j]:.2f}", fontsize=15, ha="center", va="center")

    plt.tight_layout()

    # plt.savefig(norm_path, dpi=200, bbox_inches="tight")
    plt.savefig(f"plots/{clinical_type}_confusion_matrix.pdf")
    plt.savefig(f"plots/{clinical_type}_confusion_matrix.png")


def plot_bar_dataset_chart(dataset_filename, dataset_name, dataset_type):
    df = pd.read_csv(dataset_filename, delimiter=";", header=0)

    # class_dist = dict(df["label_name"].value_counts())
    df["label_name"] = df["label_name"].str.replace(":", "", regex=False)
    label_counts = df["label_name"].value_counts().reset_index()
    label_counts.columns = ["Label", "Count"]

    clinical_labels_mapping = labels_mapping[dataset_name]

    for idx in range(len(label_counts["Label"])):
        label = label_counts["Label"][idx]
        label_counts.loc[idx, "Label"] = clinical_labels_mapping[label]

    label_counts = label_counts.sort_values(by="Count", ascending=False)

    # Poziomy wykres słupkowy
    plt.figure(figsize=(30, 16))
    bars = plt.barh(label_counts["Label"], label_counts["Count"])
    plt.xlabel("Count", fontsize=30, fontweight="bold")
    plt.ylabel("Label", fontsize=30, fontweight="bold")
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.title(f"{dataset_name} {dataset_type} labels distribution", fontsize=30, fontweight="bold")

    # Add annotation to bars
    for bar in bars:
        plt.text(bar.get_width()+0.2, bar.get_y()+0.5, 
             str(round((bar.get_width()), 2)),
             fontsize = 25, fontweight ='bold',
             color ='black')
        
    plt.gca().invert_yaxis()

    plt.tight_layout()
    plt.savefig(f"plots/{dataset_name}_{dataset_type}_dataset.pdf")


def prep_dataframe(df, dataset_name):
    df["label_name"] = df["label_name"].str.replace(":", "", regex=False)
    label_counts = df["label_name"].value_counts().reset_index()
    label_counts.columns = ["Label", "Count"]

    clinical_labels_mapping = labels_mapping[dataset_name]

    for idx in range(len(label_counts["Label"])):
        label = label_counts["Label"][idx]
        label_counts.loc[idx, "Label"] = clinical_labels_mapping[label]

    label_counts = label_counts.sort_values(by="Count", ascending=False)

    return label_counts


# def plot_barh_with_values(ax, label_counts, title,  show_y_labels):
#     bars = ax.barh(label_counts["Label"], label_counts["Count"])
#     # ax.set_xlabel("Count", fontsize=30, fontweight="bold")
#     ax.set_xticks([])
#     if show_y_labels:
#         # ax.set_ylabel("Label", fontsize=30, fontweight="bold")
#         ax.tick_params(axis='y', labelsize=30)
#     else:
#         # Ukrycie osi Y, etykiet i ticków
#         ax.set_yticks([])
#         ax.set_ylabel("")
#         ax.spines["left"].set_visible(False)

#     ax.set_title(title, fontsize=30, fontweight="bold")
#     ax.invert_yaxis()  # największe na górze

#     max_val = label_counts["Count"].max()
#     ax.set_xlim(0, max_val * 1.15)  # odrobina miejsca po prawej

#     # Etykiety wartości: preferencyjnie wewnątrz; gdy słupek krótki, tuż obok
#     for bar in bars:
#         width = bar.get_width()
#         y = bar.get_y() + bar.get_height() / 2
#         txt = f"{int(width)}"

#         # Próg czytelności (gdy słupek krótki, wyjdź tekstem na zewnątrz)
#         threshold = 0.10 * max_val
#         if width >= threshold:
#             # wewnątrz, przy prawym brzegu słupka
#             x = width - 0.02 * max_val
#             ha = "right"
#         else:
#             # na zewnątrz, tuż obok końca słupka
#             x = width + 0.02 * max_val
#             ha = "left"

#         ax.text(x, y, txt, va="center", ha=ha, fontsize = 25, fontweight ='bold')


def plot_datasets(train_dataset_filename, dataset_name):
    test_dataset_filename = train_dataset_filename.replace("train", "test")

    train_df = pd.read_csv(train_dataset_filename, delimiter=";", header=0)
    test_df = pd.read_csv(test_dataset_filename, delimiter=";", header=0)

    train_label_counts = prep_dataframe(train_df, dataset_name)
    test_label_counts = prep_dataframe(test_df, dataset_name)

    fig, axes = plt.subplots(1, 2, figsize=(32, 16), sharex=False)

    plot_barh_with_values(axes[0], train_label_counts, f"{dataset_name} train labels distribution", show_y_labels=True)
    plot_barh_with_values(axes[1], test_label_counts, f"{dataset_name} test labels distribution", show_y_labels=False)

    plt.tight_layout()
    plt.savefig(f"plots/{dataset_name}_dataset.pdf")


def plot_barh_train_test(ax, train_counts, test_counts, title, show_y_labels):
    """
    Rysuje poziomy wykres słupkowy porównujący train (niebieski) i test (czerwony)
    dla tych samych etykiet.
    """
    labels = train_counts["Label"]
    y_pos = range(len(labels))

    # dane
    train_vals = train_counts["Count"]
    test_vals = test_counts["Count"]

    bar_height = 0.4

    # słupki obok siebie
    ax.barh([y + bar_height/2 for y in y_pos], train_vals,
            height=bar_height, color='steelblue', label='Train')
    ax.barh([y - bar_height/2 for y in y_pos], test_vals,
            height=bar_height, color='indianred', label='Test')

    # formatowanie osi
    ax.set_title(title, fontsize=22, fontweight='bold')
    ax.invert_yaxis()
    max_val = max(train_vals.max(), test_vals.max())
    ax.set_xlim(0, max_val * 1.2)
    ax.set_xticks([])

    if show_y_labels:
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=18, fontweight='bold')
    else:
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)

    # wartości na słupkach
    for y, t, v in zip(y_pos, train_vals, test_vals):
        # train
        ax.text(t + 0.02 * max_val, y + bar_height/2, str(int(t)),
                va='center', ha='left', fontsize=18, fontweight='bold', color='blue')
        # test
        ax.text(v + 0.02 * max_val, y - bar_height/2, str(int(v)),
                va='center', ha='left', fontsize=18, fontweight='bold', color='red')

    ax.legend(fontsize=20, loc='lower right', frameon=False)
    ax.grid(color='grey', linestyle='-.', linewidth=0.5, alpha=0.3)


def plot_multiple_datasets(dataset_files, dataset_names):
    n = len(dataset_files)
    cols = 3
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(12 * cols, 8 * rows))
    axes = axes.flatten()

    for idx, (train_dataset_filename, dataset_name) in enumerate(zip(dataset_files, dataset_names)):
        test_dataset_filename = train_dataset_filename.replace("train", "test")

        # dane
        train_df = pd.read_csv(train_dataset_filename, delimiter=";", header=0)
        test_df = pd.read_csv(test_dataset_filename, delimiter=";", header=0)

        # przygotowanie danych
        train_label_counts = prep_dataframe(train_df, dataset_name)
        test_label_counts = prep_dataframe(test_df, dataset_name)

        ax = axes[idx]
        plot_barh_train_test(ax, train_label_counts, test_label_counts,
                             f"{dataset_name.upper()} labels distribution",
                             show_y_labels=True)

    # usuń puste osie (jeśli datasetów mniej niż 3×n)
    for j in range(idx + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.savefig("plots/all_datasets_combined.pdf")
    plt.savefig("plots/all_datasets_combined.png")
    plt.show()


def calculate_and_plot_confusion_matrices(model_results_paths, clinical_types, raw_types=None):
    """
    Rysuje wiele macierzy pomyłek na jednym obrazie, maksymalnie 3 na wiersz.

    Parametry:
    - model_results_paths: lista ścieżek do plików wyników (CSV z kolumnami GT_Label, Pred_Label)
    - clinical_types: lista typów klinicznych (klucze do labels_mapping i kolorów)
    - raw_types: (opcjonalnie) lista raw_type; nieużywane w rysowaniu, utrzymane dla zgodności
    - out_name: nazwa pliku wyjściowego bez rozszerzenia
    """
    assert len(model_results_paths) == len(clinical_types), "Listy muszą mieć tę samą długość."
    os.makedirs("plots", exist_ok=True)

    # Mapy kolorów dla poszczególnych clinical_type
    colors = {
        "Cardiology": "Greens",
        "Oncology": "Purples",
        "Radiology": "Blues",
        "Hypertension": "Reds",
        "Pathology": "Oranges"
    }

    n = len(model_results_paths)
    cols = 3
    rows = math.ceil(n / cols)

    # rozmiar kafelka ~ (8x8) – można dostroić
    fig, axes = plt.subplots(rows, cols, figsize=(12 * cols, 12 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = np.array([axes])
    axes_flat = axes.flatten()

    global_max = 1.0  # trzymamy wspólne skale? Tu każdy subplot ma swoją – zostawiamy lokalnie.

    last_idx = -1
    for idx, (model_results_path, clinical_type) in enumerate(zip(model_results_paths, clinical_types)):
        ax = axes_flat[idx]
        df = pd.read_csv(model_results_path, sep=";")

        # Kolumny z etykietami
        pred_col = "Pred_Label"
        gt_col = "GT_Label"
        y_true = df[gt_col].astype(str).str.strip()
        y_pred = df[pred_col].astype(str).str.strip()

        labels = sorted(pd.Index(y_true).union(pd.Index(y_pred)).unique())

        # Macierz i normalizacja po wierszach (GT)
        cm = confusion_matrix(y_true, y_pred, labels=labels)

        with np.errstate(all='ignore'):
            cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm, nan=0.0)

        # Tłumaczenie etykiet
        clinical_labels_mapping = labels_mapping[clinical_type]
        translated_labels = [clinical_labels_mapping[lbl] for lbl in labels]

        # Rysunek
        cmap_name = colors.get(clinical_type, "Blues")
        im = ax.imshow(cm_norm, interpolation='nearest', cmap=cmap_name)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(translated_labels, rotation=45, ha="right", fontsize=14)
        ax.set_yticklabels(translated_labels, fontsize=14)
        ax.set_xlabel("Predicted labels", fontsize=18, fontweight="bold")
        ax.set_ylabel("GT labels", fontsize=18, fontweight="bold")
        ax.set_title(clinical_type, fontsize=20, fontweight="bold")

        # Adnotacje wartości
        for i in range(cm_norm.shape[0]):
            for j in range(cm_norm.shape[1]):
                val = cm_norm[i, j]
                txt_color = "white" if i == j else "black"
                ax.text(j, i, f"{val:.2f}", fontsize=11, color=txt_color, ha="center", va="center")

        # Osobny colorbar dla każdej macierzy (czytelniej przy różnych rozkładach)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=12)

        last_idx = idx

    # Usuń puste osie
    for j in range(last_idx + 1, rows * cols):
        fig.delaxes(axes_flat[j])

    plt.tight_layout()
    plt.savefig(f"plots/best_model_conf_matrix.pdf", dpi=200, bbox_inches="tight")
    plt.savefig(f"plots/best_model_conf_matrix.png", dpi=200, bbox_inches="tight")
    plt.show()


def extract_prediction_differences():
    """
    Dla każdego pliku CSV w folderze tag_results wydobywa wiersze,
    gdzie Pred_Label różni się od GT_Label i zapisuje je w osobnym pliku
    z przyrostkiem 'differences_'.
    """
    results_folder = "tag_results"

    # Sprawdź czy folder istnieje
    if not os.path.exists(results_folder):
        print(f"Folder {results_folder} nie istnieje!")
        return

    # Znajdź wszystkie pliki CSV w folderze tag_results
    csv_files = glob.glob(os.path.join(results_folder, "*.csv"))

    if not csv_files:
        print(f"Nie znaleziono plików CSV w folderze {results_folder}")
        return

    print(f"Znaleziono {len(csv_files)} plików CSV do przetworzenia...")

    for csv_file in csv_files:
        # Pomiń pliki, które już są plikami różnic
        if "differences_" in os.path.basename(csv_file):
            continue

        try:
            # Wczytaj plik CSV
            df = pd.read_csv(csv_file, sep=";")

            # Sprawdź czy kolumny istnieją
            if "Pred_Label" not in df.columns or "GT_Label" not in df.columns:
                print(f"Plik {csv_file} nie zawiera kolumn Pred_Label i/lub GT_Label - pomijam")
                continue

            # Wyfiltruj wiersze gdzie predykcja różni się od ground truth
            differences = df[df["Pred_Label"] != df["GT_Label"]]

            # Przygotuj nazwę pliku wyjściowego
            filename = os.path.basename(csv_file)
            output_filename = f"differences_{filename}"
            output_path = os.path.join(results_folder, output_filename)

            # Zapisz różnice do nowego pliku
            differences.to_csv(output_path, sep=";", index=False)

            print(f"Przetworzono {csv_file}: znaleziono {len(differences)} różnic (z {len(df)} wierszy)")
            print(f"  -> Zapisano do {output_path}")

        except Exception as e:
            print(f"Błąd podczas przetwarzania {csv_file}: {str(e)}")

    print("\nZakończono przetwarzanie plików!")


def select_most_errors(filename, gt_label, pred_label):
    df = pd.read_csv(filename, delimiter=";")
    sub_df = df[df["Pred_Label"] == pred_label and df["GT_Label"] == gt_label]

    print(sub_df)

    
calculate_and_plot_confusion_matrices(
    model_results_paths=[
        "tag_results/distilbert-base-multilingual-cased_echo_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-06_checkpoint-2400.csv",
        "tag_results/distilbert-base-multilingual-cased_wywiad_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-03_checkpoint-3600.csv",
        "tag_results/distilbert-base-multilingual-cased_usg_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-10-28_checkpoint-8300.csv",
        "tag_results/distilbert-base-multilingual-cased_patomorfologia_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-06_checkpoint-1800.csv",
        "tag_results/distilbert-base-multilingual-cased_onkologia_grad_acc_1_bs_512_lr_1e-06_2025-10-25_checkpoint-11160.csv"
    ],
    clinical_types=["Cardiology", "Hypertension", "Radiology", "Pathology", "Oncology"],
)

calculate_metrics("tag_results/distilbert-base-multilingual-cased_echo_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-06_checkpoint-2400.csv", "echo", "Cardiology")
calculate_metrics("tag_results/distilbert-base-multilingual-cased_wywiad_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-03_checkpoint-3600.csv", "wywiad", "Hypertension")
calculate_metrics("tag_results/distilbert-base-multilingual-cased_usg_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-10-28_checkpoint-8300.csv", "usg", "Radiology")
calculate_metrics("tag_results/distilbert-base-multilingual-cased_patomorfologia_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-06_checkpoint-1800.csv", "patomorfologia", "Pathology")
calculate_metrics("tag_results/distilbert-base-multilingual-cased_onkologia_grad_acc_1_bs_512_lr_1e-06_2025-10-25_checkpoint-11160.csv", "onkologia", "Oncology")

calculate_metrics("tag_results/biobert-base-cased-v1.1_echo_grad_acc_1_bs_512_lr_1e-06_2025-10-21_checkpoint-693.csv", "echo", "Cardiology")
calculate_metrics("tag_results/biobert-base-cased-v1.1_wywiad_grad_acc_1_bs_512_lr_1e-06_2025-10-19_checkpoint-276.csv", "wywiad", "Hypertension")
calculate_metrics("tag_results/biobert-base-cased-v1.1_usg_grad_acc_1_bs_512_lr_1e-06_2025-10-19_checkpoint-1344.csv", "usg", "Radiology")
calculate_metrics("tag_results/biobert-base-cased-v1.1_patomorfologia_grad_acc_1_bs_512_lr_1e-06_2025-10-19_checkpoint-546.csv", "patomorfologia", "Pathology")
calculate_metrics("tag_results/biobert-base-cased-v1.1_onkologia_grad_acc_1_bs_512_lr_1e-06_2025-10-26_checkpoint-14508.csv", "onkologia", "Oncology")

calculate_metrics("tag_results/herbert-base-cased_echo_grad_acc_1_bs_512_lr_1e-06_2025-10-21_checkpoint-616.csv", "echo", "Cardiology")
calculate_metrics("tag_results/herbert-base-cased_wywiad_grad_acc_1_bs_512_lr_1e-06_2025-10-19_checkpoint-291.csv", "wywiad", "Hypertension")
calculate_metrics("tag_results/herbert-base-cased_usg_grad_acc_1_bs_512_lr_1e-06_2025-10-19_checkpoint-1330.csv", "usg", "Radiology")
calculate_metrics("tag_results/herbert-base-cased_patomorfologia_grad_acc_1_bs_512_lr_1e-06_2025-10-19_checkpoint-528.csv", "patomorfologia", "Pathology")
calculate_metrics("tag_results/herbert-base-cased_onkologia_grad_acc_1_bs_512_lr_1e-06_2025-10-26_checkpoint-12090.csv", "onkologia", "Oncology")

dfs = {model: pd.DataFrame(results) for model, results in metrics.items()}

for model, df in dfs.items():
    dfs[model] = df.set_index("Clinical Type")

combined_df = pd.concat(dfs, axis=1)

# # Export to LaTeX
combined_df.to_latex("latex_tabels/metrics_table.tex", float_format="%.2f", multicolumn=True, multicolumn_format='c')

plot_multiple_datasets(
    dataset_files=[
        "data/labels/usg_train_data.csv",
        "data/labels/wywiad_train_data.csv",
        "data/labels/onkologia_train_data.csv",
        "data/labels/echo_train_data.csv",
        "data/labels/patomorfologia_train_data.csv"
    ],
    dataset_names=["Radiology", "Hypertension", "Oncology", "Cardiology", "Pathology"]
)
