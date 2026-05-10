import glob
import os
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from math import sqrt
from collections import OrderedDict


def load_single_result(path: str) -> pd.DataFrame:
    """
    Loads a single CSV file containing multiclass classification results.
    Assumes structure:
        Text;Pred_ID;Pred_Label;GT_ID;GT_Label

    Uses semicolon as separator and UTF-8 encoding.
    """
    df = pd.read_csv(path, sep=";", encoding="utf-8")
    required_cols = {"Pred_ID", "GT_ID"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"File {path} does not contain required columns {required_cols}")
    return df


def parse_model_and_domain(path: str) -> Tuple[str, str]:
    """
    Parses model name and medical domain from a CSV file path.

    According to the specification:
        model_name    = p.split("/")[-1].split("-")[0]
        medical_domain = p.split("/")[-1].split("_")[1]
    where p is the full path to the CSV file.
    """
    fname = path.split("/")[-1]
    model_name = fname.split("-")[0]
    medical_domain = fname.split("_")[1]
    return model_name, medical_domain


def load_results_by_domain_and_model(pattern: str) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Loads multiple CSV files, each corresponding to a (model, medical_domain) pair.

    File name is assumed to encode:
        - model name
        - medical domain

    Using:
        model_name    = p.split("/")[-1].split("-")[0]
        medical_domain = p.split("/")[-1].split("_")[1]

    Returns:
        results[medical_domain][model_name] = DataFrame
    """
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise ValueError(f"No files found for pattern: {pattern}")

    results: Dict[str, Dict[str, pd.DataFrame]] = {}

    for p in paths:
        model_name, medical_domain = parse_model_and_domain(p)
        df = load_single_result(p)

        if medical_domain not in results:
            results[medical_domain] = OrderedDict()
        if model_name in results[medical_domain]:
            raise ValueError(
                f"Duplicate entry for model '{model_name}' and domain '{medical_domain}' "
                f"from file {p}"
            )
        results[medical_domain][model_name] = df

    # Only warn if sample counts differ; we will handle intersection later
    for domain, models_dict in results.items():
        lengths = {m: len(df) for m, df in models_dict.items()}
        if len(set(lengths.values())) != 1:
            print(
                f"[WARNING] Files for domain '{domain}' contain different numbers of rows: {lengths}. "
                "Tests will be computed on the intersection of samples (by key column)."
            )

    return results


# ---------- Accuracy + CI ----------

def accuracy_and_ci(df: pd.DataFrame, alpha: float = 0.05) -> Tuple[float, float, float]:
    """
    Computes accuracy and (1 - alpha) Wilson confidence interval.

    Returns:
        (accuracy, ci_low, ci_high)
    """
    y_true = df["GT_ID"].to_numpy()
    y_pred = df["Pred_ID"].to_numpy()

    correct = (y_true == y_pred).astype(int)
    n = correct.size
    if n == 0:
        raise ValueError("Empty dataset – no observations.")

    k = correct.sum()
    p_hat = k / n

    # Wilson score interval
    from scipy.stats import norm

    z = norm.ppf(1 - alpha / 2.0)
    denom = 1 + z**2 / n
    centre = p_hat + z**2 / (2 * n)
    pm = z * sqrt((p_hat * (1 - p_hat) + z**2 / (4 * n)) / n)

    ci_low = (centre - pm) / denom
    ci_high = (centre + pm) / denom

    return float(p_hat), float(ci_low), float(ci_high)


# ---------- Correctness matrix for tests ----------

def build_correct_matrix(
    results_for_domain: Dict[str, pd.DataFrame],
    key_col: str = "Text",
) -> Tuple[np.ndarray, List[str]]:
    """
    Builds a matrix of prediction correctness for a single medical domain:
        shape = (n_common_samples, n_models)
    where 1 = correct prediction, 0 = incorrect.

    The matrix is built on the intersection of samples across all models,
    using the specified key column (default: 'Text').

    If there are duplicate keys within a model, rows are deduplicated
    by keeping the first occurrence.
    """
    model_names = list(results_for_domain.keys())
    n_models = len(model_names)
    if n_models < 2:
        raise ValueError("At least 2 models are required for nonparametric tests.")

    # 1) Ensure key column exists and deduplicate per model
    deduped: Dict[str, pd.DataFrame] = {}
    for name, df in results_for_domain.items():
        if key_col not in df.columns:
            raise ValueError(
                f"Key column '{key_col}' is missing in model '{name}'. "
                "Please adjust 'key_col' in build_correct_matrix."
            )

        n_before = len(df)
        df_unique = df.drop_duplicates(subset=[key_col])
        n_after = len(df_unique)

        if n_after < n_before:
            print(
                f"[WARNING] Model '{name}' in this domain has {n_before - n_after} "
                f"duplicate rows for key '{key_col}'. Keeping the first occurrence."
            )

        deduped[name] = df_unique

    # 2) Find intersection of keys across all models (on deduplicated data)
    key_sets = []
    for df in deduped.values():
        key_sets.append(set(df[key_col]))

    common_keys = set.intersection(*key_sets)
    if not common_keys:
        raise ValueError("No common samples found across models for this domain.")

    common_keys = sorted(common_keys)
    n_samples = len(common_keys)
    print(f"Number of common samples (by '{key_col}'): {n_samples}")

    # 3) Build correctness matrix on the common samples
    correct_mat = np.zeros((n_samples, n_models), dtype=int)

    # Use the first model as reference for GT_ID consistency
    ref_model = model_names[0]
    ref_df = deduped[ref_model].set_index(key_col).loc[common_keys]
    ref_gt = ref_df["GT_ID"].to_numpy()

    for j, name in enumerate(model_names):
        df = deduped[name].set_index(key_col).loc[common_keys]
        y_true = df["GT_ID"].to_numpy()
        y_pred = df["Pred_ID"].to_numpy()

        # Sanity check: GT_ID alignment across models
        if not np.array_equal(y_true, ref_gt):
            raise ValueError(
                f"Inconsistent GT_ID values across models for domain when using key '{key_col}'. "
                f"Model '{name}' differs from reference model '{ref_model}'."
            )

        correct_mat[:, j] = (y_true == y_pred).astype(int)

    return correct_mat, model_names


# ---------- Nonparametric tests ----------

def friedman_test(correct_mat: np.ndarray) -> Tuple[float, float]:
    """
    Performs the Friedman nonparametric test on the correctness matrix.
    Each row = sample, each column = model.

    Returns:
        (chi2_statistic, p_value)
    """
    cols = [correct_mat[:, j] for j in range(correct_mat.shape[1])]
    stat, p = friedmanchisquare(*cols)
    return float(stat), float(p)


def wilcoxon_pairwise(correct_mat: np.ndarray, model_names: List[str]) -> pd.DataFrame:
    """
    Performs pairwise Wilcoxon signed-rank tests between all model pairs.

    Returns a DataFrame with columns:
        model_1, model_2, stat, p_value, n_effective
    """
    n_models = len(model_names)
    rows = []

    for i in range(n_models):
        for j in range(i + 1, n_models):
            m1 = correct_mat[:, i]
            m2 = correct_mat[:, j]

            diff = m1 - m2

            if np.all(diff == 0):
                stat = np.nan
                p = 1.0
                n_eff = int(len(diff))
            else:
                res = wilcoxon(m1, m2, zero_method="wilcox", alternative="two-sided")
                stat = res.statistic
                p = res.pvalue
                n_eff = int(len(diff[diff != 0]))

            rows.append(
                {
                    "model_1": model_names[i],
                    "model_2": model_names[j],
                    "stat": float(stat) if not np.isnan(stat) else np.nan,
                    "p_value": float(p),
                    "n_effective": n_eff,
                }
            )

    return pd.DataFrame(rows)


# ---------- LaTeX helpers ----------

def df_to_latex_table(df: pd.DataFrame, caption: str, label: str) -> str:
    """
    Wraps a pandas DataFrame LaTeX tabular into a full table environment.
    """
    latex_tabular = df.to_latex(index=False, escape=True)
    table = (
        "\\begin{table}[ht]\n"
        "\\centering\n"
        f"{latex_tabular}\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\end{table}\n"
    )
    return table


def save_latex(table_str: str, path: str) -> None:
    """
    Saves a LaTeX table string to a .tex file.
    """
    with open(path, "w", encoding="utf-8") as f:
        f.write(table_str)


def sanitize_label(text: str) -> str:
    """
    Sanitize a string to be used as part of a LaTeX label:
    keep only letters, digits and underscore.
    """
    allowed = []
    for ch in text:
        if ch.isalnum():
            allowed.append(ch.lower())
        elif ch in [" ", "-", "."]:
            allowed.append("_")
    return "".join(allowed)


# ---------- Example main functions ----------

def main_single_file(path: str) -> None:
    """
    Example usage for a single file:
    computes accuracy + 95% CI.
    """
    df = load_single_result(path)
    acc, ci_low, ci_high = accuracy_and_ci(df, alpha=0.05)
    print(f"File: {path}")
    print(f"Accuracy: {acc:.4f}")
    print(f"95% CI (Wilson): [{ci_low:.4f}, {ci_high:.4f}]")


def main_many_files(pattern: str) -> None:
    """
    Example usage for multiple files / models / domains:

    - loads all CSVs matching the pattern
    - groups them by medical domain and model
    - for each domain:
        * computes accuracy + 95% CI for each model
        * runs Friedman test on per-sample correctness
        * runs pairwise Wilcoxon tests
        * prints LaTeX tables for all results
    - additionally:
        * prints one global LaTeX table (models x domains) with accuracy and CI
        * prints one global LaTeX table for Friedman results across domains
        * prints one global LaTeX table for Wilcoxon results across domains
    """
    results_by_domain = load_results_by_domain_and_model(pattern)

    # GLOBAL summary containers
    global_acc_rows = []        # for accuracy/CI
    global_friedman_rows = []   # for all domains
    global_wilcoxon_rows = []   # for all domains

    for domain, models_dict in results_by_domain.items():
        print("\n" + "=" * 80)
        print(f"=== Medical domain: {domain} ===")

        correct_mat, model_names = build_correct_matrix(models_dict, key_col="Text")
        n_samples = correct_mat.shape[0]

        # ---------- Accuracy + CI per model ----------
        acc_rows = []
        print("-> Accuracy + 95% CI (Wilson) for each model")
        for name, df in models_dict.items():
            acc, ci_low, ci_high = accuracy_and_ci(df, alpha=0.05)
            acc_rows.append(
                {
                    "model": name,
                    "accuracy": acc,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
            # add to global accuracy summary
            global_acc_rows.append(
                {
                    "domain": domain,
                    "model": name,
                    "accuracy": acc,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )
            print(f"{name:20s} acc={acc:.4f}, 95% CI=[{ci_low:.4f}, {ci_high:.4f}]")

        acc_df = pd.DataFrame(acc_rows)
        acc_df_formatted = acc_df.copy()
        for col in ["accuracy", "ci_low", "ci_high"]:
            acc_df_formatted[col] = acc_df_formatted[col].map(lambda x: f"{x:.4f}")

        dom_label = sanitize_label(domain)

        acc_latex = df_to_latex_table(
            acc_df_formatted,
            caption=f"Accuracy and 95\\% Wilson confidence intervals for all models in domain {domain}.",
            label=f"tab:accuracy_ci_{dom_label}",
        )
        print("\nLaTeX table: Accuracy + CI")
        print(acc_latex)
        # save_latex(acc_latex, f"accuracy_ci_{dom_label}.tex")

        # ---------- Friedman test ----------
        print("\n-> Friedman Test (sample-wise correctness)")
        stat, p = friedman_test(correct_mat)
        print(f"chi2 = {stat:.4f}, p = {p:.6g}")

        friedman_df = pd.DataFrame(
            [{"statistic": stat, "p_value": p, "n_samples": n_samples}]
        )
        friedman_df_formatted = friedman_df.copy()
        friedman_df_formatted["statistic"] = friedman_df_formatted["statistic"].map(
            lambda x: f"{x:.4f}"
        )
        friedman_df_formatted["p_value"] = friedman_df_formatted["p_value"].map(
            lambda x: f"{x:.6g}"
        )

        friedman_latex = df_to_latex_table(
            friedman_df_formatted,
            caption=f"Friedman test for model accuracies (domain {domain}).",
            label=f"tab:friedman_accuracy_{dom_label}",
        )
        print("\nLaTeX table: Friedman test")
        print(friedman_latex)
        # save_latex(friedman_latex, f"friedman_accuracy_{dom_label}.tex")

        # add to GLOBAL friedman summary (with Clinical Type)
        global_friedman_rows.append(
            {
                "Clinical Type": domain,
                "statistic": stat,
                "p_value": p,
                "n_samples": n_samples,
            }
        )

        # ---------- Pairwise Wilcoxon tests ----------
        if len(model_names) >= 2:
            print("\n-> Pairwise Wilcoxon Tests")
            wilcoxon_df = wilcoxon_pairwise(correct_mat, model_names)
            print(wilcoxon_df.to_string(index=False))

            # add Clinical Type column before formatting
            wilcoxon_df["Clinical Type"] = domain
            global_wilcoxon_rows.append(wilcoxon_df.copy())

            wilcoxon_df_formatted = wilcoxon_df.copy()
            wilcoxon_df_formatted["stat"] = wilcoxon_df_formatted["stat"].map(
                lambda x: "" if np.isnan(x) else f"{x:.4f}"
            )
            wilcoxon_df_formatted["p_value"] = wilcoxon_df_formatted["p_value"].map(
                lambda x: f"{x:.6g}"
            )

            wilcoxon_latex = df_to_latex_table(
                wilcoxon_df_formatted[["Clinical Type", "model_1", "model_2", "stat", "p_value", "n_effective"]],
                caption=f"Pairwise Wilcoxon signed-rank tests for model accuracies (domain {domain}).",
                label=f"tab:wilcoxon_accuracy_{dom_label}",
            )
            print("\nLaTeX table: Pairwise Wilcoxon tests")
            print(wilcoxon_latex)
            # save_latex(wilcoxon_latex, f"wilcoxon_accuracy_{dom_label}.tex")

    # ---------- GLOBAL SUMMARY: models x domains (accuracy + CI) ----------
    if global_acc_rows:
        global_df = pd.DataFrame(global_acc_rows)
        global_df["acc_ci"] = global_df.apply(
            lambda r: f"{r['accuracy']:.4f} ({r['ci_low']:.4f}--{r['ci_high']:.4f})",
            axis=1,
        )

        pivot_df = global_df.pivot_table(
            index="model",
            columns="domain",
            values="acc_ci",
            aggfunc="first",
        ).reset_index()

        cols = ["model"] + sorted([c for c in pivot_df.columns if c != "model"])
        pivot_df = pivot_df[cols]
        pivot_df.columns.name = None

        global_latex = df_to_latex_table(
            pivot_df,
            caption=(
                "Summary of accuracy and 95\\% Wilson confidence intervals for all "
                "models across all medical domains."
            ),
            label="tab:accuracy_ci_all_domains",
        )

        print("\n" + "=" * 80)
        print("GLOBAL LaTeX table: models x domains (accuracy with 95% CI)")
        print(global_latex)
        save_latex(global_latex, "latex_tabels/accuracy_ci_all_domains.tex")

    # ---------- GLOBAL SUMMARY: Friedman across clinical types ----------
    if global_friedman_rows:
        g_friedman_df = pd.DataFrame(global_friedman_rows)
        g_friedman_df_formatted = g_friedman_df.copy()
        g_friedman_df_formatted["statistic"] = g_friedman_df_formatted["statistic"].map(
            lambda x: f"{x:.4f}"
        )
        g_friedman_df_formatted["p_value"] = g_friedman_df_formatted["p_value"].map(
            lambda x: f"{x:.6g}"
        )

        friedman_global_latex = df_to_latex_table(
            g_friedman_df_formatted[["Clinical Type", "statistic", "p_value", "n_samples"]],
            caption=(
                "Friedman test results for model accuracies across clinical types "
                "(one row per clinical type)."
            ),
            label="tab:friedman_all_domains",
        )

        print("\n" + "=" * 80)
        print("GLOBAL LaTeX table: Friedman tests across clinical types")
        print(friedman_global_latex)
        save_latex(friedman_global_latex, "latex_tabels/friedman_all_domains.tex")

    # ---------- GLOBAL SUMMARY: Wilcoxon across clinical types ----------
    if global_wilcoxon_rows:
        g_wilcoxon_df = pd.concat(global_wilcoxon_rows, ignore_index=True)

        g_wilcoxon_df_formatted = g_wilcoxon_df.copy()
        g_wilcoxon_df_formatted["stat"] = g_wilcoxon_df_formatted["stat"].map(
            lambda x: "" if np.isnan(x) else f"{x:.4f}"
        )
        g_wilcoxon_df_formatted["p_value"] = g_wilcoxon_df_formatted["p_value"].map(
            lambda x: f"{x:.6g}"
        )

        wilcoxon_global_latex = df_to_latex_table(
            g_wilcoxon_df_formatted[
                ["Clinical Type", "model_1", "model_2", "stat", "p_value", "n_effective"]
            ],
            caption=(
                "Pairwise Wilcoxon signed-rank test results for model accuracies "
                "across all clinical types."
            ),
            label="tab:wilcoxon_all_domains",
        )

        print("\n" + "=" * 80)
        print("GLOBAL LaTeX table: Wilcoxon tests across clinical types")
        print(wilcoxon_global_latex)
        save_latex(wilcoxon_global_latex, "latex_tabels/wilcoxon_all_domains.tex")


if __name__ == "__main__":
    # 1) Single file – accuracy + 95% CI:
    # main_single_file("distilbert-base-multilingual-cased_echo_after_dedup_class_weights_grad_acc_1_bs_32_lr_1e-06_2024-11-06_checkpoint-2400.csv")

    # 2) Multiple files – three models evaluated on multiple domains:
    main_many_files("tag_results/*.csv")
