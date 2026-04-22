# -*- coding: utf-8 -*-
"""Sequential SHAP -> LIME explanation workflow.

This file was originally exported from a notebook. It has been converted into a
regular Python script so it can run in an editor or terminal without Colab-only
syntax such as `!pip install` or notebook-only helpers like `display(...)`.

Install dependencies before running:
    pip install lime shap scikit-learn pandas matplotlib scipy

Run:
    python shap__lime.py
"""

from __future__ import annotations

from pathlib import Path
import warnings

import lime.lime_tabular
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")


TARGET_COLUMN = "Outcome"
POSITIVE_LABEL = "Diabetic"
NEGATIVE_LABEL = "Non-Diabetic"
TOP_K = 5
TEST_SIZE = 0.2
RANDOM_STATE = 42
DATASET_PATH = Path("diabetes.csv")
BATCH_N = 30


def print_section(title: str, char: str = "=") -> None:
    line = char * 60
    print(f"\n{line}")
    print(title)
    print(line)


def load_dataset(dataset_path: Path, target_column: str) -> pd.DataFrame:
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path.resolve()}\n"
            "Update DATASET_PATH at the top of shap__lime.py or place the CSV in the project folder."
        )

    df = pd.read_csv(dataset_path)
    if target_column not in df.columns:
        raise KeyError(
            f"Target column '{target_column}' was not found.\n"
            f"Available columns: {df.columns.tolist()}"
        )

    print(f"Loaded dataset from: {dataset_path.resolve()}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(df.head(3).to_string(index=False))
    return df


class SequentialHybridExplainer:
    """Sequential SHAP -> LIME explainer."""

    def __init__(
        self,
        model,
        X_train: pd.DataFrame,
        feature_names: list[str],
        top_k: int = 5,
        class_names: list[str] | None = None,
        task_type: str = "classification",
    ) -> None:
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        self.top_k = top_k
        self.task_type = task_type
        self.class_names = class_names or [str(label) for label in getattr(model, "classes_", [])]

        self.shap_explainer = shap.TreeExplainer(model)
        self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_train.values,
            feature_names=feature_names,
            class_names=self.class_names,
            mode="classification" if self.task_type == "classification" else "regression",
            random_state=RANDOM_STATE,
        )

    def _shap_values(self, instance_array: np.ndarray, class_index: int) -> pd.Series:
        shap_values = self.shap_explainer.shap_values(instance_array)

        if isinstance(shap_values, list):
            arr = np.asarray(shap_values[class_index][0])
        else:
            shap_values = np.asarray(shap_values)
            if shap_values.ndim == 3:
                arr = shap_values[0, :, class_index]
            elif shap_values.ndim == 2:
                arr = shap_values[0]
            else:
                arr = shap_values

        return pd.Series(np.abs(arr), index=self.feature_names, dtype=float)

    def _lime_values(
        self,
        instance: pd.Series | np.ndarray,
        top_features: list[str],
    ) -> tuple[pd.Series, pd.Series]:
        instance_array = np.asarray(instance, dtype=float)
        predict_fn = self.model.predict_proba if self.task_type == "classification" else self.model.predict
        explanation = self.lime_explainer.explain_instance(
            data_row=instance_array,
            predict_fn=predict_fn,
            num_features=len(self.feature_names),
        )

        lime_dict: dict[str, float] = {}
        for feature_description, weight in explanation.as_list():
            for feature_name in self.feature_names:
                if feature_description.startswith(feature_name) or f" {feature_name} " in feature_description:
                    lime_dict[feature_name] = abs(weight)
                    break

        lime_full = pd.Series(lime_dict, index=self.feature_names, dtype=float).fillna(0.0)
        lime_focused = lime_full.copy()
        lime_focused.loc[[f for f in self.feature_names if f not in top_features]] = 0.0
        return lime_full, lime_focused

    def _fidelity_score(self, instance: pd.Series | np.ndarray, hybrid_importance: pd.Series, class_index: int) -> float:
        instance_array = np.asarray(instance, dtype=float).reshape(1, -1)
        if self.task_type == "classification":
            base_prob = self.model.predict_proba(instance_array)[0][class_index]
        else:
            base_prob = float(self.model.predict(instance_array)[0])
        col_means = self.X_train.mean().values

        marginal_impacts = []
        for i in range(len(self.feature_names)):
            perturbed = instance_array.copy()
            perturbed[0, i] = col_means[i]
            if self.task_type == "classification":
                perturbed_score = self.model.predict_proba(perturbed)[0][class_index]
            else:
                perturbed_score = float(self.model.predict(perturbed)[0])
            prob_drop = abs(base_prob - perturbed_score)
            marginal_impacts.append(prob_drop)

        impact_series = pd.Series(marginal_impacts, index=self.feature_names, dtype=float)
        corr, _ = stats.spearmanr(hybrid_importance, impact_series)
        return round(float(corr) if not np.isnan(corr) else 0.0, 3)

    def _stability_score(
        self,
        instance: pd.Series | np.ndarray,
        n_perturbations: int = 10,
        noise_std: float = 0.02,
    ) -> float:
        instance_array = np.asarray(instance, dtype=float)
        base_result = self.explain(instance_array, compute_stability=False)
        base_hybrid = base_result["hybrid_importance"]

        correlations: list[float] = []
        for _ in range(n_perturbations):
            noise = np.random.normal(
                0,
                noise_std * (np.abs(instance_array) + 1e-9),
                size=instance_array.shape,
            )
            perturbed = pd.Series(instance_array + noise, index=self.feature_names)
            try:
                perturbed_result = self.explain(perturbed, compute_stability=False)
                corr, _ = stats.spearmanr(base_hybrid, perturbed_result["hybrid_importance"])
                if not np.isnan(corr):
                    correlations.append(float(corr))
            except Exception:
                continue

        return round(float(np.mean(correlations)) if correlations else 0.0, 3)

    def explain(self, instance: pd.Series | np.ndarray, compute_stability: bool = True) -> dict:
        instance_array = np.asarray(instance, dtype=float).reshape(1, -1)
        if self.task_type == "classification":
            probabilities = self.model.predict_proba(instance_array)[0]
            prediction = int(np.argmax(probabilities))
            confidence = float(probabilities[prediction])
            class_index = prediction
        else:
            prediction = float(self.model.predict(instance_array)[0])
            confidence = 1.0
            class_index = 0

        shap_series = self._shap_values(instance_array, class_index=class_index)
        top_features = shap_series.nlargest(self.top_k).index.tolist()

        lime_full, lime_focused = self._lime_values(instance_array[0], top_features)

        shap_sub = shap_series[top_features]
        lime_sub = lime_focused[top_features]
        score, p_value = stats.spearmanr(shap_sub, lime_sub)
        score = round(float(score) if not np.isnan(score) else 0.0, 3)
        p_value = round(float(p_value) if not np.isnan(p_value) else 1.0, 4)

        shap_weight = round(0.5 + (1 - max(score, 0.0)) * 0.3, 2)
        lime_weight = round(1 - shap_weight, 2)
        shap_norm = shap_series / (shap_series.sum() + 1e-9)
        lime_norm = lime_focused / (lime_focused.sum() + 1e-9)
        hybrid = (shap_weight * shap_norm) + (lime_weight * lime_norm)

        trust = (
            "High trust"
            if score >= 0.7
            else "Medium trust"
            if score >= 0.4
            else "Low trust - explanation unreliable"
        )

        fidelity = self._fidelity_score(instance_array[0], hybrid, class_index=class_index)
        stability = self._stability_score(instance_array[0]) if compute_stability else None

        if self.task_type == "classification":
            pred_label = self.class_names[prediction] if prediction < len(self.class_names) else str(prediction)
        else:
            pred_label = f"{prediction:.4f}"

        return {
            "shap_importance": shap_series,
            "lime_full": lime_full,
            "lime_focused": lime_focused,
            "hybrid_importance": hybrid,
            "top_k_features": top_features,
            "shap_weight": shap_weight,
            "lime_weight": lime_weight,
            "consistency_score": score,
            "p_value": p_value,
            "trust_label": trust,
            "fidelity_score": fidelity,
            "stability_score": stability,
            "prediction": prediction,
            "pred_label": pred_label,
            "confidence": round(confidence, 3),
        }


def compute_softmax_weights(consistency: float, fidelity: float, stability: float | None) -> tuple[float, float]:
    stability = 0.0 if stability is None else stability

    shap_score = (consistency * 0.4) + (fidelity * 0.4) + (stability * 0.2)
    lime_score = ((1 - consistency) * 0.4) + (fidelity * 0.3) + (stability * 0.3)

    exp_shap = np.exp(shap_score)
    exp_lime = np.exp(lime_score)

    shap_weight = round(float(exp_shap / (exp_shap + exp_lime)), 2)
    lime_weight = round(1 - shap_weight, 2)
    return shap_weight, lime_weight


def apply_softmax_fusion(result: dict) -> dict:
    consistency = result["consistency_score"]
    fidelity = result["fidelity_score"]
    stability = result["stability_score"]

    shap_weight, lime_weight = compute_softmax_weights(consistency, fidelity, stability)

    shap_series = result["shap_importance"]
    lime_focused = result["lime_focused"]

    shap_norm = shap_series / (shap_series.sum() + 1e-9)
    lime_norm = lime_focused / (lime_focused.sum() + 1e-9)
    hybrid_new = (shap_weight * shap_norm) + (lime_weight * lime_norm)

    updated = result.copy()
    updated["hybrid_importance"] = hybrid_new
    updated["shap_weight"] = shap_weight
    updated["lime_weight"] = lime_weight
    updated["weight_method"] = "softmax"

    shap_score = (consistency * 0.4) + (fidelity * 0.4) + ((stability or 0.0) * 0.2)
    lime_score = ((1 - consistency) * 0.4) + (fidelity * 0.3) + ((stability or 0.0) * 0.3)
    updated["shap_composite"] = round(float(shap_score), 4)
    updated["lime_composite"] = round(float(lime_score), 4)
    return updated


def plot_sequential_explanation(result: dict, idx: str | int, top_k: int = 5) -> None:
    top_features = result["hybrid_importance"].nlargest(top_k).sort_values()
    shap_values = result["shap_importance"].reindex(top_features.index)
    lime_values = result["lime_focused"].reindex(top_features.index)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"Sequential XAI Explanation - Patient {idx}", fontsize=13, fontweight="bold")

    axes[0].barh(top_features.index, shap_values.values, color="#2494d2")
    axes[0].set_title("SHAP Importance", fontweight="bold")
    axes[0].set_xlabel("Absolute contribution")

    axes[1].barh(top_features.index, lime_values.values, color="#8a9aa8")
    axes[1].set_title("Focused LIME Importance", fontweight="bold")
    axes[1].set_xlabel("Absolute contribution")

    plt.tight_layout()
    output_name = f"sequential_explanation_{idx}.png"
    plt.savefig(output_name, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {output_name}")


def run_single_patient_report(
    explainer: SequentialHybridExplainer,
    X_test: pd.DataFrame,
    patient_idx: int,
    top_k: int,
) -> dict:
    print(f"Explaining patient {patient_idx}... stability uses 10 perturbations.")
    result = explainer.explain(X_test.iloc[patient_idx])

    print_section(f"Sequential XAI - Patient {patient_idx}")
    print(f"Prediction        : {result['pred_label']}")
    print(f"Confidence        : {result['confidence']:.1%}")
    print(f"Top-{top_k} features  : {result['top_k_features']}")
    print(f"Fusion weights    : SHAP x {result['shap_weight']}  LIME x {result['lime_weight']}")
    print(f"Consistency       : {result['consistency_score']} -> {result['trust_label']}")
    print(f"Fidelity          : {result['fidelity_score']}")
    print(f"Stability         : {result['stability_score']}")
    return result


def run_custom_patient_report(
    explainer: SequentialHybridExplainer,
    feature_names: list[str],
    top_k: int,
) -> dict:
    my_patient = {
        "Pregnancies": 2,
        "Glucose": 148,
        "BloodPressure": 72,
        "SkinThickness": 35,
        "Insulin": 0,
        "BMI": 33.6,
        "DiabetesPedigreeFunction": 0.627,
        "Age": 50,
    }

    input_series = pd.Series(my_patient)[feature_names]
    print("Running custom patient explanation...")
    raw_result = explainer.explain(input_series)
    result = apply_softmax_fusion(raw_result)

    print_section("WEIGHT COMPARISON", char="-")
    print(f"Softmax weighting : SHAP x {result['shap_weight']}  LIME x {result['lime_weight']}")
    print(f"SHAP composite    : {result['shap_composite']}")
    print(f"LIME composite    : {result['lime_composite']}")

    print_section("SEQUENTIAL XAI - PERSONAL REPORT [Softmax Weighting]")
    print(f"Prediction        : {result['pred_label']}")
    print(f"Confidence        : {result['confidence']:.1%}")
    print(f"Top-{top_k} chosen    : {result['top_k_features']}")
    print(f"Fusion            : SHAP x {result['shap_weight']}  LIME x {result['lime_weight']}")
    print(f"Consistency       : {result['consistency_score']} -> {result['trust_label']}")
    print(f"Fidelity          : {result['fidelity_score']}")
    print(f"Stability         : {result['stability_score']}")

    print("\nTop 3 features driving the prediction:")
    top3 = result["hybrid_importance"].nlargest(3)
    for rank, (feature, score) in enumerate(top3.items(), start=1):
        shap_value = result["shap_importance"][feature]
        lime_value = result["lime_focused"][feature]
        print(
            f"#{rank} {feature:<30} Hybrid={score:.4f}  "
            f"SHAP={shap_value:.4f}  LIME={lime_value:.4f}"
        )

    print("\nNOTE: This is an ML prediction, not a medical diagnosis.")
    plot_sequential_explanation(result, idx="custom", top_k=top_k)
    return result


def run_batch_report(
    explainer: SequentialHybridExplainer,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    batch_n: int,
) -> pd.DataFrame:
    actual_batch_n = min(batch_n, len(X_test))
    print(f"Running sequential explainer on {actual_batch_n} patients...")

    batch_records = []
    for i in range(actual_batch_n):
        result = apply_softmax_fusion(explainer.explain(X_test.iloc[i], compute_stability=True))
        top_lime_feature = result["lime_focused"].replace(0, np.nan).idxmax()
        batch_records.append(
            {
                "Instance": i,
                "Actual": POSITIVE_LABEL if y_test.iloc[i] == 1 else NEGATIVE_LABEL,
                "Prediction": result["pred_label"],
                "Confidence": result["confidence"],
                "Consistency": result["consistency_score"],
                "Fidelity": result["fidelity_score"],
                "Stability": result["stability_score"],
                "Trust": result["trust_label"],
                "Top SHAP feature": result["shap_importance"].idxmax(),
                "Top LIME feature": top_lime_feature,
                "Top-K features": ", ".join(result["top_k_features"]),
                "Features agree": result["shap_importance"].idxmax() == top_lime_feature,
            }
        )
        if (i + 1) % 5 == 0 or i == actual_batch_n - 1:
            print(f"Done {i + 1}/{actual_batch_n}...")

    batch_df = pd.DataFrame(batch_records)
    print(batch_df.to_string(index=False))

    print_section(f"SEQUENTIAL XAI - BATCH METRICS (n={actual_batch_n})")
    print(f"Avg Consistency Score : {batch_df['Consistency'].mean():.3f}")
    print(f"Avg Fidelity Score    : {batch_df['Fidelity'].mean():.3f}")
    print(f"Avg Stability Score   : {batch_df['Stability'].mean():.3f}")
    print(f"High trust instances  : {(batch_df['Trust'] == 'High trust').sum()} / {actual_batch_n}")
    print(f"Medium trust          : {(batch_df['Trust'] == 'Medium trust').sum()} / {actual_batch_n}")
    print(f"Low trust             : {(batch_df['Trust'].str.startswith('Low')).sum()} / {actual_batch_n}")
    print(f"Top feature agreement : {batch_df['Features agree'].mean():.0%}")
    return batch_df


def plot_batch_metrics(batch_df: pd.DataFrame, batch_n: int) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        f"Sequential XAI - Fidelity, Stability and Consistency across {batch_n} patients",
        fontsize=13,
        fontweight="bold",
    )

    trust_values = batch_df["Trust"]
    colors = [
        "#1D9E75" if trust == "High trust" else "#EF9F27" if trust == "Medium trust" else "#E24B4A"
        for trust in trust_values
    ]
    x_values = batch_df["Instance"]

    axes[0, 0].bar(x_values, batch_df["Consistency"], color=colors, edgecolor="white", linewidth=0.4)
    axes[0, 0].axhline(batch_df["Consistency"].mean(), color="black", linestyle="--", linewidth=1.2)
    axes[0, 0].axhline(0.7, color="#1D9E75", linestyle=":", linewidth=1)
    axes[0, 0].axhline(0.4, color="#EF9F27", linestyle=":", linewidth=1)
    axes[0, 0].set_title("Consistency Score per Patient", fontweight="bold")
    axes[0, 0].set_ylabel("Spearman r")
    axes[0, 0].set_ylim(0, 1)

    axes[0, 1].bar(x_values, batch_df["Fidelity"], color="#5B7BE1", edgecolor="white", linewidth=0.4)
    axes[0, 1].axhline(batch_df["Fidelity"].mean(), color="black", linestyle="--", linewidth=1.2)
    axes[0, 1].set_title("Fidelity Score per Patient", fontweight="bold")
    axes[0, 1].set_ylabel("Spearman r")
    axes[0, 1].set_ylim(0, 1)

    axes[1, 0].bar(x_values, batch_df["Stability"], color="#9B59B6", edgecolor="white", linewidth=0.4)
    axes[1, 0].axhline(batch_df["Stability"].mean(), color="black", linestyle="--", linewidth=1.2)
    axes[1, 0].set_title("Stability Score per Patient", fontweight="bold")
    axes[1, 0].set_ylabel("Average Spearman r")
    axes[1, 0].set_ylim(0, 1)

    trust_counts = trust_values.value_counts()
    pie_colors = ["#1D9E75", "#EF9F27", "#E24B4A"][: len(trust_counts)]
    axes[1, 1].pie(
        trust_counts.values,
        labels=trust_counts.index,
        colors=pie_colors,
        autopct="%1.0f%%",
        startangle=90,
        textprops={"fontsize": 10},
    )
    axes[1, 1].set_title("Trust Distribution", fontweight="bold")

    legend_patches = [
        mpatches.Patch(color="#1D9E75", label="High trust (Consistency >= 0.7)"),
        mpatches.Patch(color="#EF9F27", label="Medium trust (0.4 - 0.7)"),
        mpatches.Patch(color="#E24B4A", label="Low trust (< 0.4)"),
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    plt.savefig("seq_xai_metrics_dashboard.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved: seq_xai_metrics_dashboard.png")


def plot_global_shap_summary(
    explainer: SequentialHybridExplainer,
    X_test: pd.DataFrame,
    feature_names: list[str],
) -> None:
    shap_values = explainer.shap_explainer.shap_values(X_test)
    if isinstance(shap_values, list):
        plot_values = shap_values[1]
    else:
        shap_values = np.asarray(shap_values)
        if shap_values.ndim == 3:
            plot_values = shap_values[:, :, 1]
        else:
            plot_values = shap_values

    plt.figure(figsize=(8, 5))
    shap.summary_plot(plot_values, X_test, feature_names=feature_names, plot_type="bar", show=False)
    plt.title("Global Feature Importance - Sequential XAI", fontweight="bold")
    plt.tight_layout()
    plt.savefig("seq_xai_global_shap.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved: seq_xai_global_shap.png")


def main() -> None:
    df = load_dataset(DATASET_PATH, TARGET_COLUMN)

    X = df.drop(TARGET_COLUMN, axis=1)
    y = df[TARGET_COLUMN]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"Features   : {feature_names}")
    print(f"Train size : {len(X_train)}  |  Test size: {len(X_test)}")
    print(f"Target dist:\n{y.value_counts().rename({0: NEGATIVE_LABEL, 1: POSITIVE_LABEL})}")

    model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print_section("MODEL METRICS")
    print(f"Accuracy : {accuracy_score(y_test, predictions):.2%}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, probabilities):.4f}")
    print(classification_report(y_test, predictions, target_names=[NEGATIVE_LABEL, POSITIVE_LABEL]))

    explainer = SequentialHybridExplainer(
        model=model,
        X_train=X_train,
        feature_names=feature_names,
        top_k=TOP_K,
        pos_label=POSITIVE_LABEL,
        neg_label=NEGATIVE_LABEL,
    )
    print("SequentialHybridExplainer defined.")

    run_single_patient_report(explainer, X_test, patient_idx=0, top_k=TOP_K)
    run_custom_patient_report(explainer, feature_names, top_k=TOP_K)
    batch_df = run_batch_report(explainer, X_test, y_test.reset_index(drop=True), batch_n=BATCH_N)
    plot_batch_metrics(batch_df, min(BATCH_N, len(X_test)))
    plot_global_shap_summary(explainer, X_test, feature_names)


if __name__ == "__main__":
    main()
