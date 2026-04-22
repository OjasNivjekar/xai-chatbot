from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

from shap__lime import (
    DATASET_PATH,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    TOP_K,
    SequentialHybridExplainer,
    apply_softmax_fusion,
    load_dataset,
)


PATIENT_TERMS = ("patient", "row", "record", "instance", "person")
ACTIONABLE_FEATURES = {"Glucose", "BMI", "BloodPressure", "SkinThickness", "Insulin"}
DATASET_HINTS = {
    "dataset",
    "data",
    "analysis",
    "trend",
    "trends",
    "increase",
    "decrease",
    "increasing",
    "decreasing",
    "summary",
    "summarize",
    "feature importance",
    "important features",
    "sales",
    "revenue",
    "risk",
    "predict",
    "prediction",
    "patient",
    "row",
    "record",
    "glucose",
    "bmi",
    "insulin",
    "age",
    "outcome",
    "factor",
    "factors",
    "affect",
    "improve",
    "reduce",
}
GREETING_TERMS = {
    "hello",
    "hi",
    "hey",
    "good morning",
    "good afternoon",
    "good evening",
    "thanks",
    "thank you",
    "bye",
    "who are you",
    "how are you",
    "help",
}

FEATURE_ALIASES = {
    "Pregnancies": ["pregnancies", "pregnancy", "pregnancy count"],
    "Glucose": ["glucose", "sugar", "blood sugar"],
    "BloodPressure": ["bloodpressure", "blood pressure", "bp"],
    "SkinThickness": ["skinthickness", "skin thickness"],
    "Insulin": ["insulin"],
    "BMI": ["bmi", "body mass index"],
    "DiabetesPedigreeFunction": [
        "diabetespedigreefunction",
        "diabetes pedigree function",
        "pedigree",
        "pedigree function",
        "dpf",
    ],
    "Age": ["age", "year-old", "years old"],
}

NORMAL_RANGES = {
    "Glucose": (70.0, 100.0, "normal fasting range"),
    "BMI": (18.5, 24.9, "healthy range"),
    "BloodPressure": (60.0, 80.0, "typical range"),
}
REQUIRED_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    TARGET_COLUMN,
]


def _contains_term(text: str, term: str) -> bool:
    return re.search(rf"\b{re.escape(term)}\b", text) is not None


def prepare_dataset_frame(df: pd.DataFrame, target_column: str = TARGET_COLUMN) -> pd.DataFrame:
    frame = df.copy()
    frame.columns = [str(column).strip() for column in frame.columns]

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    extra_columns = [column for column in frame.columns if column not in REQUIRED_COLUMNS]
    if missing_columns or extra_columns:
        details = []
        if missing_columns:
            details.append(f"missing columns: {missing_columns}")
        if extra_columns:
            details.append(f"unexpected columns: {extra_columns}")
        raise ValueError("Dataset columns do not match the required schema: " + "; ".join(details))

    frame = frame[REQUIRED_COLUMNS].copy()

    for column in REQUIRED_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    missing_before_fill = int(frame.isna().sum().sum())
    numeric_means = frame.mean(numeric_only=True)
    frame = frame.fillna(numeric_means)

    remaining_missing = int(frame.isna().sum().sum())
    if remaining_missing:
        raise ValueError("Dataset still contains missing values after preprocessing.")

    frame[target_column] = frame[target_column].round().clip(0, 1).astype(int)
    return frame


@dataclass
class ChatModelBundle:
    model: Any
    explainer: SequentialHybridExplainer
    X: pd.DataFrame
    X_model: pd.DataFrame
    y: pd.Series
    X_test: pd.DataFrame
    feature_names: list[str]
    global_importance: pd.Series
    dataset_summary: dict
    baseline_profile: pd.Series
    target_column: str
    target_labels: list[str]
    dataset_mode: str
    task_type: str
    categorical_features: list[str]
    encoder: OrdinalEncoder | None


def infer_target_column(df: pd.DataFrame) -> str:
    preferred = ["Outcome", "target", "Target", "label", "Label", "class", "Class", "y", "Y"]
    for candidate in preferred:
        if candidate in df.columns:
            return candidate
    return str(df.columns[-1])


def _normalize_feature_column(series: pd.Series) -> tuple[pd.Series, bool]:
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
        return numeric.fillna(numeric.median()), False

    numeric = pd.to_numeric(series, errors="coerce")
    non_null_count = int(series.notna().sum())
    convertible_ratio = float(numeric.notna().sum() / non_null_count) if non_null_count else 1.0
    if convertible_ratio >= 0.9:
        return numeric.fillna(numeric.median()), False

    categorical = series.astype(str).replace({"nan": np.nan, "None": np.nan})
    mode = categorical.mode(dropna=True)
    fill_value = mode.iloc[0] if not mode.empty else "Missing"
    return categorical.fillna(fill_value), True


def prepare_generic_dataset_frame(df: pd.DataFrame, target_column: str | None = None) -> tuple[pd.DataFrame, str]:
    frame = df.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.shape[1] < 2:
        raise ValueError("The dataset must have at least one feature column and one target column.")

    target_column = target_column or infer_target_column(frame)
    if target_column not in frame.columns:
        raise ValueError(f"Target column '{target_column}' was not found in the uploaded dataset.")

    frame = frame.dropna(how="all").reset_index(drop=True)
    if frame.empty:
        raise ValueError("The uploaded dataset is empty after removing blank rows.")

    feature_columns = [column for column in frame.columns if column != target_column]
    if not feature_columns:
        raise ValueError("The dataset must include at least one feature column besides the target.")

    normalized = pd.DataFrame(index=frame.index)
    for column in feature_columns:
        normalized[column], _ = _normalize_feature_column(frame[column])

    target = frame[target_column].copy()
    if target.isna().all():
        raise ValueError("The target column is empty.")

    target_mode = target.mode(dropna=True)
    target = target.fillna(target_mode.iloc[0] if not target_mode.empty else "Missing")
    normalized[target_column] = target
    return normalized, target_column


def build_model_bundle(dataset_path: Path = DATASET_PATH, dataset_frame: pd.DataFrame | None = None) -> ChatModelBundle:
    if dataset_frame is None:
        df = load_dataset(dataset_path, TARGET_COLUMN)
        target_column = TARGET_COLUMN
    else:
        df = dataset_frame.copy()
        target_column = infer_target_column(df)

    dataset_mode = "diabetes"
    if target_column == TARGET_COLUMN and all(column in df.columns for column in REQUIRED_COLUMNS):
        try:
            df = prepare_dataset_frame(df, TARGET_COLUMN)
            target_column = TARGET_COLUMN
        except ValueError:
            df, target_column = prepare_generic_dataset_frame(df, target_column=target_column)
            dataset_mode = "generic"
    else:
        df, target_column = prepare_generic_dataset_frame(df, target_column=target_column)
        dataset_mode = "generic"

    X = df.drop(target_column, axis=1)
    y_raw = df[target_column]
    feature_names = X.columns.tolist()

    categorical_features = [column for column in feature_names if not pd.api.types.is_numeric_dtype(X[column])]
    encoder = None
    if categorical_features:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        encoded_values = encoder.fit_transform(X[categorical_features].astype(str))
        X_model = X.copy()
        X_model[categorical_features] = encoded_values
    else:
        X_model = X.copy()

    y_numeric = pd.to_numeric(y_raw, errors="coerce")
    numeric_ratio = float(y_numeric.notna().sum() / len(y_raw)) if len(y_raw) else 0.0
    target_unique_count = int(y_raw.nunique(dropna=True))
    unique_ratio = float(target_unique_count / max(len(y_raw), 1))

    # Heuristic: high-cardinality numeric targets are usually regression.
    # Low-cardinality numeric targets (e.g., 0/1/2) should remain classification.
    likely_regression = numeric_ratio >= 0.98 and target_unique_count > 20
    task_type = "regression" if likely_regression else "classification"

    if task_type == "classification":
        target_codes, target_uniques = pd.factorize(y_raw.astype(str), sort=True)
        y = pd.Series(target_codes, index=df.index, name=target_column)
        target_labels = [str(label) for label in target_uniques.tolist()]

        if len(target_labels) < 2:
            raise ValueError("The target column must contain at least two classes.")
        if len(target_labels) > 50 and (len(target_labels) / max(len(df), 1)) > 0.4:
            raise ValueError("The target column appears too high-cardinality for classification.")

        class_counts = y.value_counts()
        min_class_count = int(class_counts.min()) if not class_counts.empty else 0
        if min_class_count < 2:
            if numeric_ratio >= 0.9:
                # Numeric + singleton classes usually means the target is continuous.
                task_type = "regression"
            else:
                rare_labels = [target_labels[int(idx)] for idx in class_counts[class_counts < 2].index.tolist()[:8]]
                raise ValueError(
                    "The selected target has classes with fewer than 2 rows, which cannot be stratified reliably. "
                    f"Rare classes include: {rare_labels}. "
                    "Please choose a target column with repeated class values."
                )

        if task_type == "classification":
            class_count = len(target_labels)
            sample_count = len(X_model)
            test_count = max(int(round(sample_count * TEST_SIZE)), class_count)
            if test_count >= sample_count:
                test_count = class_count if sample_count > class_count else max(1, sample_count - 1)
            if sample_count - test_count < class_count:
                raise ValueError("The uploaded dataset is too small to train a classifier with all target classes represented.")

            X_train, X_test, y_train, y_test = train_test_split(
                X_model,
                y,
                test_size=test_count,
                random_state=RANDOM_STATE,
                stratify=y,
            )

            model = RandomForestClassifier(n_estimators=120, random_state=RANDOM_STATE)
            model.fit(X_train, y_train)

    if task_type == "regression":
        y = y_numeric.fillna(y_numeric.median())
        target_labels = [target_column]
        sample_count = len(X_model)
        test_count = max(int(round(sample_count * TEST_SIZE)), 1)
        if test_count >= sample_count:
            raise ValueError("The uploaded dataset is too small for regression training.")
        X_train, X_test, y_train, y_test = train_test_split(
            X_model,
            y,
            test_size=test_count,
            random_state=RANDOM_STATE,
        )
        model = RandomForestRegressor(n_estimators=120, random_state=RANDOM_STATE)
        model.fit(X_train, y_train)

    explainer = SequentialHybridExplainer(
        model=model,
        X_train=X_train,
        feature_names=feature_names,
        top_k=TOP_K,
        class_names=target_labels,
        task_type=task_type,
    )

    shap_values = explainer.shap_explainer.shap_values(X_test)
    if isinstance(shap_values, list):
        raw_global = np.abs(np.asarray(shap_values)).mean(axis=0)
    else:
        shap_values = np.asarray(shap_values)
        if shap_values.ndim == 3:
            raw_global = np.abs(shap_values).mean(axis=2)
        else:
            raw_global = np.abs(shap_values)
    global_importance = pd.Series(raw_global.mean(axis=0), index=feature_names, dtype=float)
    dataset_summary = {}
    baseline_defaults: dict[str, object] = {}
    for feature_name in feature_names:
        column = X[feature_name]
        if pd.api.types.is_numeric_dtype(column):
            dataset_summary[feature_name] = {
                "type": "numeric",
                "mean": round(float(column.mean()), 2),
                "median": round(float(column.median()), 2),
                "q25": round(float(column.quantile(0.25)), 2),
                "q75": round(float(column.quantile(0.75)), 2),
                "min": round(float(column.min()), 2),
                "max": round(float(column.max()), 2),
            }
            baseline_defaults[feature_name] = dataset_summary[feature_name]["median"]
        else:
            mode = column.mode(dropna=True)
            mode_value = mode.iloc[0] if not mode.empty else "Missing"
            top_categories = [str(value) for value in column.value_counts(dropna=True).head(5).index.tolist()]
            dataset_summary[feature_name] = {
                "type": "categorical",
                "mode": str(mode_value),
                "top_categories": top_categories,
                "unique_count": int(column.nunique(dropna=True)),
            }
            baseline_defaults[feature_name] = mode_value

    baseline_profile = pd.Series(baseline_defaults)

    return ChatModelBundle(
        model=model,
        explainer=explainer,
        X=X.reset_index(drop=True),
        X_model=X_model.reset_index(drop=True),
        y=y.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        feature_names=feature_names,
        global_importance=global_importance,
        dataset_summary=dataset_summary,
        baseline_profile=baseline_profile,
        target_column=target_column,
        target_labels=target_labels,
        dataset_mode=dataset_mode,
        task_type=task_type,
        categorical_features=categorical_features,
        encoder=encoder,
    )


def _summarize_importance(series: pd.Series, count: int = 3) -> list[tuple[str, int]]:
    normalized = series / (series.sum() + 1e-9)
    top = normalized.nlargest(count)
    return [(feature, int(round(value * 100))) for feature, value in top.items()]


def _top_actionable_features(series: pd.Series, count: int = 2) -> list[tuple[str, int]]:
    normalized = series / (series.sum() + 1e-9)
    actionable = normalized[[feature for feature in normalized.index if feature in ACTIONABLE_FEATURES]]
    if actionable.empty:
        actionable = normalized
    top = actionable.nlargest(count)
    return [(feature, int(round(value * 100))) for feature, value in top.items()]


def _question_is_improvement(question: str) -> bool:
    normalized = question.lower()
    improve_terms = ("reduce", "lower", "improve", "prevent", "control", "manage", "better", "decrease")
    return any(_contains_term(normalized, term) for term in improve_terms)


def _extract_feature_mentions(question: str, feature_names: list[str]) -> list[str]:
    normalized = question.lower()
    matches = []
    for feature_name in feature_names:
        if _contains_term(normalized, feature_name.lower()):
            matches.append(feature_name)
    return matches


def _question_has_custom_values(question: str) -> bool:
    normalized = question.lower()
    return any(alias in normalized for aliases in FEATURE_ALIASES.values() for alias in aliases) and bool(
        re.search(r"\d", normalized)
    )


class DiabetesChatAssistant:
    def __init__(self, dataset_path: Path = DATASET_PATH) -> None:
        self.dataset_path = dataset_path
        self.bundle: ChatModelBundle | None = None
        self.ready = False
        self.error: str | None = None

    def _try_initialize(self) -> None:
        try:
            self.bundle = build_model_bundle(self.dataset_path)
            self.ready = True
            self.error = None
        except Exception as exc:
            self.bundle = None
            self.ready = False
            self.error = str(exc)

    def load_uploaded_dataset(self, dataset_frame: pd.DataFrame) -> dict:
        raw_frame = dataset_frame.copy()
        self.bundle = build_model_bundle(dataset_frame=dataset_frame)
        self.ready = True
        self.error = None

        assert self.bundle is not None
        rows, columns = self.bundle.X.shape[0], len(self.bundle.feature_names) + 1
        if self.bundle.task_type == "classification":
            target_preview = self.bundle.y.map(dict(enumerate(self.bundle.target_labels)))
        else:
            target_preview = self.bundle.y
        prepared = self.bundle.X.assign(**{self.bundle.target_column: target_preview})
        numeric_columns = [column for column in self.bundle.feature_names if pd.api.types.is_numeric_dtype(self.bundle.X[column])]
        categorical_columns = [column for column in self.bundle.feature_names if column not in numeric_columns]
        describe_table = self.bundle.X[numeric_columns].describe().round(4).to_dict() if numeric_columns else {}
        date_columns = []
        for column in self.bundle.feature_names:
            parsed = pd.to_datetime(raw_frame[column], errors="coerce")
            ratio = float(parsed.notna().sum() / max(len(parsed), 1))
            if ratio >= 0.8:
                date_columns.append(column)

        dataset_domain = "tabular operational"
        lower_cols = [column.lower() for column in self.bundle.feature_names]
        if any(token in " ".join(lower_cols) for token in ("sales", "order", "price", "revenue", "customer", "item")):
            dataset_domain = "sales and transaction"
        elif date_columns:
            dataset_domain = "time-series"

        ai_summary = (
            f"This dataset contains {rows:,} records across {columns} columns and appears to be {dataset_domain} data. "
            f"It is configured for {self.bundle.task_type} analysis using '{self.bundle.target_column}' as the target. "
            "You can use it to explore trends, key drivers, and entity-level behavior before deep chatbot analysis."
        )

        key_insights = []
        if "item" in lower_cols:
            item_col = self.bundle.feature_names[lower_cols.index("item")]
            top_item = str(self.bundle.X[item_col].value_counts().head(1).index[0])
            key_insights.append({"label": "Most Frequent Item", "value": top_item})
        if date_columns:
            date_col = date_columns[0]
            parsed_dates = pd.to_datetime(raw_frame[date_col], errors="coerce").dropna()
            if not parsed_dates.empty:
                peak_date = parsed_dates.dt.date.astype(str).value_counts().head(1).index[0]
                key_insights.append({"label": "Peak Date", "value": peak_date})
        customer_col = next((col for col in self.bundle.feature_names if "customer" in col.lower()), None)
        if customer_col:
            key_insights.append({"label": "Unique Customers", "value": str(int(self.bundle.X[customer_col].nunique()))})
        if numeric_columns:
            key_insights.append({"label": f"Avg {numeric_columns[0]}", "value": str(round(float(self.bundle.X[numeric_columns[0]].mean()), 2))})

        trend_chart = {"labels": [], "values": []}
        if date_columns:
            date_col = date_columns[0]
            parsed_dates = pd.to_datetime(raw_frame[date_col], errors="coerce").dropna()
            if not parsed_dates.empty:
                counts = parsed_dates.dt.date.astype(str).value_counts().sort_index().tail(20)
                trend_chart = {"labels": counts.index.tolist(), "values": counts.values.tolist()}
        if not trend_chart["labels"]:
            trend_chart = {"labels": [f"R{i+1}" for i in range(min(20, len(self.bundle.X)))], "values": [1] * min(20, len(self.bundle.X))}

        category_chart = {"labels": [], "values": []}
        category_source = next((col for col in categorical_columns if self.bundle.X[col].nunique() <= 60), None)
        if category_source:
            top_cat = self.bundle.X[category_source].astype(str).value_counts().head(8)
            category_chart = {"labels": top_cat.index.tolist(), "values": top_cat.values.tolist()}

        distribution_chart = {"labels": [], "values": []}
        if numeric_columns:
            series = self.bundle.X[numeric_columns[0]].astype(float)
            hist, bins = np.histogram(series, bins=min(10, max(4, int(np.sqrt(len(series))))))
            distribution_chart = {
                "labels": [f"{round(bins[i], 2)}-{round(bins[i+1], 2)}" for i in range(len(hist))],
                "values": hist.tolist(),
            }

        column_intelligence = []
        for column in self.bundle.feature_names:
            entry_type = "numeric" if column in numeric_columns else "categorical"
            traits = []
            if column in date_columns:
                entry_type = "time-series"
                traits.append("Temporal signal")
            if self.bundle.X[column].nunique() > max(50, int(len(self.bundle.X) * 0.3)):
                traits.append("High cardinality")
            if "id" in column.lower() or column.lower().endswith("number"):
                traits.append("Identifier-like")
            if entry_type == "numeric" and self.bundle.X[column].nunique() > 12:
                traits.append("Continuous values")
            column_intelligence.append({"name": column, "type": entry_type, "traits": traits or ["General feature"]})

        duplicate_count = int(raw_frame.duplicated().sum())
        outlier_note = "No major outliers detected in sampled numeric columns."
        if numeric_columns:
            outlier_flags = []
            for column in numeric_columns[:4]:
                series = self.bundle.X[column].astype(float)
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    low = q1 - 1.5 * iqr
                    high = q3 + 1.5 * iqr
                    outliers = int(((series < low) | (series > high)).sum())
                    if outliers > 0:
                        outlier_flags.append(f"{column}: {outliers}")
            if outlier_flags:
                outlier_note = "Potential outliers found in " + ", ".join(outlier_flags[:3]) + "."

        missing_by_column = raw_frame.isna().sum().astype(int).to_dict()
        data_health = [
            {
                "status": "ok" if sum(missing_by_column.values()) == 0 else "warn",
                "text": "No missing values detected." if sum(missing_by_column.values()) == 0 else "Missing values were detected and auto-filled for modeling.",
            },
            {
                "status": "ok" if duplicate_count == 0 else "warn",
                "text": "No duplicates found." if duplicate_count == 0 else f"{duplicate_count} duplicate rows detected.",
            },
            {
                "status": "ok" if "Potential outliers" not in outlier_note else "warn",
                "text": outlier_note,
            },
        ]

        highlights = [
            "High-volume dataset" if rows > 10000 else "Compact dataset ready for fast iteration",
            "Suitable for trend analysis" if date_columns else "Suitable for pattern exploration",
            "Strong entity-level tracking" if customer_col else "Feature-level tracking available",
        ]

        suggested_questions = [
            "Summarize this dataset",
            "What are the most important features?",
            f"Which columns affect {self.bundle.target_column} the most?",
            "Are there any anomalies or unusual values?",
            "What trends exist in this dataset?",
        ]
        suggested_analysis = [
            "Analyze top-performing categories over time" if date_columns else "Analyze top-performing categories",
            "Compare behavior across key segments",
            "Identify strongest drivers behind target changes",
        ]

        return {
            "rows": int(rows),
            "column_count": int(columns),
            "columns": self.bundle.feature_names + [self.bundle.target_column],
            "missing_values_after_fill": int(self.bundle.X.isna().sum().sum()),
            "preview": prepared.head(5).to_dict(orient="records"),
            "target_column": self.bundle.target_column,
            "target_labels": self.bundle.target_labels,
            "dataset_mode": self.bundle.dataset_mode,
            "task_type": self.bundle.task_type,
            "data_types": {column: str(dtype) for column, dtype in raw_frame.dtypes.items()},
            "numeric_columns": numeric_columns,
            "categorical_columns": categorical_columns,
            "missing_by_column": missing_by_column,
            "describe_numeric": describe_table,
            "suggested_questions": suggested_questions,
            "ai_summary": ai_summary,
            "key_insights": key_insights,
            "trend_chart": trend_chart,
            "category_chart": category_chart,
            "distribution_chart": distribution_chart,
            "column_intelligence": column_intelligence,
            "data_health": data_health,
            "highlights": highlights,
            "suggested_analysis": suggested_analysis,
        }

    def _encode_profile(self, profile: pd.Series) -> pd.Series:
        assert self.bundle is not None
        encoded = profile[self.bundle.feature_names].copy()
        if self.bundle.categorical_features:
            assert self.bundle.encoder is not None
            transformed = self.bundle.encoder.transform(pd.DataFrame([encoded[self.bundle.categorical_features].astype(str)]))
            encoded.loc[self.bundle.categorical_features] = transformed[0]
        return pd.to_numeric(encoded, errors="coerce")

    def _extract_patient_index(self, question: str, history: list[dict] | None = None) -> int | None:
        indices = self._extract_patient_indices(question, history=history)
        return indices[0] if indices else None

    def _extract_patient_indices(self, question: str, history: list[dict] | None = None) -> list[int]:
        normalized = question.lower()
        matches = re.findall(r"(?:patient|row|record|instance|person)\s*#?\s*(\d+)", normalized)
        if matches:
            return [int(match) for match in matches]

        uses_patient_reference = any(
            phrase in normalized
            for phrase in (
                "the patient",
                "this patient",
                "that patient",
                "the row",
                "this row",
                "that row",
                "the record",
                "this record",
                "that record",
            )
        )
        if uses_patient_reference:
            remembered = self._find_recent_patient_indices(history or [])
            if remembered:
                return remembered

        return []

    def _find_recent_patient_indices(self, history: list[dict]) -> list[int]:
        collected: list[int] = []
        for message in reversed(history):
            content = str(message.get("content", ""))
            matches = re.findall(r"(?:patient|row|record|instance|person)\s*#?\s*(\d+)", content.lower())
            if matches:
                for match in matches:
                    patient_index = int(match)
                    if patient_index not in collected:
                        collected.append(patient_index)
                if collected:
                    return collected
        return collected

    def _coerce_feature_value(self, feature_name: str, value: float) -> float:
        if self.bundle is None:
            return float(value)
        summary = self.bundle.dataset_summary[feature_name]
        bounded = max(summary["min"], min(summary["max"], float(value)))
        if feature_name in {"Pregnancies", "Age"}:
            return float(int(round(bounded)))
        return round(float(bounded), 3)

    def _profile_from_defaults(self) -> pd.Series:
        assert self.bundle is not None
        return self.bundle.baseline_profile.copy()

    def _feature_risk_direction(self, profile: pd.Series, feature_name: str) -> str:
        assert self.bundle is not None
        encoded_profile = self._encode_profile(profile)
        instance_array = np.asarray(encoded_profile, dtype=float).reshape(1, -1)
        if self.bundle.task_type == "classification":
            prediction_index = int(np.argmax(self.bundle.model.predict_proba(instance_array)[0]))
            base_score = float(self.bundle.model.predict_proba(instance_array)[0][prediction_index])
        else:
            prediction_index = 0
            base_score = float(self.bundle.model.predict(instance_array)[0])
        feature_index = self.bundle.feature_names.index(feature_name)
        adjusted_profile = profile.copy()
        adjusted_profile[feature_name] = self.bundle.baseline_profile[feature_name]
        adjusted = np.asarray(self._encode_profile(adjusted_profile), dtype=float).reshape(1, -1)
        if self.bundle.task_type == "classification":
            adjusted_score = float(self.bundle.model.predict_proba(adjusted)[0][prediction_index])
        else:
            adjusted_score = float(self.bundle.model.predict(adjusted)[0])
        delta = base_score - adjusted_score
        if delta > 0.01:
            return "pushes the prediction toward the current class"
        if delta < -0.01:
            return "pulls the prediction away from the current class"
        return "has a small effect"

    def _feature_value_context(self, feature_name: str, value: float) -> dict:
        if feature_name in NORMAL_RANGES:
            low, high, label = NORMAL_RANGES[feature_name]
            if value < low:
                status = "lower than normal"
            elif value > high:
                status = "higher than normal"
            else:
                status = "within the normal range"
            return {
                "value": round(float(value), 2),
                "status": status,
                "range_text": f"{label} ({low}-{high})",
            }

        assert self.bundle is not None
        summary = self.bundle.dataset_summary[feature_name]
        if summary.get("type") == "categorical":
            mode_value = summary.get("mode", "N/A")
            current = str(value)
            status = "matches the most common category" if current == str(mode_value) else "differs from the most common category"
            return {
                "value": current,
                "status": status,
                "range_text": f"most common category: {mode_value}",
            }

        median = summary["median"]
        if value > median:
            status = "above the dataset median"
        elif value < median:
            status = "below the dataset median"
        else:
            status = "close to the dataset median"
        return {
            "value": round(float(value), 2),
            "status": status,
            "range_text": f"dataset median {median}",
        }

    def _top_feature_details(self, profile: pd.Series, top_features: list[tuple[str, int]]) -> list[dict]:
        details = []
        for feature_name, percent in top_features[:5]:
            value = float(profile[feature_name])
            value_context = self._feature_value_context(feature_name, value)
            details.append(
                {
                    "name": feature_name,
                    "percent": percent,
                    "direction": self._feature_risk_direction(profile, feature_name),
                    "value": value_context["value"],
                    "status": value_context["status"],
                    "range_text": value_context["range_text"],
                }
            )
        return details

    def _parse_single_value(self, normalized: str, feature_name: str) -> float | None:
        patterns = {
            "Age": [
                r"age\s*=?\s*(\d+(?:\.\d+)?)",
                r"(\d+(?:\.\d+)?)\s*year-old",
                r"(\d+(?:\.\d+)?)\s*years old",
            ],
            "Pregnancies": [
                r"pregnancies\s*=?\s*(\d+(?:\.\d+)?)",
                r"pregnancy(?: count)?\s*=?\s*(\d+(?:\.\d+)?)",
                r"(\d+(?:\.\d+)?)\s+pregnanc(?:y|ies)",
            ],
        }
        default_patterns = [
            rf"{alias}\s*=?\s*(\d+(?:\.\d+)?)"
            for alias in FEATURE_ALIASES[feature_name]
            if alias not in {"year-old", "years old"}
        ]
        default_patterns += [
            rf"{alias}\s+is\s+(\d+(?:\.\d+)?)"
            for alias in FEATURE_ALIASES[feature_name]
            if alias not in {"year-old", "years old"}
        ]
        for pattern in patterns.get(feature_name, []) + default_patterns:
            match = re.search(pattern, normalized)
            if match:
                return float(match.group(1))
        return None

    def _parse_qualitative_value(self, normalized: str, feature_name: str) -> float | None:
        assert self.bundle is not None
        summary = self.bundle.dataset_summary[feature_name]
        aliases = FEATURE_ALIASES[feature_name]
        for alias in aliases:
            if alias in {"year-old", "years old"}:
                continue
            if re.search(rf"high\s+{re.escape(alias)}", normalized):
                return summary["q75"]
            if re.search(rf"low\s+{re.escape(alias)}", normalized):
                return summary["q25"]
            if re.search(rf"normal\s+{re.escape(alias)}", normalized):
                return summary["median"]
        return None

    def _parse_change_scenarios(self, normalized: str) -> tuple[str, pd.Series, pd.Series] | None:
        assert self.bundle is not None
        compare_markers = ("from", "to", "compare", "versus", "vs", "same")
        if not any(marker in normalized for marker in compare_markers):
            return None

        for feature_name, aliases in FEATURE_ALIASES.items():
            for alias in aliases:
                if alias in {"year-old", "years old"}:
                    continue
                pattern = rf"{re.escape(alias)}\s*(?:increases?|rises?|drops?|decreases?)?\s*from\s*(\d+(?:\.\d+)?)\s*to\s*(\d+(?:\.\d+)?)"
                match = re.search(pattern, normalized)
                if match:
                    first = self._profile_from_defaults()
                    second = self._profile_from_defaults()
                    first[feature_name] = self._coerce_feature_value(feature_name, float(match.group(1)))
                    second[feature_name] = self._coerce_feature_value(feature_name, float(match.group(2)))
                    return feature_name, first, second

        explicit_multi: dict[str, list[float]] = {}
        for feature_name in self.bundle.feature_names:
            values = []
            if feature_name == "Age":
                values.extend(float(v) for v in re.findall(r"(\d+(?:\.\d+)?)\s*year-old", normalized))
                values.extend(float(v) for v in re.findall(r"(\d+(?:\.\d+)?)\s*years old", normalized))
            for alias in FEATURE_ALIASES[feature_name]:
                if alias in {"year-old", "years old"}:
                    continue
                values.extend(float(v) for v in re.findall(rf"{re.escape(alias)}\s*=?\s*(\d+(?:\.\d+)?)", normalized))
            if feature_name == "Pregnancies":
                values.extend(float(v) for v in re.findall(r"(\d+(?:\.\d+)?)\s+pregnanc(?:y|ies)", normalized))
            deduped = []
            for value in values:
                if value not in deduped:
                    deduped.append(value)
            if len(deduped) >= 2:
                explicit_multi[feature_name] = deduped[:2]

        if explicit_multi:
            feature_name, values = next(iter(explicit_multi.items()))
            first = self._profile_from_defaults()
            second = self._profile_from_defaults()
            first[feature_name] = self._coerce_feature_value(feature_name, values[0])
            second[feature_name] = self._coerce_feature_value(feature_name, values[1])

            for other_feature in self.bundle.feature_names:
                if other_feature == feature_name:
                    continue
                explicit = self._parse_single_value(normalized, other_feature)
                if explicit is None:
                    explicit = self._parse_qualitative_value(normalized, other_feature)
                if explicit is not None:
                    coerced = self._coerce_feature_value(other_feature, explicit)
                    first[other_feature] = coerced
                    second[other_feature] = coerced
            return feature_name, first, second

        return None

    def _parse_custom_profile(self, question: str) -> tuple[pd.Series | None, list[str]]:
        assert self.bundle is not None
        normalized = question.lower()
        profile = self._profile_from_defaults()
        provided_features: list[str] = []

        for feature_name in self.bundle.feature_names:
            explicit = self._parse_single_value(normalized, feature_name)
            if explicit is None:
                explicit = self._parse_qualitative_value(normalized, feature_name)
            if explicit is not None:
                profile[feature_name] = self._coerce_feature_value(feature_name, explicit)
                provided_features.append(feature_name)

        if not provided_features:
            return None, []

        return profile, provided_features

    def _question_is_patient_specific(self, question: str) -> bool:
        normalized = question.lower()
        follow_up_terms = (
            "this person",
            "the patient",
            "this patient",
            "that patient",
            "the row",
            "this row",
            "that row",
            "the record",
            "this record",
            "that record",
        )
        return any(term in normalized for term in PATIENT_TERMS) or any(term in normalized for term in follow_up_terms)

    def _question_is_compare(self, question: str) -> bool:
        normalized = question.lower()
        compare_terms = ("compare", "comparison", "difference", "different", "versus", "vs", "between")
        return any(_contains_term(normalized, term) for term in compare_terms)

    def _is_casual_message(self, question: str, history: list[dict] | None = None) -> bool:
        normalized = question.lower().strip()
        if not normalized:
            return False
        if self._extract_patient_index(normalized, history=history) is not None:
            return False
        dataset_hints = set(DATASET_HINTS)
        if self.bundle is not None:
            dataset_hints.update({"target", "label", "class", "feature", "features", "importance", "column", "columns", "dataset", "rows"})
            dataset_hints.update(column.lower() for column in self.bundle.feature_names)
            dataset_hints.add(self.bundle.target_column.lower())
        if any(_contains_term(normalized, hint) for hint in dataset_hints):
            return False
        return any(_contains_term(normalized, term) for term in GREETING_TERMS)

    def _is_offtopic_message(self, question: str, history: list[dict] | None = None) -> bool:
        normalized = question.lower().strip()
        if not normalized:
            return False
        if self._extract_patient_index(normalized, history=history) is not None:
            return False
        if self._question_is_patient_specific(normalized):
            return False
        if self._question_is_compare(normalized):
            return False
        dataset_hints = set(DATASET_HINTS)
        if self.bundle is not None:
            dataset_hints.update({"target", "label", "class", "feature", "features", "importance", "column", "columns", "dataset", "rows"})
            dataset_hints.update(column.lower() for column in self.bundle.feature_names)
            dataset_hints.add(self.bundle.target_column.lower())
        return not any(_contains_term(normalized, hint) for hint in dataset_hints)

    def _casual_payload(self, question: str) -> dict:
        normalized = question.lower()

        if "how are you" in normalized:
            intent = "how_are_you"
        elif "who are you" in normalized:
            intent = "identity"
        elif "help" in normalized:
            intent = "help"
        elif "thank" in normalized:
            intent = "gratitude"
        elif "bye" in normalized:
            intent = "farewell"
        else:
            intent = "greeting"

        return {
            "kind": "casual",
            "answer": "",
            "confidence": 100,
            "mode": "casual",
            "context": {"intent": intent},
        }

    def _fallback_answer(self, question: str) -> dict:
        return {
            "answer": "Please upload a CSV dataset first, then I can analyze it and answer your questions from that data.",
            "confidence": 0,
            "mode": "fallback",
        }

    def _global_context(self) -> dict:
        assert self.bundle is not None
        top_features = _summarize_importance(self.bundle.global_importance, 5)
        actionable = _top_actionable_features(self.bundle.global_importance, 3)
        target_distribution = self.bundle.y.value_counts(normalize=True).sort_index() if self.bundle.task_type == "classification" else None

        return {
            "rows": int(len(self.bundle.X)),
            "columns": self.bundle.feature_names + [self.bundle.target_column],
            "target_column": self.bundle.target_column,
            "target_labels": self.bundle.target_labels,
            "target_distribution": {
                self.bundle.target_labels[int(index)]: int(round(float(value) * 100))
                for index, value in target_distribution.items()
            } if target_distribution is not None else {},
            "target_stats": {
                "mean": round(float(self.bundle.y.mean()), 4),
                "min": round(float(self.bundle.y.min()), 4),
                "max": round(float(self.bundle.y.max()), 4),
            } if self.bundle.task_type == "regression" else None,
            "task_type": self.bundle.task_type,
            "positive_rate_percent": int(round(float(self.bundle.y.mean()) * 100)) if len(self.bundle.target_labels) == 2 else None,
            "feature_summary": self.bundle.dataset_summary,
            "top_features": [
                {"name": name, "percent": percent} for name, percent in top_features
            ],
            "actionable_features": [
                {"name": name, "percent": percent} for name, percent in actionable
            ],
            "structured_explanation": {
                "main_factor": top_features[0][0] if top_features else None,
                "secondary_factors": [name for name, _ in top_features[1:3]],
            },
        }

    def _patient_context(self, patient_index: int) -> dict:
        assert self.bundle is not None

        instance = self.bundle.X.iloc[patient_index]
        actual_value = self.bundle.y.iloc[patient_index]
        encoded_instance = self._encode_profile(instance)
        result = apply_softmax_fusion(self.bundle.explainer.explain(encoded_instance, compute_stability=False))
        top_features = _summarize_importance(result["hybrid_importance"], 5)
        actionable = _top_actionable_features(result["hybrid_importance"], 3)
        feature_details = self._top_feature_details(instance, top_features)

        highlighted_values = {}
        for feature_name, _ in top_features[:3]:
            highlighted_values[feature_name] = float(instance[feature_name])

        payload = {
            "patient_index": patient_index,
            "predicted_label": result["pred_label"],
            "top_features": [
                {"name": name, "percent": percent} for name, percent in top_features
            ],
            "feature_details": feature_details,
            "actionable_features": [
                {"name": name, "percent": percent} for name, percent in actionable
            ],
            "highlighted_values": highlighted_values,
            "all_values": {feature: float(instance[feature]) for feature in self.bundle.feature_names},
            "structured_explanation": {
                "main_factor": feature_details[0]["name"] if feature_details else None,
                "secondary_factors": [item["name"] for item in feature_details[1:3]],
            },
            "task_type": self.bundle.task_type,
        }
        if self.bundle.task_type == "classification":
            payload["actual_label"] = self.bundle.target_labels[int(actual_value)]
            payload["confidence_percent"] = int(round(result["confidence"] * 100))
        else:
            payload["actual_value"] = round(float(actual_value), 4)
            payload["predicted_value"] = round(float(result["prediction"]), 4)
            payload["confidence_percent"] = None
        return payload

    def _comparison_context(self, first_index: int, second_index: int) -> dict:
        first = self._patient_context(first_index)
        second = self._patient_context(second_index)
        shared = []
        for feature in first["top_features"]:
            if any(other["name"] == feature["name"] for other in second["top_features"]):
                shared.append(feature["name"])

        return {
            "first_patient": first,
            "second_patient": second,
            "shared_top_features": shared[:3],
        }

    def _synthetic_context(self, profile: pd.Series, provided_features: list[str]) -> dict:
        assert self.bundle is not None
        result = apply_softmax_fusion(self.bundle.explainer.explain(self._encode_profile(profile), compute_stability=False))
        top_features = _summarize_importance(result["hybrid_importance"], 5)
        actionable = _top_actionable_features(result["hybrid_importance"], 3)
        feature_details = self._top_feature_details(profile, top_features)
        highlighted_values = {feature: float(profile[feature]) for feature in provided_features}

        payload = {
            "profile_type": "synthetic",
            "predicted_label": result["pred_label"],
            "provided_features": provided_features,
            "top_features": [{"name": name, "percent": percent} for name, percent in top_features],
            "feature_details": feature_details,
            "actionable_features": [{"name": name, "percent": percent} for name, percent in actionable],
            "values": {feature: float(profile[feature]) for feature in self.bundle.feature_names},
            "highlighted_values": highlighted_values,
            "task_type": self.bundle.task_type,
            "structured_explanation": {
                "main_factor": feature_details[0]["name"] if feature_details else None,
                "secondary_factors": [item["name"] for item in feature_details[1:3]],
            },
        }
        if self.bundle.task_type == "classification":
            payload["confidence_percent"] = int(round(result["confidence"] * 100))
        else:
            payload["predicted_value"] = round(float(result["prediction"]), 4)
            payload["confidence_percent"] = None
        return payload

    def _synthetic_comparison_context(
        self,
        changed_feature: str,
        first_profile: pd.Series,
        second_profile: pd.Series,
    ) -> dict:
        first = self._synthetic_context(first_profile, [changed_feature])
        second = self._synthetic_context(second_profile, [changed_feature])
        return {
            "profile_type": "synthetic_compare",
            "changed_feature": changed_feature,
            "first_scenario": first,
            "second_scenario": second,
            "delta": round(float(second_profile[changed_feature] - first_profile[changed_feature]), 3),
        }

    def _build_generic_payload(self, question: str, history: list[dict], mentioned_features: list[str]) -> dict:
        assert self.bundle is not None
        patient_indices = self._extract_patient_indices(question, history=history)

        if self._question_is_compare(question):
            if len(patient_indices) >= 2:
                first_index, second_index = patient_indices[:2]
                first_valid = 0 <= first_index < len(self.bundle.X)
                second_valid = 0 <= second_index < len(self.bundle.X)
                if not first_valid or not second_valid:
                    return {
                        "kind": "clarify",
                        "answer": f"Please use row numbers between 0 and {len(self.bundle.X) - 1}.",
                        "confidence": 0,
                        "mode": "model",
                        "context": {"needs_two_patient_indices": True},
                    }
                return {
                    "kind": "compare",
                    "answer": "",
                    "confidence": min(
                        self._patient_context(first_index).get("confidence_percent") or 90,
                        self._patient_context(second_index).get("confidence_percent") or 90,
                    ),
                    "mode": "model",
                    "context": {**self._comparison_context(first_index, second_index), "mentioned_features": mentioned_features},
                }
            return {
                "kind": "clarify",
                "answer": "",
                "confidence": 0,
                "mode": "model",
                "context": {"needs_two_patient_indices": True},
            }

        patient_index = patient_indices[0] if patient_indices else None
        if patient_index is not None:
            return {
                "kind": "patient",
                "answer": "",
                "confidence": self._patient_context(patient_index).get("confidence_percent", 90)
                if 0 <= patient_index < len(self.bundle.X)
                else 0,
                "mode": "model",
                "context": {
                    **self._patient_context(patient_index),
                    "mentioned_features": mentioned_features,
                }
                if 0 <= patient_index < len(self.bundle.X)
                else {"patient_index": patient_index, "valid": False},
            }

        return {
            "kind": "dataset",
            "answer": "",
            "confidence": 90,
            "mode": "model",
            "context": {**self._global_context(), "mentioned_features": mentioned_features},
        }

    def build_response_payload(self, question: str, history: list[dict] | None = None) -> dict:
        history = history or []

        if self._is_casual_message(question, history=history):
            return self._casual_payload(question)

        if not self.ready:
            grounded = self._fallback_answer(question)
            return {
                "kind": "dataset",
                "answer": grounded["answer"],
                "confidence": grounded.get("confidence", 0),
                "mode": grounded.get("mode", "fallback"),
                "context": {
                    "dataset_ready": False,
                    "error": self.error,
                },
            }

        assert self.bundle is not None
        mentioned_features = _extract_feature_mentions(question, self.bundle.feature_names)

        if self.bundle.dataset_mode != "diabetes":
            return self._build_generic_payload(question, history, mentioned_features)

        custom_change = self._parse_change_scenarios(question.lower())
        if custom_change is not None:
            changed_feature, first_profile, second_profile = custom_change
            context = self._synthetic_comparison_context(changed_feature, first_profile, second_profile)
            context["mentioned_features"] = mentioned_features or [changed_feature]
            return {
                "kind": "custom_compare",
                "answer": "",
                "confidence": min(
                    context["first_scenario"]["confidence_percent"],
                    context["second_scenario"]["confidence_percent"],
                ),
                "mode": "model",
                "context": context,
            }

        custom_profile, provided_features = self._parse_custom_profile(question)
        if custom_profile is not None:
            context = self._synthetic_context(custom_profile, provided_features)
            context["mentioned_features"] = mentioned_features
            return {
                "kind": "custom_patient",
                "answer": "",
                "confidence": context["confidence_percent"],
                "mode": "model",
                "context": context,
            }

        patient_indices = self._extract_patient_indices(question, history=history)

        if self._question_is_compare(question):
            if len(patient_indices) >= 2:
                first_index, second_index = patient_indices[:2]
                first_valid = 0 <= first_index < len(self.bundle.X)
                second_valid = 0 <= second_index < len(self.bundle.X)
                if not first_valid or not second_valid:
                    return {
                        "kind": "clarify",
                        "answer": (
                            f"I can compare patients when both row numbers are valid. Please use values between 0 and {len(self.bundle.X) - 1}."
                        ),
                        "confidence": 0,
                        "mode": "model",
                        "context": {"needs_two_patient_indices": True},
                    }

                comparison = self._comparison_context(first_index, second_index)
                first_top = comparison["first_patient"]["top_features"][:2]
                second_top = comparison["second_patient"]["top_features"][:2]
                return {
                    "kind": "compare",
                    "answer": "",
                    "confidence": min(
                        comparison["first_patient"]["confidence_percent"],
                        comparison["second_patient"]["confidence_percent"],
                    ),
                    "mode": "model",
                    "context": {**comparison, "mentioned_features": mentioned_features},
                }

            return {
                "kind": "clarify",
                "answer": "",
                "confidence": 0,
                "mode": "model",
                "context": {"needs_two_patient_indices": True},
            }

        patient_index = patient_indices[0] if patient_indices else None
        if patient_index is not None:
            return {
                "kind": "patient",
                "answer": "",
                "confidence": self._patient_context(patient_index).get("confidence_percent", 0)
                if 0 <= patient_index < len(self.bundle.X)
                else 0,
                "mode": "model",
                "context": {
                    **self._patient_context(patient_index),
                    "mentioned_features": mentioned_features,
                }
                if 0 <= patient_index < len(self.bundle.X)
                else {"patient_index": patient_index, "valid": False},
            }

        if self._question_is_patient_specific(question):
            remembered = self._find_recent_patient_indices(history)
            if remembered:
                patient_index = remembered[0]
                return {
                    "kind": "patient",
                    "answer": "",
                    "confidence": self._patient_context(patient_index).get("confidence_percent", 0)
                    if 0 <= patient_index < len(self.bundle.X)
                    else 0,
                    "mode": "model",
                    "context": {
                        **self._patient_context(patient_index),
                        "mentioned_features": mentioned_features,
                        "resolved_from_history": True,
                    }
                    if 0 <= patient_index < len(self.bundle.X)
                    else {"patient_index": patient_index, "valid": False},
                }
            return {
                "kind": "clarify",
                "answer": "",
                "confidence": 0,
                "mode": "model",
                "context": {"needs_patient_index": True},
            }

        return {
            "kind": "dataset",
            "answer": "",
            "confidence": 85,
            "mode": "model",
            "context": {**self._global_context(), "mentioned_features": mentioned_features},
        }

    def answer(self, question: str, history: list[dict] | None = None) -> dict:
        payload = self.build_response_payload(question, history=history)
        return {
            "answer": payload["answer"],
            "confidence": payload.get("confidence", 0),
            "mode": payload.get("mode", "model"),
        }
