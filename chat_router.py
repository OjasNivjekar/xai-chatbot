from __future__ import annotations

import json
import re

import pandas as pd
from ollama_adapter import OllamaChatAdapter
from xai_chat import ACTIONABLE_FEATURES, DiabetesChatAssistant, FEATURE_ALIASES, NORMAL_RANGES


def normalize_question(question: str) -> str:
    return re.sub(r"\s+", " ", question.lower().strip())


def has_any(normalized: str, phrases: tuple[str, ...]) -> bool:
    return any(phrase in normalized for phrase in phrases)


def format_value(value: float) -> str:
    rounded = round(float(value), 2)
    if rounded.is_integer():
        return str(int(rounded))
    return f"{rounded:.2f}"


def get_dataset_frame(assistant: DiabetesChatAssistant):
    if assistant.bundle is None or not assistant.ready:
        return None
    return assistant.bundle.X.assign(Outcome=assistant.bundle.y)


def detect_feature_reference(question: str) -> str | None:
    normalized = normalize_question(question)
    for canonical, aliases in FEATURE_ALIASES.items():
        candidates = [canonical.lower(), *(alias.lower() for alias in aliases)]
        for alias in candidates:
            if re.search(rf"\b{re.escape(alias)}\b", normalized):
                return canonical
    if re.search(r"\boutcome\b", normalized) or re.search(r"\btarget\b", normalized):
        return "Outcome"
    return None


def detect_feature_mentions_in_order(question: str) -> list[str]:
    normalized = normalize_question(question)
    matches: list[tuple[int, str]] = []
    for canonical, aliases in FEATURE_ALIASES.items():
        candidates = [canonical.lower(), *(alias.lower() for alias in aliases)]
        for alias in candidates:
            match = re.search(rf"\b{re.escape(alias)}\b", normalized)
            if match:
                matches.append((match.start(), canonical))
                break
    matches.sort(key=lambda item: item[0])
    ordered = []
    for _, name in matches:
        if name not in ordered:
            ordered.append(name)
    return ordered


def get_global_factor_parts(assistant: DiabetesChatAssistant, limit: int = 3) -> list[tuple[str, int]]:
    if assistant.bundle is None:
        return []
    importance = assistant.bundle.global_importance.sort_values(ascending=False)
    total = float(importance.sum()) or 1.0
    return [(name, int(round((value / total) * 100))) for name, value in importance.head(limit).items()]


def get_global_factor_map(assistant: DiabetesChatAssistant) -> dict[str, int]:
    if assistant.bundle is None:
        return {}
    importance = assistant.bundle.global_importance.sort_values(ascending=False)
    total = float(importance.sum()) or 1.0
    return {name: int(round((value / total) * 100)) for name, value in importance.items()}


def describe_imbalance(rows: int, positive_count: int, negative_count: int) -> str:
    positive_rate = int(round((positive_count / rows) * 100))
    negative_rate = 100 - positive_rate
    if abs(negative_rate - positive_rate) < 10:
        strength = "fairly balanced"
    elif abs(negative_rate - positive_rate) < 35:
        strength = "moderately imbalanced"
    else:
        strength = "strongly imbalanced"
    return (
        f"In your dataset, {negative_count} out of {rows} patients are non-diabetic and {positive_count} out of {rows} are diabetic. "
        f"That is about {negative_rate}% versus {positive_rate}%, so the class balance is {strength} toward non-diabetic cases."
    )


def build_feature_stats_answer(assistant: DiabetesChatAssistant, feature_name: str, question: str) -> str | None:
    df = get_dataset_frame(assistant)
    if df is None or feature_name not in df.columns:
        return None

    normalized = normalize_question(question)
    series = df[feature_name]
    mean_value = format_value(series.mean())
    median_value = format_value(series.median())
    min_value = format_value(series.min())
    max_value = format_value(series.max())
    q25_value = format_value(series.quantile(0.25))
    q75_value = format_value(series.quantile(0.75))
    std_value = format_value(series.std())
    missing_count = int(series.isna().sum())

    if has_any(normalized, ("missing", "null", "empty", "blank")):
        return f"In your dataset, {feature_name} has {missing_count} missing values."
    if feature_name in NORMAL_RANGES and has_any(normalized, ("normal range", "healthy range", "normal", "healthy")):
        low, high, label = NORMAL_RANGES[feature_name]
        return f"For {feature_name}, the reference {label} is {format_value(low)} to {format_value(high)}."
    if has_any(normalized, ("average", "mean", "avg")):
        return f"In your dataset, the average {feature_name} is {mean_value}."
    if "median" in normalized:
        return f"In your dataset, the median {feature_name} is {median_value}."
    if has_any(normalized, ("standard deviation", "std", "variation")):
        return f"In your dataset, the standard deviation of {feature_name} is {std_value}."
    if has_any(normalized, ("minimum", "lowest", "smallest", "min ")) or normalized.endswith(" min"):
        return f"In your dataset, the minimum {feature_name} is {min_value}."
    if has_any(normalized, ("maximum", "highest", "largest", "max ")) or normalized.endswith(" max"):
        return f"In your dataset, the maximum {feature_name} is {max_value}."
    if "range" in normalized:
        return f"In your dataset, {feature_name} ranges from {min_value} to {max_value}."
    if has_any(normalized, ("quartile", "distribution", "spread", "summary", "describe")):
        return (
            f"In your dataset, {feature_name} has a mean of {mean_value}, a median of {median_value}, "
            f"and a range from {min_value} to {max_value}. The middle 50% of values run from {q25_value} to {q75_value}."
        )
    return None


def build_dataset_fact_answer(assistant: DiabetesChatAssistant, question: str) -> str | None:
    normalized = normalize_question(question)
    df = get_dataset_frame(assistant)
    if df is None:
        return None

    rows = int(len(df))
    columns = list(df.columns)
    positive_count = int(df["Outcome"].sum())
    positive_rate = int(round((positive_count / rows) * 100))
    negative_count = rows - positive_count
    negative_rate = 100 - positive_rate
    missing_total = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    feature_name = detect_feature_reference(question)
    feature_mentions = detect_feature_mentions_in_order(question)
    interaction_phrases = (
        "if ",
        "same ",
        "already high",
        "still add",
        "still matter",
        "deciding factor",
        "matter more",
        "compared to",
        "which one",
    )

    if feature_name == "Outcome" and has_any(
        normalized,
        ("what does outcome mean", "what is outcome", "what is the outcome", "what is the target", "what does target mean"),
    ):
        return "In this dataset, the Outcome column is the diabetes label. Outcome = 1 means diabetic and Outcome = 0 means non-diabetic."

    if feature_name and not (len(feature_mentions) >= 2 and has_any(normalized, interaction_phrases)):
        feature_answer = build_feature_stats_answer(assistant, feature_name, question)
        if feature_answer:
            return feature_answer

    diabetic_phrases = (
        "how many diabetic",
        "how many are diabetic",
        "how many patients are diabetic",
        "diabetic patients",
        "positive rate",
        "diabetes rate",
        "diabetic count",
        "diabetes prevalence",
    )
    non_diabetic_phrases = (
        "how many non diabetic",
        "how many non-diabetic",
        "how many are non diabetic",
        "how many are non-diabetic",
        "non diabetic patients",
        "non-diabetic patients",
        "non diabetic count",
        "non-diabetic count",
    )
    row_phrases = (
        "how many patients",
        "number of patients",
        "total patients",
        "patient count",
        "count of patients",
        "patients are present",
        "patients present",
        "how many rows",
        "number of rows",
        "total rows",
        "total number of rows",
        "rows are present",
        "dataset contains",
        "dataset contain",
        "dataset size",
        "how big is the dataset",
        "size of the dataset",
    )
    column_count_phrases = (
        "how many columns",
        "number of columns",
        "total columns",
        "columns are there",
    )
    column_name_phrases = (
        "which columns",
        "what columns",
        "column names",
        "features in this dataset",
        "columns in this dataset",
    )
    missing_phrases = (
        "missing values",
        "null values",
        "empty values",
        "blank values",
        "missing data",
    )
    duplicate_phrases = (
        "duplicate rows",
        "duplicates",
        "duplicate records",
    )
    summary_phrases = (
        "dataset summary",
        "summary of dataset",
        "overview of dataset",
        "describe dataset",
        "summarize dataset",
    )
    imbalance_phrases = (
        "class imbalance",
        "imbalanced",
        "imbalance",
        "balanced dataset",
        "class balance",
    )

    if has_any(normalized, imbalance_phrases):
        return describe_imbalance(rows, positive_count, negative_count)
    if has_any(normalized, non_diabetic_phrases):
        return f"In your dataset, {negative_count} out of {rows} patients are non-diabetic, which is about {negative_rate}%."
    if has_any(normalized, diabetic_phrases):
        return f"In your dataset, {positive_count} out of {rows} patients are diabetic, which is about {positive_rate}%."
    if has_any(normalized, column_count_phrases):
        return f"Your dataset has {len(columns)} columns."
    if has_any(normalized, column_name_phrases):
        return "The columns in your dataset are " + ", ".join(columns) + "."
    if has_any(normalized, missing_phrases):
        return f"In your dataset, there are {missing_total} missing values in total."
    if has_any(normalized, duplicate_phrases):
        return f"In your dataset, there are {duplicate_rows} duplicate rows."
    if has_any(normalized, summary_phrases):
        return (
            f"Your dataset has {rows} rows and {len(columns)} columns. "
            f"There are {positive_count} diabetic rows and {negative_count} non-diabetic rows. "
            f"It has {missing_total} missing values and {duplicate_rows} duplicate rows."
        )
    if has_any(normalized, row_phrases):
        return f"Your dataset contains {rows} rows."

    return None


def build_dataset_concept_answer(assistant: DiabetesChatAssistant, question: str, response_payload: dict) -> str | None:
    normalized = normalize_question(question)
    context = response_payload.get("context", {})
    top_features = context.get("top_features", [])
    mentioned_features = context.get("mentioned_features", [])
    feature_name = mentioned_features[0] if mentioned_features else detect_feature_reference(question)
    all_mentions = detect_feature_mentions_in_order(question)
    factor_map = get_global_factor_map(assistant)
    rows = int(len(get_dataset_frame(assistant))) if get_dataset_frame(assistant) is not None else 0
    positive_count = int(assistant.bundle.y.sum()) if assistant.bundle is not None else 0
    negative_count = rows - positive_count

    conceptual_phrases = (
        "on what basis",
        "what basis",
        "how is diabetes judged",
        "how diabetes is judged",
        "how is diabetes determined",
        "how diabetes is determined",
        "how is diabetes decided",
        "how diabetes is decided",
        "how is diabetes classified",
        "how diabetes is classified",
        "what is outcome",
        "what is the outcome",
        "what does outcome mean",
        "what is the target",
        "how does the model decide",
        "how does the model predict",
        "how is prediction made",
    )
    factor_phrases = (
        "most important factors",
        "which factors affect",
        "what factors affect",
        "which features affect",
        "what features affect",
        "top factors",
        "top features",
        "feature importance",
        "what matters most",
    )
    reduce_phrases = ("reduce", "lower", "improve", "prevent", "control", "manage", "better", "decrease")
    comparison_phrases = ("which matters more", "matter more than", "compared to", "stronger factor")
    conditional_phrases = ("if ", "same ", "already high", "still add", "still matter", "deciding factor")

    if feature_name == "Outcome":
        return "In this dataset, the Outcome column is the diabetes label. Outcome = 1 means diabetic and Outcome = 0 means non-diabetic."

    if has_any(normalized, conceptual_phrases):
        factors = get_global_factor_parts(assistant, 3)
        if factors:
            factor_text = ", ".join(f"{name} ({percent}%)" for name, percent in factors)
            return (
                "In this dataset, whether a patient is diabetic is stored in the Outcome column. "
                "When the app makes a prediction, it uses the patient features to estimate diabetes risk. "
                f"The strongest overall drivers are {factor_text}."
            )
        return (
            "In this dataset, whether a patient is diabetic is stored in the Outcome column. "
            "The app then uses the patient features to estimate diabetes risk."
        )

    if has_any(normalized, ("class imbalance", "imbalance", "imbalanced", "class balance")) and rows:
        return describe_imbalance(rows, positive_count, negative_count)

    if len(all_mentions) >= 2 and has_any(normalized, comparison_phrases):
        first = all_mentions[-2]
        second = all_mentions[-1]
        if first in factor_map and second in factor_map:
            if factor_map[first] >= factor_map[second]:
                return (
                    f"In your dataset overall, {first} matters more than {second}. "
                    f"{first} contributes about {factor_map[first]}% of the overall signal, while {second} contributes about {factor_map[second]}%."
                )
            return (
                f"In your dataset overall, {second} matters more than {first}. "
                f"{second} contributes about {factor_map[second]}% of the overall signal, while {first} contributes about {factor_map[first]}%."
            )

    if has_any(normalized, ("only knew", "cover most of the predictive signal", "cover most of the signal", "most of the predictive signal")):
        selected = [feature for feature in all_mentions if feature in factor_map]
        if selected:
            coverage = sum(factor_map[feature] for feature in selected)
            feature_text = ", ".join(selected)
            if coverage >= 60:
                strength = "would cover most of the overall signal"
            elif coverage >= 40:
                strength = "would cover a large share of the overall signal"
            else:
                strength = "would only cover part of the overall signal"
            return (
                f"In your dataset, {feature_text} together account for about {coverage}% of the overall signal, so they {strength}."
            )

    if has_any(normalized, ("less actionable", "not actionable", "important overall but less actionable")):
        ranked = [(feature, percent) for feature, percent in factor_map.items() if feature not in ACTIONABLE_FEATURES]
        if ranked:
            feature, percent = ranked[0]
            return (
                f"In your dataset, {feature} looks important overall but less actionable in practice. "
                f"It contributes about {percent}% of the overall signal, but it is not as directly changeable as factors like Glucose or BMI."
            )

    if len(all_mentions) >= 3 and has_any(normalized, ("which one changes the interpretation most", "which changes the interpretation most")):
        candidates = [(feature, factor_map.get(feature, 0)) for feature in all_mentions if feature in factor_map]
        if candidates:
            best_feature, best_percent = max(candidates, key=lambda item: item[1])
            ordered = ", ".join(f"{feature} ({percent}%)" for feature, percent in sorted(candidates, key=lambda item: item[1], reverse=True))
            return (
                f"For otherwise similar patients in your dataset, {best_feature} would be the strongest of those features. "
                f"Among the features you named, the ordering is {ordered}."
            )

    if has_any(normalized, ("normal glucose", "high bmi", "very high bmi")) and ("glucose" in normalized and "bmi" in normalized):
        glucose_pct = factor_map.get("Glucose", 0)
        bmi_pct = factor_map.get("BMI", 0)
        return (
            f"In your dataset, high BMI still adds meaningful risk even when Glucose is normal, but it is usually a secondary signal compared with Glucose. "
            f"BMI contributes about {bmi_pct}% overall, while Glucose contributes about {glucose_pct}%."
        )

    if has_any(normalized, ("increase risk", "decrease risk", "tend to increase risk", "sometimes decrease")):
        top_three = get_global_factor_parts(assistant, 3)
        if len(top_three) >= 3:
            return (
                f"In your dataset, higher {top_three[0][0]}, {top_three[1][0]}, and {top_three[2][0]} tend to be the main signals linked with higher diabetes risk. "
                "No major feature stands out as consistently pushing risk upward on its own in the opposite direction across the whole dataset; lower values mainly reduce risk relative to higher ones."
            )

    if len(all_mentions) >= 2 and has_any(normalized, conditional_phrases):
        last_feature = all_mentions[-1]
        if last_feature in factor_map:
            percent = factor_map[last_feature]
            if percent >= 15:
                strength = "still looks like a meaningful secondary signal overall"
            elif percent >= 8:
                strength = "still matters, but more as a supporting factor"
            else:
                strength = "does not look like one of the stronger signals overall"
            return f"In your dataset overall, {last_feature} {strength}. It contributes about {percent}% of the total signal."

    if feature_name and top_features:
        match = next((item for item in top_features if item["name"] == feature_name), None)
        if match:
            rank = top_features.index(match) + 1
            return (
                f"In your dataset overall, {feature_name} is one of the stronger factors. "
                f"It contributes about {match['percent']}% of the overall signal and ranks #{rank} among the main drivers."
            )
        return f"In your dataset overall, {feature_name} is not one of the strongest global drivers."

    if has_any(normalized, factor_phrases) or top_features:
        factors = top_features[:3] if top_features else [{"name": n, "percent": p} for n, p in get_global_factor_parts(assistant, 3)]
        if len(factors) >= 3:
            return (
                f"In your dataset, the strongest overall factors are {factors[0]['name']} at about {factors[0]['percent']}%, "
                f"{factors[1]['name']} at about {factors[1]['percent']}%, and {factors[2]['name']} at about {factors[2]['percent']}%."
            )

    if has_any(normalized, reduce_phrases):
        actionable = context.get("actionable_features", [])
        if len(actionable) >= 2:
            return (
                f"In your dataset, the most actionable areas are {actionable[0]['name']} and {actionable[1]['name']}. "
                f"They contribute about {actionable[0]['percent']}% and {actionable[1]['percent']}% of the overall signal."
            )

    return None


def build_preclassified_dataset_concept_answer(assistant: DiabetesChatAssistant, question: str) -> str | None:
    normalized = normalize_question(question)
    conceptual_phrases = (
        "on what basis",
        "what basis",
        "how is diabetes judged",
        "how diabetes is judged",
        "how is diabetes determined",
        "how diabetes is determined",
        "how is diabetes decided",
        "how diabetes is decided",
        "how is diabetes classified",
        "how diabetes is classified",
        "what is outcome",
        "what does outcome mean",
        "what is the target",
        "how does the model decide",
        "how does the model predict",
        "how is prediction made",
        "matter overall",
        "same glucose and bmi",
        "same bmi and glucose",
        "same glucose",
        "same bmi",
        "which matters more",
        "matter more than",
        "compared to",
    )
    if not has_any(normalized, conceptual_phrases):
        return None

    if "outcome" in normalized or "target" in normalized:
        return "In this dataset, the Outcome column is the diabetes label. Outcome = 1 means diabetic and Outcome = 0 means non-diabetic."

    mentions = detect_feature_mentions_in_order(question)
    feature_name = mentions[-2] if len(mentions) >= 2 and has_any(normalized, ("matter more than", "compared to")) else (mentions[-1] if mentions else detect_feature_reference(question))
    factors = get_global_factor_parts(assistant, 5)
    factor_map = {name: percent for name, percent in factors}

    if feature_name and has_any(normalized, ("matter overall", "which matters more", "matter more than", "compared to")):
        comparison_feature = None
        if len(mentions) >= 2:
            comparison_feature = mentions[-1] if mentions[-1] != feature_name else mentions[-2]
        else:
            for candidate in FEATURE_ALIASES:
                if candidate == feature_name:
                    continue
                if re.search(rf"\b{re.escape(candidate.lower())}\b", normalized):
                    comparison_feature = candidate
                    break
                for alias in FEATURE_ALIASES[candidate]:
                    if re.search(rf"\b{re.escape(alias.lower())}\b", normalized):
                        comparison_feature = candidate
                        break
                if comparison_feature:
                    break

        if comparison_feature and feature_name in factor_map and comparison_feature in factor_map:
            if factor_map[feature_name] >= factor_map[comparison_feature]:
                return (
                    f"In your dataset overall, {feature_name} matters more than {comparison_feature}. "
                    f"{feature_name} contributes about {factor_map[feature_name]}% of the overall signal, while {comparison_feature} contributes about {factor_map[comparison_feature]}%."
                )
            return (
                f"In your dataset overall, {comparison_feature} matters more than {feature_name}. "
                f"{comparison_feature} contributes about {factor_map[comparison_feature]}% of the overall signal, while {feature_name} contributes about {factor_map[feature_name]}%."
            )

    factors = get_global_factor_parts(assistant, 3)
    if factors:
        factor_text = ", ".join(f"{name} ({percent}%)" for name, percent in factors)
        return (
            "In this dataset, whether a patient is diabetic is stored in the Outcome column. "
            "When the app makes a prediction, it uses the patient features to estimate diabetes risk. "
            f"The strongest overall drivers are {factor_text}."
        )
    return (
        "In this dataset, whether a patient is diabetic is stored in the Outcome column. "
        "The app then uses the patient features to estimate diabetes risk."
    )


def build_structured_lines(context: dict) -> list[str]:
    feature_details = context.get("feature_details", [])
    if not feature_details:
        return []
    lines = []
    main = feature_details[0]
    lines.append(
        f"The main factor here is {main['name']}. It contributes about {main['percent']}%, "
        f"{main['direction']}, and its value is {main['value']}, which is {main['status']} compared with {main['range_text']}."
    )
    for detail in feature_details[1:3]:
        lines.append(
            f"{detail['name']} also matters. It contributes about {detail['percent']}%, "
            f"{detail['direction']}, and its value is {detail['value']}, which is {detail['status']} compared with {detail['range_text']}."
        )
    return lines


def build_patient_like_answer(question: str, context: dict, prefix: str) -> str:
    normalized = normalize_question(question)
    feature_details = context.get("feature_details", [])
    top_features = context.get("top_features", [])
    actionable = context.get("actionable_features", [])
    mentioned_features = context.get("mentioned_features", [])

    if context.get("valid") is False:
        patient_index = context.get("patient_index", "?")
        return f"I could not find patient {patient_index}. Please use a row number that exists in your dataset."

    if feature_details:
        main = feature_details[0]
        if has_any(normalized, ("main factor", "most important factor", "which factor mattered most", "top factor")):
            return (
                f"{prefix}, the main factor is {main['name']}. It contributes about {main['percent']}%, "
                f"{main['direction']}, and is {main['status']} compared with {main['range_text']}."
            )

    if mentioned_features and top_features:
        feature_name = mentioned_features[0]
        match = next((item for item in top_features if item["name"] == feature_name), None)
        if match:
            rank = top_features.index(match) + 1
            return f"{prefix}, {feature_name} contributes about {match['percent']}% and ranks #{rank} among the strongest drivers."
        return f"{prefix}, {feature_name} is not one of the strongest drivers in this case."

    if has_any(normalized, ("reduce", "lower", "improve", "prevent", "control", "manage", "better", "decrease")) and len(actionable) >= 2:
        return (
            f"{prefix}, the strongest actionable areas are {actionable[0]['name']} and {actionable[1]['name']}. "
            f"They contribute about {actionable[0]['percent']}% and {actionable[1]['percent']}% of the current signal."
        )

    lines = build_structured_lines(context)
    if has_any(normalized, ("why", "reason", "because", "explain")) and lines:
        return " ".join(lines[:2])

    if len(top_features) >= 3:
        return (
            f"{prefix}, the predicted label is {context['predicted_label']} with about {context['confidence_percent']}% confidence. "
            f"The strongest drivers are {top_features[0]['name']} at {top_features[0]['percent']}%, "
            f"{top_features[1]['name']} at {top_features[1]['percent']}%, and {top_features[2]['name']} at {top_features[2]['percent']}%."
        )
    return f"{prefix}, I need a bit more detail to explain this case clearly."


def build_compare_answer(context: dict) -> str:
    first = context.get("first_patient", {})
    second = context.get("second_patient", {})
    if not first or not second:
        return "I need two valid patients from your dataset to make a comparison."
    first_top = first.get("top_features", [])
    second_top = second.get("top_features", [])
    shared = context.get("shared_top_features", [])
    shared_text = f" They also share {', '.join(shared)} as common drivers." if shared else ""
    if first_top and second_top:
        return (
            f"In your dataset, patient {first['patient_index']} is predicted as {first['predicted_label']} with about {first['confidence_percent']}% confidence, "
            f"while patient {second['patient_index']} is predicted as {second['predicted_label']} with about {second['confidence_percent']}% confidence. "
            f"For patient {first['patient_index']}, the biggest driver is {first_top[0]['name']}, while for patient {second['patient_index']} it is {second_top[0]['name']}."
            + shared_text
        )
    return "I can compare those patients once I have enough grounded details."


def build_custom_compare_answer(context: dict) -> str:
    first = context.get("first_scenario", {})
    second = context.get("second_scenario", {})
    changed_feature = context.get("changed_feature", "the feature")
    if not first or not second:
        return "I need both scenarios to compare the effect of that change."
    if first["predicted_label"] == second["predicted_label"]:
        return (
            f"Changing {changed_feature} from {first['values'][changed_feature]} to {second['values'][changed_feature]} "
            f"does not change the predicted label. It stays {second['predicted_label']}, while the confidence moves from "
            f"{first['confidence_percent']}% to {second['confidence_percent']}%."
        )
    return (
        f"Changing {changed_feature} from {first['values'][changed_feature]} to {second['values'][changed_feature]} "
        f"changes the predicted label from {first['predicted_label']} to {second['predicted_label']}. "
        f"The confidence moves from {first['confidence_percent']}% to {second['confidence_percent']}%."
    )


def build_clarify_answer(context: dict) -> str:
    if context.get("needs_two_patient_indices"):
        return "Please give me two patient row numbers, like compare patient 12 and patient 25."
    if context.get("needs_patient_index"):
        return "Please give me a patient row number, like patient 12 or row 12."
    return "Please give me a bit more detail so I can answer clearly."


def build_casual_prompt(question: str, response_payload: dict) -> str:
    intent = response_payload.get("context", {}).get("intent", "casual")
    return (
        "You are a warm assistant inside a dataset analysis app.\n"
        "Reply briefly and naturally.\n"
        "If the user is greeting you, greet them back.\n"
        "If they ask for help, explain that you can answer dataset questions, explain patient rows, and compare cases.\n"
        "If they are off-topic, answer lightly and then mention you can help with the dataset too.\n"
        "Do not mention any patient or dataset facts unless the user asks for them.\n\n"
        f"User message: {question}\n"
        f"Intent: {intent}\n"
    )


def build_casual_answer(llm: OllamaChatAdapter, question: str, response_payload: dict) -> tuple[str, bool, str | None]:
    fallback = "I can chat with you, and I can also help you explore your dataset whenever you want."
    if not llm.enabled:
        return fallback, False, None
    try:
        return llm.generate(build_casual_prompt(question, response_payload), history=[]), True, None
    except RuntimeError as exc:
        return fallback, False, str(exc)


def detect_generic_feature_reference(assistant: DiabetesChatAssistant, question: str) -> str | None:
    if assistant.bundle is None:
        return None
    normalized = normalize_question(question)
    for column in assistant.bundle.feature_names + [assistant.bundle.target_column]:
        if re.search(rf"\b{re.escape(column.lower())}\b", normalized):
            return column
    return None


def build_generic_dataset_answer(assistant: DiabetesChatAssistant, question: str) -> str:
    assert assistant.bundle is not None
    normalized = normalize_question(question)
    df = assistant.bundle.X.assign(**{assistant.bundle.target_column: assistant.bundle.y.map(dict(enumerate(assistant.bundle.target_labels)))})
    feature_name = detect_generic_feature_reference(assistant, question)
    top_features = get_global_factor_parts(assistant, 3)
    target_distribution = assistant._global_context().get("target_distribution", {})

    if any(phrase in normalized for phrase in ("how many rows", "number of rows", "dataset size", "how many records")):
        return f"Your dataset contains {len(df)} rows."
    if any(phrase in normalized for phrase in ("how many columns", "number of columns", "total columns")):
        return f"Your dataset has {len(df.columns)} columns."
    if any(phrase in normalized for phrase in ("which columns", "column names", "features in this dataset", "what columns")):
        return "The columns in your dataset are " + ", ".join(df.columns) + "."
    if any(phrase in normalized for phrase in ("target column", "label column", "what is the target")):
        return f"The target column for this dataset is {assistant.bundle.target_column}."
    if any(phrase in normalized for phrase in ("class balance", "class distribution", "target distribution")) and target_distribution:
        parts = [f"{label}: {percent}%" for label, percent in target_distribution.items()]
        return "The target distribution in your dataset is " + ", ".join(parts) + "."
    if any(phrase in normalized for phrase in ("anomaly", "anomalies", "outlier", "outliers", "unusual values")):
        numeric_columns = assistant.bundle.feature_names
        anomaly_notes = []
        for column in numeric_columns[:5]:
            series = assistant.bundle.X[column]
            if pd.api.types.is_numeric_dtype(series):
                q1 = float(series.quantile(0.25))
                q3 = float(series.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    low = q1 - 1.5 * iqr
                    high = q3 + 1.5 * iqr
                    outlier_count = int(((series < low) | (series > high)).sum())
                    if outlier_count > 0:
                        anomaly_notes.append(f"{column} ({outlier_count})")
        if anomaly_notes:
            return "Possible outliers were detected in: " + ", ".join(anomaly_notes[:5]) + "."
        return "No strong outlier signal was detected from basic IQR checks on numeric columns."
    if any(phrase in normalized for phrase in ("trend", "trends", "pattern", "patterns")):
        top = top_features[:3]
        if top:
            feature_text = ", ".join(item[0] for item in top)
            return f"Key trends in this dataset are driven mostly by {feature_text} based on SHAP importance."
    if feature_name and feature_name in df.columns:
        series = df[feature_name]
        if any(phrase in normalized for phrase in ("average", "mean", "median", "range", "summary", "distribution")) and pd.api.types.is_numeric_dtype(series):
            return (
                f"In your dataset, {feature_name} has a mean of {format_value(series.mean())}, "
                f"a median of {format_value(series.median())}, and ranges from {format_value(series.min())} to {format_value(series.max())}."
            )
    if any(phrase in normalized for phrase in ("top factors", "top features", "feature importance", "what matters most", "which features affect", "most important features", "important features")) and top_features:
        parts = [f"{name} ({pct}%)" for name, pct in top_features[:3]]
        return "The strongest overall drivers in your dataset are " + ", ".join(parts) + "."
    if target_distribution:
        parts = [f"{label}: {percent}%" for label, percent in target_distribution.items()]
        return (
            f"Your uploaded dataset uses {assistant.bundle.target_column} as the target column. "
            f"It has {len(df)} rows, {len(df.columns)} columns, and target distribution {', '.join(parts)}."
        )
    return f"Your uploaded dataset has {len(df)} rows and uses {assistant.bundle.target_column} as the target column."


def build_generic_patient_answer(assistant: DiabetesChatAssistant, context: dict) -> str:
    if context.get("valid") is False:
        row_index = context.get("patient_index", "?")
        return f"I could not find row {row_index}. Please use a row number that exists in your dataset."
    top_features = context.get("top_features", [])
    if context.get("task_type") == "regression":
        if len(top_features) >= 3:
            return (
                f"For row {context['patient_index']}, the predicted {assistant.bundle.target_column if assistant.bundle else 'target'} value is {context.get('predicted_value')}. "
                f"The strongest drivers are {top_features[0]['name']} ({top_features[0]['percent']}%), "
                f"{top_features[1]['name']} ({top_features[1]['percent']}%), and {top_features[2]['name']} ({top_features[2]['percent']}%)."
            )
        return f"For row {context['patient_index']}, the predicted value is {context.get('predicted_value')}."
    if len(top_features) >= 3:
        return (
            f"For row {context['patient_index']}, the predicted class is {context['predicted_label']} with about {context['confidence_percent']}% confidence. "
            f"The strongest drivers are {top_features[0]['name']} ({top_features[0]['percent']}%), "
            f"{top_features[1]['name']} ({top_features[1]['percent']}%), and {top_features[2]['name']} ({top_features[2]['percent']}%)."
        )
    return f"For row {context['patient_index']}, the predicted class is {context['predicted_label']}."


def build_generic_compare_answer(context: dict) -> str:
    first = context.get("first_patient", {})
    second = context.get("second_patient", {})
    if not first or not second:
        return "I need two valid row numbers to compare those records."
    first_top = first.get("top_features", [])
    second_top = second.get("top_features", [])
    first_driver = first_top[0]["name"] if first_top else "the available features"
    second_driver = second_top[0]["name"] if second_top else "the available features"
    if context.get("first_patient", {}).get("task_type") == "regression":
        return (
            f"Row {first['patient_index']} has predicted value {first.get('predicted_value')}, while row {second['patient_index']} has predicted value {second.get('predicted_value')}. "
            f"The biggest driver for row {first['patient_index']} is {first_driver}, while for row {second['patient_index']} it is {second_driver}."
        )
    return (
        f"Row {first['patient_index']} is predicted as {first['predicted_label']} with about {first['confidence_percent']}% confidence, "
        f"while row {second['patient_index']} is predicted as {second['predicted_label']} with about {second['confidence_percent']}% confidence. "
        f"The biggest driver for row {first['patient_index']} is {first_driver}, while for row {second['patient_index']} it is {second_driver}."
    )


def build_generic_dataset_prompt(assistant: DiabetesChatAssistant, question: str) -> str:
    assert assistant.bundle is not None
    context = assistant._global_context()
    frame = assistant.bundle.X.assign(**{assistant.bundle.target_column: assistant.bundle.y})
    sample_rows = frame.head(5).to_dict(orient="records")
    return (
        "You are a data analysis assistant.\n"
        "Answer using ONLY the provided dataset context.\n"
        "Be concise, factual, and avoid invented assumptions.\n"
        "If uncertain, say what is known from the context.\n\n"
        f"User question: {question}\n\n"
        f"Task type: {assistant.bundle.task_type}\n"
        f"Target column: {assistant.bundle.target_column}\n"
        f"Columns: {context.get('columns', [])}\n"
        f"Rows: {context.get('rows')}\n"
        f"Target distribution: {context.get('target_distribution', {})}\n"
        f"Target stats: {context.get('target_stats')}\n"
        f"Top SHAP features: {context.get('top_features', [])}\n"
        f"Feature summary: {context.get('feature_summary', {})}\n"
        f"Sample rows: {sample_rows}\n"
    )


def _llm_grounded_reply(
    llm: OllamaChatAdapter,
    assistant: DiabetesChatAssistant,
    question: str,
    history: list[dict],
    response_payload: dict,
    fallback_answer: str,
) -> tuple[str, bool, str | None]:
    if not llm.enabled:
        return fallback_answer, False, None

    bundle = assistant.bundle
    context = response_payload.get("context", {})
    prompt = (
        "You are a grounded dataset assistant.\n"
        "Answer the user's question using ONLY the context below.\n"
        "Be concise, accurate, and practical.\n"
        "If context is insufficient, say what is known from context.\n\n"
        "Never mention internal words like JSON, context object, payload, prompt, tool, or model.\n"
        "Speak naturally to the user as if you directly analyzed their dataset.\n"
        "If a requested row/patient is missing, just say it is not present in the uploaded dataset.\n\n"
        f"User question: {question}\n"
        f"Intent kind: {response_payload.get('kind', 'dataset')}\n"
        f"Dataset mode: {bundle.dataset_mode if bundle is not None else 'unknown'}\n"
        f"Task type: {bundle.task_type if bundle is not None else 'unknown'}\n"
        f"Target column: {bundle.target_column if bundle is not None else 'unknown'}\n"
        f"Fallback grounded answer: {fallback_answer}\n"
        f"Grounded dataset details:\n{json.dumps(context, ensure_ascii=False)}\n"
    )

    try:
        answer = llm.generate(prompt, history=history[-8:])
        cleaned = answer.strip()
        # Guardrail: strip internal wording if the model still leaks it.
        banned_terms = ("json", "context object", "payload", "provided context", "prompt")
        if any(term in cleaned.lower() for term in banned_terms):
            cleaned = fallback_answer
        return cleaned, True, None
    except RuntimeError as exc:
        return fallback_answer, False, str(exc)


def route_answer(assistant: DiabetesChatAssistant, llm: OllamaChatAdapter, question: str, history: list[dict]) -> tuple[dict, str, bool, str | None]:
    if assistant.bundle is not None and assistant.bundle.dataset_mode == "generic":
        response_payload = assistant.build_response_payload(question, history=history)
        kind = response_payload.get("kind", "dataset")
        context = response_payload.get("context", {})
        normalized = normalize_question(question)
        generic_dataset_phrases = (
            "feature",
            "features",
            "importance",
            "dataset",
            "summary",
            "rows",
            "columns",
            "target",
            "label",
            "class",
            "trend",
            "trends",
            "pattern",
            "anomaly",
            "anomalies",
            "outlier",
            "sales",
            "revenue",
            "increasing",
            "decreasing",
        )
        if kind == "casual" and any(phrase in normalized for phrase in generic_dataset_phrases):
            kind = "dataset"
            response_payload["kind"] = "dataset"

        if kind == "casual":
            answer, llm_used, llm_error = build_casual_answer(llm, question, response_payload)
            return response_payload, answer, llm_used, llm_error
        if kind == "clarify":
            return response_payload, build_clarify_answer(context), False, None
        if kind == "patient":
            fallback = build_generic_patient_answer(assistant, context)
            answer, llm_used, llm_error = _llm_grounded_reply(llm, assistant, question, history, response_payload, fallback)
            return response_payload, answer, llm_used, llm_error
        if kind == "compare":
            fallback = build_generic_compare_answer(context)
            answer, llm_used, llm_error = _llm_grounded_reply(llm, assistant, question, history, response_payload, fallback)
            return response_payload, answer, llm_used, llm_error
        if kind in {"custom_patient", "custom_compare"}:
            return response_payload, "Custom what-if inputs are only available for the diabetes preset right now. Row-based explanations still work for this dataset.", False, None

        fallback = build_generic_dataset_answer(assistant, question)
        answer, llm_used, llm_error = _llm_grounded_reply(llm, assistant, question, history, response_payload, fallback)
        return response_payload, answer, llm_used, llm_error

    dataset_fact = build_dataset_fact_answer(assistant, question)
    if dataset_fact:
        payload = {"kind": "dataset", "confidence": 100, "mode": "model", "context": {}}
        return payload, dataset_fact, False, None

    dataset_concept = build_preclassified_dataset_concept_answer(assistant, question)
    if dataset_concept:
        payload = {"kind": "dataset", "confidence": 95, "mode": "model", "context": {}}
        return payload, dataset_concept, False, None

    response_payload = assistant.build_response_payload(question, history=history)
    kind = response_payload.get("kind", "dataset")
    context = response_payload.get("context", {})

    if kind == "casual":
        answer, llm_used, llm_error = build_casual_answer(llm, question, response_payload)
        return response_payload, answer, llm_used, llm_error

    if kind == "clarify":
        return response_payload, build_clarify_answer(context), False, None

    if kind == "dataset":
        concept_answer = build_dataset_concept_answer(assistant, question, response_payload)
        if concept_answer:
            answer, llm_used, llm_error = _llm_grounded_reply(llm, assistant, question, history, response_payload, concept_answer)
            return response_payload, answer, llm_used, llm_error
        factors = get_global_factor_parts(assistant, 3)
        if len(factors) >= 3:
            answer = (
                f"In your dataset, the strongest overall factors are {factors[0][0]} at about {factors[0][1]}%, "
                f"{factors[1][0]} at about {factors[1][1]}%, and {factors[2][0]} at about {factors[2][1]}%."
            )
        else:
            answer = "I can answer dataset-level questions once the dataset is loaded."
        answer, llm_used, llm_error = _llm_grounded_reply(llm, assistant, question, history, response_payload, answer)
        return response_payload, answer, llm_used, llm_error

    if kind == "patient":
        prefix = f"For patient {context['patient_index']} in your dataset"
        fallback = build_patient_like_answer(question, context, prefix)
        answer, llm_used, llm_error = _llm_grounded_reply(llm, assistant, question, history, response_payload, fallback)
        return response_payload, answer, llm_used, llm_error

    if kind == "custom_patient":
        prefix = "For the values you gave me"
        fallback = build_patient_like_answer(question, context, prefix)
        answer, llm_used, llm_error = _llm_grounded_reply(llm, assistant, question, history, response_payload, fallback)
        return response_payload, answer, llm_used, llm_error

    if kind == "compare":
        fallback = build_compare_answer(context)
        answer, llm_used, llm_error = _llm_grounded_reply(llm, assistant, question, history, response_payload, fallback)
        return response_payload, answer, llm_used, llm_error

    if kind == "custom_compare":
        fallback = build_custom_compare_answer(context)
        answer, llm_used, llm_error = _llm_grounded_reply(llm, assistant, question, history, response_payload, fallback)
        return response_payload, answer, llm_used, llm_error

    return response_payload, "I can help with your dataset if you ask a dataset or patient question.", False, None
