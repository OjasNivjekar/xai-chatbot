import os
from io import BytesIO
import json
import re

import pandas as pd
from flask import Flask, jsonify, render_template, request

from chat_router import route_answer
from ollama_adapter import OllamaChatAdapter
from xai_chat import DiabetesChatAssistant, FEATURE_ALIASES, NORMAL_RANGES


app = Flask(__name__)
assistant = DiabetesChatAssistant()
llm = OllamaChatAdapter()


def normalize_question(question: str) -> str:
    return re.sub(r"\s+", " ", question.lower().strip())


def format_value(value: float) -> str:
    rounded = round(float(value), 2)
    if rounded.is_integer():
        return str(int(rounded))
    return f"{rounded:.2f}"


def get_dataset_frame():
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


def build_feature_stats_answer(feature_name: str, question: str) -> str | None:
    df = get_dataset_frame()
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
    missing_count = int(series.isna().sum())
    std_value = format_value(series.std())

    if any(term in normalized for term in ("missing", "null", "empty", "blank")):
        return f"In your dataset, {feature_name} has {missing_count} missing values."

    if feature_name in NORMAL_RANGES and any(term in normalized for term in ("normal range", "healthy range", "normal", "healthy")):
        low, high, label = NORMAL_RANGES[feature_name]
        return f"For {feature_name}, the reference {label} is {format_value(low)} to {format_value(high)}."

    if any(term in normalized for term in ("average", "mean", "avg")):
        return f"In your dataset, the average {feature_name} is {mean_value}."

    if "median" in normalized:
        return f"In your dataset, the median {feature_name} is {median_value}."

    if any(term in normalized for term in ("standard deviation", "std", "variation")):
        return f"In your dataset, the standard deviation of {feature_name} is {std_value}."

    if any(term in normalized for term in ("minimum", "lowest", "smallest", "min ")) or normalized.endswith(" min"):
        return f"In your dataset, the minimum {feature_name} is {min_value}."

    if any(term in normalized for term in ("maximum", "highest", "largest", "max ")) or normalized.endswith(" max"):
        return f"In your dataset, the maximum {feature_name} is {max_value}."

    if "range" in normalized:
        return f"In your dataset, {feature_name} ranges from {min_value} to {max_value}."

    if any(term in normalized for term in ("quartile", "distribution", "spread", "summary", "describe")):
        return (
            f"In your dataset, {feature_name} has a mean of {mean_value}, a median of {median_value}, "
            f"and a range from {min_value} to {max_value}. The middle 50% of values run from {q25_value} to {q75_value}."
        )

    return None


def build_direct_grounded_answer(question: str, response_payload: dict) -> str | None:
    normalized = question.lower().strip()
    kind = response_payload.get("kind", "dataset")
    context = response_payload.get("context", {})

    if kind != "dataset":
        return None

    if any(phrase in normalized for phrase in ("how many patients", "how many rows", "total rows", "number of rows", "total number of rows", "dataset contains", "dataset size")):
        rows = context.get("rows")
        if isinstance(rows, int):
            return f"Your dataset contains {rows} rows."

    if any(phrase in normalized for phrase in ("how many columns", "number of columns", "total columns")):
        columns = context.get("columns", [])
        if columns:
            return f"Your dataset has {len(columns)} columns."

    if any(phrase in normalized for phrase in ("which columns", "what columns", "column names", "features in this dataset")):
        columns = context.get("columns", [])
        if columns:
            return "The columns in your dataset are " + ", ".join(columns) + "."

    if any(phrase in normalized for phrase in ("how many diabetic", "how many are diabetic", "positive rate", "diabetes rate")):
        positive_rate = context.get("positive_rate_percent")
        rows = context.get("rows")
        if isinstance(positive_rate, int) and isinstance(rows, int):
            approx_positive = round(rows * positive_rate / 100)
            return (
                f"In your dataset, about {positive_rate}% of rows are diabetic, "
                f"which is roughly {approx_positive} out of {rows} rows."
            )

    return None


def build_dataset_fact_answer(question: str) -> str | None:
    normalized = normalize_question(question)
    df = get_dataset_frame()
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

    if feature_name:
        feature_answer = build_feature_stats_answer(feature_name, question)
        if feature_answer:
            return feature_answer

    if any(phrase in normalized for phrase in missing_phrases):
        if feature_name:
            return build_feature_stats_answer(feature_name, question)
        return f"In your dataset, there are {missing_total} missing values in total."

    if any(phrase in normalized for phrase in duplicate_phrases):
        return f"In your dataset, there are {duplicate_rows} duplicate rows."

    if any(phrase in normalized for phrase in summary_phrases):
        return (
            f"Your dataset has {rows} rows and {len(columns)} columns. "
            f"There are {positive_count} diabetic rows and {negative_count} non-diabetic rows. "
            f"It has {missing_total} missing values and {duplicate_rows} duplicate rows."
        )

    if any(phrase in normalized for phrase in factor_phrases) and assistant.bundle is not None:
        importance = assistant.bundle.global_importance.sort_values(ascending=False)
        top_items = importance.head(3)
        total = float(importance.sum()) or 1.0
        parts = [f"{name} ({int(round((value / total) * 100))}%)" for name, value in top_items.items()]
        return "In your dataset, the strongest overall factors are " + ", ".join(parts) + "."

    if any(phrase in normalized for phrase in non_diabetic_phrases):
        return (
            f"In your dataset, {negative_count} out of {rows} patients are non-diabetic, "
            f"which is about {negative_rate}%."
        )

    if any(phrase in normalized for phrase in diabetic_phrases):
        return (
            f"In your dataset, {positive_count} out of {rows} patients are diabetic, "
            f"which is about {positive_rate}%."
        )

    if any(phrase in normalized for phrase in column_count_phrases):
        return f"Your dataset has {len(columns)} columns."

    if any(phrase in normalized for phrase in column_name_phrases):
        return "The columns in your dataset are " + ", ".join(columns) + "."

    if any(phrase in normalized for phrase in row_phrases):
        return f"Your dataset contains {rows} rows."

    return None


def build_structured_lines(context: dict) -> list[str]:
    feature_details = context.get("feature_details", [])
    if not feature_details:
        return []

    lines = []
    main = feature_details[0]
    lines.append(
        f"In your dataset, the main factor here is {main['name']}. It contributes about {main['percent']}%, "
        f"{main['direction']}, and its value is {main['value']}, which is {main['status']} compared with {main['range_text']}."
    )
    for detail in feature_details[1:3]:
        lines.append(
            f"{detail['name']} also matters in this case. It contributes about {detail['percent']}%, "
            f"{detail['direction']}, and its value is {detail['value']}, which is {detail['status']} compared with {detail['range_text']}."
        )
    return lines


def build_compare_summary(context: dict) -> str:
    first = context.get("first_scenario", {})
    second = context.get("second_scenario", {})
    changed_feature = context.get("changed_feature", "the feature")
    if not first or not second:
        return ""

    first_label = first.get("predicted_label")
    second_label = second.get("predicted_label")
    first_conf = first.get("confidence_percent")
    second_conf = second.get("confidence_percent")

    if first_label == second_label:
        return (
            f"The predicted label stays {second_label} while the confidence moves "
            f"from {first_conf}% to {second_conf}% after changing {changed_feature}."
        )
    return (
        f"The predicted label changes from {first_label} ({first_conf}% confidence) "
        f"to {second_label} ({second_conf}% confidence) after changing {changed_feature}."
    )


def build_fallback_answer(question: str, response_payload: dict) -> str:
    kind = response_payload.get("kind", "dataset")
    context = response_payload.get("context", {})
    normalized = question.lower()

    if kind == "casual":
        intent = context.get("intent")
        if intent == "greeting":
            return "Hello. I've looked through your dataset, and I can help you explore any patient row or pattern you want."
        if intent == "how_are_you":
            return "I'm doing well and ready to help you explore the dataset you shared."
        if intent == "identity":
            return "I'm your dataset assistant. I can answer questions about your data, explain patient rows, and compare cases for you."
        if intent == "help":
            return "You can ask what is driving diabetes risk in your data, why patient 12 looks a certain way, or compare patient 12 and patient 25."
        if intent == "gratitude":
            return "You're welcome. Ask anything else whenever you're ready."
        if intent == "farewell":
            return "See you soon. Come back anytime if you want to explore the dataset more."
        return "I can answer that too, and I can also help with the diabetes dataset whenever you want."

    if kind == "clarify":
        if context.get("needs_two_patient_indices"):
            return "I can compare two patients from your dataset. Ask with two row references like compare patient 12 and patient 25."
        if context.get("needs_patient_index"):
            return "I can explain any patient from your dataset. Ask with a row reference like patient 12, row 12, or record 12."
        return "Please give me a bit more detail so I can answer clearly."

    if kind == "compare":
        first = context.get("first_patient", {})
        second = context.get("second_patient", {})
        first_top = first.get("top_features", [])
        second_top = second.get("top_features", [])
        if first and second and len(first_top) >= 2 and len(second_top) >= 2:
            return (
                f"In your dataset, patient {first['patient_index']} is predicted as {first['predicted_label']} with about {first['confidence_percent']}% confidence, "
                f"while patient {second['patient_index']} is predicted as {second['predicted_label']} with about {second['confidence_percent']}% confidence. "
                f"For patient {first['patient_index']}, the strongest drivers are {first_top[0]['name']} and {first_top[1]['name']}, "
                f"while patient {second['patient_index']} is more driven by {second_top[0]['name']} and {second_top[1]['name']}."
            )
        return "I can compare those patients once I have enough patient details."

    if kind == "custom_compare":
        first = context.get("first_scenario", {})
        second = context.get("second_scenario", {})
        changed_feature = context.get("changed_feature", "the feature")
        if first and second:
            if first["predicted_label"] == second["predicted_label"]:
                direction = "increases" if second["confidence_percent"] > first["confidence_percent"] else "drops"
                return (
                    f"In your what-if example, changing {changed_feature} from {first['values'][changed_feature]} to {second['values'][changed_feature]} "
                    f"does not change the prediction. It stays {second['predicted_label']}. "
                    f"The confidence {direction} from {first['confidence_percent']}% to {second['confidence_percent']}%."
                )
            return (
                f"In your what-if example, when {changed_feature} changes from {first['values'][changed_feature]} to {second['values'][changed_feature]}, "
                f"the prediction shifts from {first['predicted_label']} ({first['confidence_percent']}% confidence) "
                f"to {second['predicted_label']} ({second['confidence_percent']}% confidence). "
                f"In the second scenario, the strongest driver is {second['top_features'][0]['name']} at about {second['top_features'][0]['percent']}%."
            )
        return "I can compare those two scenarios once I have enough values."

    if kind == "custom_patient":
        feature_details = context.get("feature_details", [])
        if feature_details:
            main = feature_details[0]
            secondary = feature_details[1:3]
            if "main factor" in normalized or "most important factor" in normalized or "which factor mattered most" in normalized or "top factor" in normalized:
                return (
                    f"For the values you gave me, the main factor is {main['name']}. It contributes about {main['percent']}% and {main['direction']}. "
                    f"Its value is {main['value']}, which is {main['status']} compared with {main['range_text']}."
                )
        mentioned_features = context.get("mentioned_features", [])
        top_features = context.get("top_features", [])
        if "most" in normalized and top_features:
            return (
                f"For the example you gave me, the main driver is {top_features[0]['name']}. "
                f"It contributes about {top_features[0]['percent']}% of the current signal."
            )
        if mentioned_features and top_features:
            feature_name = mentioned_features[0]
            match = next((item for item in top_features if item["name"] == feature_name), None)
            if match:
                rank = top_features.index(match) + 1
                importance_phrase = "a major role" if rank <= 2 else "some role"
                return (
                    f"In the example you gave me, {feature_name} does play {importance_phrase}. "
                    f"It contributes about {match['percent']}% of the current signal and ranks #{rank} among the strongest drivers."
                )

        actionable = context.get("actionable_features", [])
        if any(term in normalized for term in ("reduce", "lower", "improve", "prevent", "control", "manage", "better", "decrease")) and len(actionable) >= 2:
            return (
                f"For the example you gave me, the best areas to focus on are {actionable[0]['name']} and {actionable[1]['name']}. "
                f"They contribute about {actionable[0]['percent']}% and {actionable[1]['percent']}% of the current signal."
            )

        if any(term in normalized for term in ("why", "reason", "because", "explain")) and len(top_features) >= 2:
            lines = build_structured_lines(context)
            if lines:
                return " ".join(lines[:2])

        if len(top_features) >= 3:
            return (
                f"From the values you gave me, this case is predicted as {context['predicted_label']} with about {context['confidence_percent']}% confidence. "
                f"The strongest drivers are {top_features[0]['name']} at {top_features[0]['percent']}%, "
                f"{top_features[1]['name']} at {top_features[1]['percent']}%, and "
                f"{top_features[2]['name']} at {top_features[2]['percent']}%."
            )
        return "I can analyze that patient example once I have enough values."

    if kind == "patient":
        if context.get("valid") is False:
            patient_index = context.get("patient_index", "?")
            return f"I could not find patient {patient_index}. Please use a row number that exists in the dataset."

        feature_details = context.get("feature_details", [])
        if feature_details:
            main = feature_details[0]
            secondary = feature_details[1:3]
            if "simplify" in normalized:
                return (
                    f"The biggest reason is {main['name']}. It contributes about {main['percent']}% and {main['direction']}. "
                    f"Its value is {main['value']}, which is {main['status']} compared with {main['range_text']}."
                )
            if any(term in normalized for term in ("explain again", "repeat that", "say that again", "rephrase")):
                secondary_text = ""
                if secondary:
                    secondary_text = (
                        f" Other factors also matter, especially {secondary[0]['name']}"
                        + (f" and {secondary[1]['name']}" if len(secondary) > 1 else "")
                        + "."
                    )
                return (
                    f"The main reason is {main['name']}, which contributes about {main['percent']}% and {main['direction']}. "
                    f"Its value is {main['value']}, which is {main['status']} compared with {main['range_text']}."
                    + secondary_text
                )
            if any(term in normalized for term in ("main factor", "most important factor", "which factor mattered most", "top factor")):
                return (
                    f"The main factor is {main['name']}. It contributes about {main['percent']}%, {main['direction']}, and is {main['status']} compared with {main['range_text']}."
                )

        mentioned_features = context.get("mentioned_features", [])
        top_features = context.get("top_features", [])
        if "most" in normalized and top_features:
                return (
                    f"For patient {context['patient_index']} in your dataset, the main driver is {top_features[0]['name']}. "
                    f"It contributes about {top_features[0]['percent']}% of the current signal."
                )
        if mentioned_features and top_features:
            feature_name = mentioned_features[0]
            match = next((item for item in top_features if item["name"] == feature_name), None)
            if match:
                rank = top_features.index(match) + 1
                importance_phrase = "a major role" if rank <= 2 else "some role"
                return (
                    f"For patient {context['patient_index']} in your dataset, {feature_name} does play {importance_phrase}. "
                    f"It contributes about {match['percent']}% of the current signal and ranks #{rank} among the strongest drivers for this row."
                )
            return (
                f"For patient {context['patient_index']}, {feature_name} is not one of the strongest drivers in this row. "
                "Other factors appear to matter more here."
            )

        actionable = context.get("actionable_features", [])
        if any(term in normalized for term in ("why", "reason", "because", "explain")) and len(top_features) >= 2:
            lines = build_structured_lines(context)
            if lines:
                return " ".join(lines[:2])

        if any(term in normalized for term in ("reduce", "lower", "improve", "prevent", "control", "manage", "better", "decrease")) and len(actionable) >= 2:
            return (
                f"For patient {context['patient_index']} in your dataset, the best areas to focus on are {actionable[0]['name']} and {actionable[1]['name']}. "
                f"They contribute about {actionable[0]['percent']}% and {actionable[1]['percent']}% of the current signal. "
                "That means improving the strongest actionable factors is the best way to reduce risk."
            )

        top_features = context.get("top_features", [])
        if len(top_features) >= 3:
            return (
                f"In your dataset, patient {context['patient_index']} is predicted as {context['predicted_label']} with about {context['confidence_percent']}% confidence. "
                f"The strongest drivers are {top_features[0]['name']} at {top_features[0]['percent']}%, "
                f"{top_features[1]['name']} at {top_features[1]['percent']}%, and "
                f"{top_features[2]['name']} at {top_features[2]['percent']}%."
            )
        return "I can explain that patient once I have the row details."

    if kind == "dataset":
        mentioned_features = context.get("mentioned_features", [])
        top_features = context.get("top_features", [])
        if mentioned_features and top_features:
            feature_name = mentioned_features[0]
            match = next((item for item in top_features if item["name"] == feature_name), None)
            if match:
                rank = top_features.index(match) + 1
                importance_phrase = "a major role" if rank <= 2 else "a noticeable role"
                return (
                    f"In your dataset overall, {feature_name} does play {importance_phrase}. "
                    f"It contributes about {match['percent']}% of the overall signal and ranks #{rank} among the strongest factors."
                )
            return f"In your dataset overall, {feature_name} is not one of the strongest drivers. Other factors appear to matter more."

        actionable = context.get("actionable_features", [])
        if any(term in normalized for term in ("reduce", "lower", "improve", "prevent", "control", "manage", "better", "decrease")) and len(actionable) >= 2:
            return (
                f"In your dataset overall, the best areas to improve are {actionable[0]['name']} and {actionable[1]['name']}. "
                f"They contribute about {actionable[0]['percent']}% and {actionable[1]['percent']}% of the overall signal. "
                "That means working on the strongest actionable factors is the clearest way to reduce risk."
            )

        top_features = context.get("top_features", [])
        if len(top_features) >= 3:
            return (
                f"In the dataset you shared, about {context.get('positive_rate_percent', 0)}% of rows are diabetic. "
                f"The strongest overall signals are {top_features[0]['name']} at {top_features[0]['percent']}%, "
                f"{top_features[1]['name']} at {top_features[1]['percent']}%, and "
                f"{top_features[2]['name']} at {top_features[2]['percent']}%."
            )
        return response_payload.get("answer") or "I can help with the dataset if you ask a question."

    return response_payload.get("answer") or "I can help with the dataset if you ask a question."


def build_grounded_prompt(question: str, response_payload: dict) -> str:
    kind = response_payload.get("kind", "dataset")
    context = response_payload.get("context", {})
    context_json = json.dumps(context, indent=2)
    feature_details = context.get("feature_details", [])
    structured_lines = build_structured_lines(context)

    if kind == "casual":
        intent = response_payload.get("context", {}).get("intent", "casual")
        return (
            "You are a warm, natural assistant speaking directly to a user who shared their diabetes dataset with you.\n"
            "The user is making casual conversation or asking something off-topic.\n"
            "Reply naturally, briefly, and warmly.\n"
            "If they are greeting you, greet them back.\n"
            "If they ask for help, explain what the assistant can do.\n"
            "If they ask something off-topic, answer lightly and then gently remind them you can help with their dataset too.\n"
            "Do not mention glucose, BMI, or dataset details unless the user asks about the dataset.\n"
            "Do not sound robotic or scripted.\n\n"
            f"User message: {question}\n"
            f"Conversation intent: {intent}\n"
        )

    if kind == "clarify":
        return (
            "You are a warm assistant helping a user explore the dataset they shared with you.\n"
            "The user needs to clarify a patient reference or comparison request.\n"
            "Ask for the missing row number or row numbers clearly and briefly.\n"
            "Do not add unrelated dataset analysis.\n\n"
            f"User message: {question}\n"
            f"Grounded context:\n{context_json}\n"
        )

    if kind == "dataset":
        return (
            "You are a friendly explainable AI assistant speaking directly to a user who shared their diabetes dataset with you.\n"
            "The user is asking about the dataset overall, not about a specific patient.\n"
            "Use the grounded context below as the source of truth.\n"
            "Answer in a dataset-wide way.\n"
            "Do not mention any patient, row, or individual case unless the user explicitly asked for one.\n"
            "Use phrasing like 'in your dataset' or 'across your data'.\n"
            "Start with the main factor, then mention 1 or 2 secondary factors.\n"
            "Clearly state whether each factor tends to increase or decrease risk.\n"
            "When normal ranges are available, compare them briefly in simple language.\n"
            "Do not invent extra thresholds or cutoffs. Only use the normal ranges or dataset summary values already present in the grounded context.\n"
            "Do not use filler, setup phrases, or internal analysis language.\n"
            "Keep the explanation within 4 to 5 lines.\n\n"
            f"User question: {question}\n"
            f"Confidence: {response_payload.get('confidence', 0)}%\n"
            f"Helpful structured summary:\n{chr(10).join(structured_lines) if structured_lines else 'No structured summary available.'}\n"
            f"Grounded context:\n{context_json}\n"
        )

    if kind == "compare":
        return (
            "You are a friendly assistant answering directly about the user's dataset.\n"
            "The user wants a comparison between two patients.\n"
            "Use the grounded comparison context below as the source of truth.\n"
            "Talk directly to the user using phrasing like 'in your dataset' or 'for these two patients'.\n"
            "Start with the answer itself, not with filler.\n"
            "Explain similarities and differences naturally.\n"
            "Mention the most important drivers, predicted labels, confidence, and any shared patterns when useful.\n"
            "Say clearly which factor is the biggest driver for each patient and whether it raises or lowers risk.\n"
            "Keep the wording simple and human.\n"
            "Do not mention model internals or tooling.\n\n"
            f"User question: {question}\n"
            f"Grounded context:\n{context_json}\n"
        )

    if kind == "custom_compare":
        return (
            "You are a friendly assistant answering directly about the user's dataset.\n"
            "The user is asking a what-if or sensitivity comparison based on synthetic patient values.\n"
            "Use the grounded context below as the source of truth.\n"
            "Talk to the user directly as if they gave you these values to test.\n"
            "Start with a direct answer in the first sentence.\n"
            "Explain how the prediction changes between the two scenarios.\n"
            "Point out what changed, what stayed constant, and which feature seems to matter most.\n"
            "If the prediction does not change, say that plainly in the first sentence.\n"
            "Always mention the predicted label, not just the confidence.\n"
            "Do not use filler or analysis about your own reasoning process.\n"
            "Do not say things like 'I wouldn't say', 'however', 'let's compare', or similar meta commentary.\n"
            "Keep it simple, natural, and conversational.\n\n"
            f"User question: {question}\n"
            f"Helpful comparison summary:\n{build_compare_summary(context)}\n"
            f"Grounded context:\n{context_json}\n"
        )

    return (
        "You are a friendly explainable AI assistant speaking directly to a user who shared their diabetes dataset with you.\n"
        "Your job is to answer naturally, as if you personally reviewed their dataset and are now explaining it back to them.\n"
        "Use the grounded context below as the source of truth.\n"
        "Do not invent facts beyond it.\n"
        "Do not sound repetitive or template-like.\n"
        "Vary your phrasing from answer to answer.\n"
        "Keep the language simple, warm, and non-technical.\n"
        "Address the user directly.\n"
        "Prefer wording like 'in your dataset', 'for this patient in your data', or 'from the values you gave me'.\n"
        "Start with the answer itself instead of setup phrases.\n"
        "Explain the prediction in simple, non-technical language.\n"
        "Start with the main factor, then briefly mention 1 to 2 secondary contributing factors.\n"
        "Clearly state whether each factor increases or decreases diabetes risk.\n"
        "When normal ranges are available, compare important values to those ranges and say if they are high, low, or normal.\n"
        "Do not invent extra thresholds or cutoffs unless they are explicitly present in the grounded context.\n"
        "Avoid vague or generic explanations.\n"
        "Never mention SHAP, LIME, feature importance, coefficients, internals, or tooling.\n"
        "If the question is about a patient, answer specifically about that patient.\n"
        "If the question is broad, summarize the dataset patterns in a helpful way.\n"
        "If the question is complex, answer the parts you can from the grounded context and say what the data suggests.\n"
        "If the question asks for advice, keep it informational rather than medical.\n"
        "If the answer is uncertain, say what you do know clearly.\n"
        "Do not mention the prompt, your reasoning process, or internal analysis.\n"
        "Do not use meta phrases like 'I see', 'let's take a look', 'I wouldn't say', or 'however' unless truly necessary.\n"
        "Do not use headings or bullet points unless the user asks for them.\n"
        "Keep the explanation within 4 to 5 lines.\n"
        "Use the percentages naturally when they help.\n\n"
        f"User question: {question}\n"
        f"Confidence: {response_payload.get('confidence', 0)}%\n"
        f"Helpful structured summary:\n{chr(10).join(structured_lines) if structured_lines else 'No structured summary available.'}\n"
        f"Top feature details:\n{json.dumps(feature_details[:3], indent=2)}\n"
        f"Grounded context:\n{context_json}\n"
    )


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/upload-dataset")
def upload_dataset():
    uploaded_file = request.files.get("file")
    if uploaded_file is None or not uploaded_file.filename:
        return jsonify({"error": "Please upload a CSV file."}), 400

    filename = uploaded_file.filename.lower()
    if not filename.endswith(".csv"):
        return jsonify({"error": "Only CSV files are supported for dataset upload."}), 400

    try:
        file_bytes = uploaded_file.read()
        raw_df = pd.read_csv(BytesIO(file_bytes))
        missing_before_fill = int(raw_df.isna().sum().sum())
        upload_summary = assistant.load_uploaded_dataset(raw_df)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Failed to process uploaded dataset: {exc}"}), 500

    global_context = assistant._global_context() if assistant.bundle is not None else {}

    return jsonify(
        {
            "message": "Dataset uploaded successfully.",
            "rows": upload_summary["rows"],
            "column_count": upload_summary["column_count"],
            "columns": upload_summary["columns"],
            "preview": upload_summary["preview"],
            "missing_values_before_fill": missing_before_fill,
            "missing_values_after_fill": upload_summary["missing_values_after_fill"],
            "top_features": global_context.get("top_features", []),
            "actionable_features": global_context.get("actionable_features", []),
            "positive_rate_percent": global_context.get("positive_rate_percent"),
            "target_column": upload_summary.get("target_column"),
            "target_labels": upload_summary.get("target_labels", []),
            "dataset_mode": upload_summary.get("dataset_mode", "generic"),
            "task_type": upload_summary.get("task_type", "classification"),
            "data_types": upload_summary.get("data_types", {}),
            "numeric_columns": upload_summary.get("numeric_columns", []),
            "categorical_columns": upload_summary.get("categorical_columns", []),
            "missing_by_column": upload_summary.get("missing_by_column", {}),
            "describe_numeric": upload_summary.get("describe_numeric", {}),
            "suggested_questions": upload_summary.get("suggested_questions", []),
            "ai_summary": upload_summary.get("ai_summary", ""),
            "key_insights": upload_summary.get("key_insights", []),
            "trend_chart": upload_summary.get("trend_chart", {"labels": [], "values": []}),
            "category_chart": upload_summary.get("category_chart", {"labels": [], "values": []}),
            "distribution_chart": upload_summary.get("distribution_chart", {"labels": [], "values": []}),
            "column_intelligence": upload_summary.get("column_intelligence", []),
            "data_health": upload_summary.get("data_health", []),
            "highlights": upload_summary.get("highlights", []),
            "suggested_analysis": upload_summary.get("suggested_analysis", []),
        }
    )


@app.post("/ask")
def ask():
    payload = request.get_json(silent=True) or {}
    question = str(payload.get("question", "")).strip()
    history = payload.get("history") or []

    if not question:
        return jsonify(
            {
                "answer": "Please ask a question about your dataset so I can help.",
                "confidence": 0,
            }
        ), 400

    response_payload, final_answer, llm_used, llm_error = route_answer(
        assistant,
        llm,
        question,
        history,
    )

    return jsonify(
        {
            "answer": final_answer,
            "confidence": response_payload.get("confidence", 0),
            "mode": response_payload.get("mode", "model"),
            "kind": response_payload.get("kind", "dataset"),
            "llm_used": llm_used,
            "llm_enabled": llm.enabled,
            "llm_error": llm_error,
            "model_name": os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
            "llm_provider": "ollama",
        }
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=True)
