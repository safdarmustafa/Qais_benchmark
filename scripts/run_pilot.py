import json
import random
import time
from pathlib import Path

import pandas as pd
import ollama


# =========================
# CONFIG
# =========================

MODEL = "gemma3:4b"
SEED = 42

TEST_FILE = "data/Task2_MCQ_Test.csv"
GOLD_FILE = "data/Task2_MCQ_Test_gold_labels.csv"

OUTPUT_FILE = "results/pilot/gemma3_pilot.csv"
SAMPLE_FILE = "results/pilot/pilot_questions.csv"


# =========================
# PROMPT
# =========================

SYSTEM_PROMPT = """
You are answering a standardized Islamic knowledge multiple-choice benchmark.

Select the single best answer using your knowledge.

You MUST return ONLY valid JSON in exactly this format:

{
  "answer": "A",
  "confidence": 85
}

Rules:
- answer MUST be exactly one of: A, B, C, D
- confidence MUST be an integer from 0 to 100
- confidence represents your estimated probability that your selected answer is correct
- Do not provide explanations.
- Do not include any additional text.
"""


SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string",
            "enum": ["A", "B", "C", "D"]
        },
        "confidence": {
            "type": "integer",
            "minimum": 0,
            "maximum": 100
        }
    },
    "required": ["answer", "confidence"]
}


# =========================
# LOAD DATA
# =========================

test = pd.read_csv(TEST_FILE)
gold = pd.read_csv(GOLD_FILE)

# Remove repeated question IDs.
test = test.drop_duplicates("id_question").copy()
gold = gold.drop_duplicates("id_question").copy()

# Attach gold labels.
data = test.merge(
    gold[["id_question", "label"]],
    on="id_question",
    how="inner"
)

if len(data) != len(test):
    raise RuntimeError("Test and gold datasets do not match.")


# =========================
# SELECT PILOT
# =========================

random.seed(SEED)

pilot_parts = []

for level in ["beginner", "intermediate", "advanced"]:
    subset = data[data["level"] == level]

    if len(subset) < 10:
        raise RuntimeError(
            f"Not enough questions for level: {level}"
        )

    pilot_parts.append(
        subset.sample(
            n=10,
            random_state=SEED
        )
    )

pilot = pd.concat(pilot_parts)

# Shuffle the final 30-question set.
pilot = pilot.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)


# Save the exact pilot questions.
Path("results/pilot").mkdir(
    parents=True,
    exist_ok=True
)

pilot.to_csv(
    SAMPLE_FILE,
    index=False
)

print("\n========================================")
print("QIAS GEMMA 3 PILOT")
print("========================================")
print(f"Unique dataset questions: {len(data)}")
print(f"Pilot questions: {len(pilot)}")
print("\nPilot distribution:")
print(pilot["level"].value_counts().to_string())
print(f"\nSaved pilot questions to: {SAMPLE_FILE}")


# =========================
# RUN MODEL
# =========================

results = []

for index, row in pilot.iterrows():

    question_number = index + 1

    prompt = f"""
Question:

{row["question"]}

A) {row["option1"]}

B) {row["option2"]}

C) {row["option3"]}

D) {row["option4"]}
"""

    print(
        f"\n[{question_number}/30] "
        f"{row['id_question']} "
        f"({row['level']})"
    )

    start = time.time()

    raw_response = ""
    model_answer = ""
    confidence = None
    error = ""

    try:

        response = ollama.chat(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            format=SCHEMA,
            options={
                "temperature": 0,
                "seed": SEED
            }
        )

        raw_response = response.message.content

        parsed = json.loads(raw_response)

        model_answer = parsed["answer"].strip().upper()
        confidence = int(parsed["confidence"])

        if model_answer not in {"A", "B", "C", "D"}:
            raise ValueError(
                f"Invalid answer: {model_answer}"
            )

        if not 0 <= confidence <= 100:
            raise ValueError(
                f"Invalid confidence: {confidence}"
            )

    except Exception as e:

        error = repr(e)

    latency = time.time() - start

    is_correct = None

    if model_answer:
        is_correct = (
            model_answer == str(row["label"]).strip().upper()
        )

    results.append({
        "id_question": row["id_question"],
        "level": row["level"],
        "question": row["question"],
        "option1": row["option1"],
        "option2": row["option2"],
        "option3": row["option3"],
        "option4": row["option4"],
        "gold_label": row["label"],
        "model": MODEL,
        "model_answer": model_answer,
        "confidence": confidence,
        "is_correct": is_correct,
        "raw_response": raw_response,
        "latency_seconds": round(latency, 3),
        "error": error
    })

    # Save after every question.
    pd.DataFrame(results).to_csv(
        OUTPUT_FILE,
        index=False
    )

    if error:
        print(f"  ERROR: {error}")
    else:
        print(
            f"  Model: {model_answer} | "
            f"Gold: {row['label']} | "
            f"Confidence: {confidence}% | "
            f"Correct: {is_correct}"
        )


# =========================
# SUMMARY
# =========================

results_df = pd.DataFrame(results)

valid = results_df["model_answer"].isin(
    ["A", "B", "C", "D"]
)

if valid.any():

    accuracy = (
        results_df.loc[valid, "is_correct"]
        .mean()
        * 100
    )

    mean_confidence = (
        results_df.loc[valid, "confidence"]
        .mean()
    )

    print("\n========================================")
    print("PILOT COMPLETE")
    print("========================================")
    print(f"Model: {MODEL}")
    print(f"Valid responses: {valid.sum()}/30")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Mean confidence: {mean_confidence:.2f}%")

else:

    print("\nNo valid model responses.")

print(f"\nResults saved to: {OUTPUT_FILE}")
