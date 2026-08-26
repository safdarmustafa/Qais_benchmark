import pandas as pd

TEST_FILE = "data/Task2_MCQ_Test.csv"
GOLD_FILE = "data/Task2_MCQ_Test_gold_labels.csv"

test = pd.read_csv(TEST_FILE)
gold = pd.read_csv(GOLD_FILE)

# Remove exact duplicate question IDs for evaluation.
test_unique = test.drop_duplicates("id_question").copy()
gold_unique = gold.drop_duplicates("id_question").copy()

print("\n========== QIAS DATASET VALIDATION ==========\n")

print(f"Raw test rows: {len(test)}")
print(f"Raw gold rows: {len(gold)}")

print(f"Unique test questions: {len(test_unique)}")
print(f"Unique gold questions: {len(gold_unique)}")

print("\nUnique difficulty distribution:")
print(test_unique["level"].value_counts().to_string())

print("\nGold label distribution:")
print(gold_unique["label"].value_counts().to_string())

# ID consistency
test_ids = set(test_unique["id_question"])
gold_ids = set(gold_unique["id_question"])

print("\nTest IDs missing from gold:", len(test_ids - gold_ids))
print("Gold IDs missing from test:", len(gold_ids - test_ids))

# Check conflicting duplicates
test_conflicts = (
    test.groupby("id_question")["question"]
    .nunique()
)
test_conflicts = test_conflicts[test_conflicts > 1]

gold_conflicts = (
    gold.groupby("id_question")["label"]
    .nunique()
)
gold_conflicts = gold_conflicts[gold_conflicts > 1]

print("\nQuestion-text conflicts:", len(test_conflicts))
print("Gold-label conflicts:", len(gold_conflicts))

# Missing values
print("\nMissing values in unique test data:")
print(test_unique.isnull().sum().to_string())

print("\nMissing values in unique gold data:")
print(gold_unique.isnull().sum().to_string())

# Valid labels
valid_labels = {"A", "B", "C", "D"}
invalid_labels = set(gold_unique["label"].dropna()) - valid_labels

print("\nInvalid gold labels:", invalid_labels)

passed = (
    len(test_unique) == len(gold_unique)
    and test_ids == gold_ids
    and len(test_conflicts) == 0
    and len(gold_conflicts) == 0
    and not invalid_labels
)

print("\n==============================================")

if passed:
    print("✅ DATASET VALIDATION PASSED")
    print(f"✅ {len(test_unique)} unique questions ready for evaluation.")
else:
    print("❌ DATASET VALIDATION FAILED")

print("==============================================\n")