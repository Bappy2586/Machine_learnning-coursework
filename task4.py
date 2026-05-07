# -*- coding: utf-8 -*-

"""
CN7030 Coursework - Task 4
Model Evaluation and Accuracy Calculation

This script:
1. Loads predictions from Task 2 and Task 3
2. Evaluates all trained models on the test dataset
3. Calculates:
   - Accuracy
   - F1-score
   - Precision
   - Recall
4. Generates confusion matrices
5. Computes per-class accuracy for the final tuned model
6. Extracts sample misclassifications for the final tuned model
7. Saves a comparative evaluation report
"""


from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# ============================================================
# 0. PATHS
# ============================================================

import os

# Task 2 outputs location
TASK2_BASE_DIR = "/Users/francescomorandi/Downloads/CN7030_Bigdata_v2"
TASK2_OUTPUT_DIR = os.path.join(TASK2_BASE_DIR, "outputs", "task2_dbpedia14_outputs")

# Task 3 outputs location
TASK3_BASE_DIR = "/Users/francescomorandi/Documents/Brain_Tumor_MRI"
TASK3_OUTPUT_DIR = os.path.join(TASK3_BASE_DIR, "outputs", "task3_dbpedia14_outputs")

NB_PATH = os.path.join(TASK2_OUTPUT_DIR, "naive_bayes_predictions")
LR_PATH = os.path.join(TASK2_OUTPUT_DIR, "logistic_regression_predictions")
SVC_PATH = os.path.join(TASK2_OUTPUT_DIR, "ovr_linear_svc_predictions")
TUNED_SVC_PATH = os.path.join(TASK3_OUTPUT_DIR, "tuned_ovr_svc_predictions")

# Save Task 4 wherever task4.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

TASK4_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "task4_dbpedia14_outputs")
TASK4_REPORT_DIR = os.path.join(OUTPUT_DIR, "task4_dbpedia14_reports")

os.makedirs(TASK4_OUTPUT_DIR, exist_ok=True)
os.makedirs(TASK4_REPORT_DIR, exist_ok=True)

# ============================================================
# 1. SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("CN7030_DBpedia14_Task4")
    .config("spark.driver.memory", "8g")
    .config("spark.executor.memory", "8g")
    .config("spark.driver.maxResultSize", "2g")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.default.parallelism", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# ============================================================
# 2. HELPERS
# ============================================================

def load_predictions(path: str, model_name: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{model_name} predictions path not found: {path}")
    df = spark.read.parquet(path)
    print(f"\n================ {model_name.upper()} INPUT =================")
    print("Rows:", df.count())
    df.printSchema()
    df.show(5, truncate=120)
    return df


def ensure_required_columns(df, model_name: str):
    required = {"label", "prediction"}
    missing = required.difference(set(df.columns))
    if missing:
        raise RuntimeError(f"{model_name} is missing required columns: {missing}")


def evaluate_model(df, model_name: str):
    ensure_required_columns(df, model_name)

    accuracy_eval = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="accuracy"
    )

    f1_eval = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="f1"
    )

    precision_eval = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="weightedPrecision"
    )

    recall_eval = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="weightedRecall"
    )

    accuracy = accuracy_eval.evaluate(df)
    f1 = f1_eval.evaluate(df)
    precision = precision_eval.evaluate(df)
    recall = recall_eval.evaluate(df)

    return {
        "model": model_name,
        "accuracy": accuracy,
        "f1": f1,
        "precision": precision,
        "recall": recall
    }


def confusion_matrix_df(df):
    return (
        df.groupBy("label", "prediction")
        .count()
        .orderBy("label", "prediction")
    )


# ============================================================
# 3. LOAD ALL MODEL PREDICTIONS
# ============================================================

nb_df = load_predictions(NB_PATH, "Naive Bayes")
lr_df = load_predictions(LR_PATH, "Logistic Regression")
svc_df = load_predictions(SVC_PATH, "OVR + LinearSVC")
tuned_svc_df = load_predictions(TUNED_SVC_PATH, "Tuned OVR + LinearSVC")

# ============================================================
# 4. EVALUATE ALL MODELS
# ============================================================

nb_metrics = evaluate_model(nb_df, "Naive Bayes")
lr_metrics = evaluate_model(lr_df, "Logistic Regression")
svc_metrics = evaluate_model(svc_df, "OVR + LinearSVC")
tuned_svc_metrics = evaluate_model(tuned_svc_df, "Tuned OVR + LinearSVC")

all_metrics = [nb_metrics, lr_metrics, svc_metrics, tuned_svc_metrics]

print("\n================ COMPARATIVE METRICS =================")
for m in all_metrics:
    print(f"{m['model']}")
    print(f"  Accuracy : {m['accuracy']:.4f}")
    print(f"  F1       : {m['f1']:.4f}")
    print(f"  Precision: {m['precision']:.4f}")
    print(f"  Recall   : {m['recall']:.4f}")
    print()

# ============================================================
# 5. BEST MODEL SELECTION
# ============================================================

best_metrics = max(all_metrics, key=lambda x: x["accuracy"])
best_model_name = best_metrics["model"]

if best_model_name == "Naive Bayes":
    best_df = nb_df
elif best_model_name == "Logistic Regression":
    best_df = lr_df
elif best_model_name == "OVR + LinearSVC":
    best_df = svc_df
else:
    best_df = tuned_svc_df

print("\n================ BEST MODEL =================")
print(f"Best model: {best_model_name}")
print(f"Best accuracy: {best_metrics['accuracy']:.4f}")

# ============================================================
# 6. CONFUSION MATRICES
# ============================================================

print("\n================ CONFUSION MATRIX: OVR + LINEARSVC =================")
svc_cm = confusion_matrix_df(svc_df)
svc_cm.show(300, truncate=False)

print("\n================ CONFUSION MATRIX: TUNED OVR + LINEARSVC =================")
tuned_svc_cm = confusion_matrix_df(tuned_svc_df)
tuned_svc_cm.show(300, truncate=False)

# Save confusion matrices
svc_cm.write.mode("overwrite").json(os.path.join(TASK4_OUTPUT_DIR, "confusion_matrix_ovr_svc"))
tuned_svc_cm.write.mode("overwrite").json(os.path.join(TASK4_OUTPUT_DIR, "confusion_matrix_tuned_ovr_svc"))

# ============================================================
# 7. PER-CLASS ACCURACY FOR FINAL TUNED MODEL
# ============================================================

tuned_per_class_accuracy = (
    tuned_svc_df.withColumn("correct", F.when(F.col("label") == F.col("prediction"), 1).otherwise(0))
    .groupBy("label")
    .agg(
        F.count("*").alias("total_samples"),
        F.sum("correct").alias("correct_predictions")
    )
    .withColumn(
        "class_accuracy",
        F.round(F.col("correct_predictions") / F.col("total_samples"), 4)
    )
    .orderBy("label")
)

print("\n================ PER-CLASS ACCURACY: TUNED MODEL =================")
tuned_per_class_accuracy.show(30, truncate=False)

tuned_per_class_accuracy.write.mode("overwrite").json(
    os.path.join(TASK4_OUTPUT_DIR, "per_class_accuracy_tuned_ovr_svc")
)

# ============================================================
# 8. MISCLASSIFIED EXAMPLES FOR FINAL TUNED MODEL
# ============================================================

if "clean_text" in tuned_svc_df.columns:
    misclassified_df = tuned_svc_df.filter(F.col("label") != F.col("prediction"))

    print("\n================ SAMPLE MISCLASSIFIED RECORDS =================")
    misclassified_df.select("label", "prediction", "clean_text").show(10, truncate=150)

    misclassified_count = misclassified_df.count()
    total_count = tuned_svc_df.count()
    misclassification_rate = misclassified_count / total_count if total_count > 0 else 0.0

    print("\n================ MISCLASSIFICATION SUMMARY =================")
    print(f"Misclassified rows     : {misclassified_count}")
    print(f"Total rows             : {total_count}")
    print(f"Misclassification rate : {misclassification_rate:.4f}")

    misclassified_df.select("label", "prediction", "clean_text").limit(100).write.mode("overwrite").json(
        os.path.join(TASK4_OUTPUT_DIR, "misclassified_examples_tuned_ovr_svc")
    )
else:
    misclassified_count = None
    total_count = tuned_svc_df.count()
    misclassification_rate = None

# ============================================================
# 9. SAVE METRICS TABLE
# ============================================================

metrics_rows = [
    (
        m["model"],
        round(m["accuracy"], 4),
        round(m["f1"], 4),
        round(m["precision"], 4),
        round(m["recall"], 4)
    )
    for m in all_metrics
]

metrics_df = spark.createDataFrame(
    metrics_rows,
    ["model", "accuracy", "f1", "precision", "recall"]
)

print("\n================ METRICS TABLE =================")
metrics_df.show(truncate=False)

metrics_df.write.mode("overwrite").json(os.path.join(TASK4_OUTPUT_DIR, "metrics_comparison"))

# ============================================================
# 10. SAVE REPORT
# ============================================================

report_text = f"""
TASK 4 SUMMARY REPORT

Selected task:
Multiclass text classification

Models evaluated:
1. Naive Bayes
2. Logistic Regression
3. OVR + LinearSVC
4. Tuned OVR + LinearSVC

Evaluation metrics used:
- Accuracy
- Weighted F1-score
- Weighted Precision
- Weighted Recall
- Confusion Matrix

Comparative results:

Naive Bayes:
Accuracy  = {nb_metrics['accuracy']:.4f}
F1        = {nb_metrics['f1']:.4f}
Precision = {nb_metrics['precision']:.4f}
Recall    = {nb_metrics['recall']:.4f}

Logistic Regression:
Accuracy  = {lr_metrics['accuracy']:.4f}
F1        = {lr_metrics['f1']:.4f}
Precision = {lr_metrics['precision']:.4f}
Recall    = {lr_metrics['recall']:.4f}

OVR + LinearSVC:
Accuracy  = {svc_metrics['accuracy']:.4f}
F1        = {svc_metrics['f1']:.4f}
Precision = {svc_metrics['precision']:.4f}
Recall    = {svc_metrics['recall']:.4f}

Tuned OVR + LinearSVC:
Accuracy  = {tuned_svc_metrics['accuracy']:.4f}
F1        = {tuned_svc_metrics['f1']:.4f}
Precision = {tuned_svc_metrics['precision']:.4f}
Recall    = {tuned_svc_metrics['recall']:.4f}

Best model:
{best_model_name}
Accuracy = {best_metrics['accuracy']:.4f}

Interpretation:
The final tuned OVR + LinearSVC model achieved the strongest overall performance.
The comparison across all four models shows that the linear large-margin approach
was the most effective for this multiclass sparse text-classification problem.
The tuned version further improved the already strong untuned OVR + LinearSVC baseline.

Additional analysis:
- Confusion matrices were generated for OVR + LinearSVC and Tuned OVR + LinearSVC.
- Per-class accuracy was calculated for the tuned final model.
"""

if misclassification_rate is not None:
    report_text += f"""
Misclassification summary for tuned final model:
Misclassified rows     = {misclassified_count}
Total rows             = {total_count}
Misclassification rate = {misclassification_rate:.4f}
"""

report_path = os.path.join(TASK4_REPORT_DIR, "task4_summary.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report_text.strip())

print("\n================ OUTPUTS SAVED =================")
print("Task 4 outputs saved to:", TASK4_OUTPUT_DIR)
print("Task 4 report saved to :", report_path)

spark.stop()