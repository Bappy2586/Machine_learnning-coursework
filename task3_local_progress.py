# -*- coding: utf-8 -*-

"""
CN7030 Coursework - Task 3
Local version with automatic unzip + manual grid search progress + ETA

Selected model:
OneVsRest + LinearSVC

This script:
1. Extracts Task 1 TF-IDF parquet ZIP automatically
2. Loads Task 1 parquet outputs
3. Builds a manual grid search for OVR + LinearSVC
4. Prints progress and ETA for each parameter combination
5. Retrains the best model on the full training set
6. Evaluates the tuned model
7. Saves predictions + report
8. Creates ZIP files for Task 4
"""

import os
import time
import shutil
import zipfile
from itertools import product
from datetime import datetime, timedelta

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from pyspark.ml import Pipeline
from pyspark.ml.classification import LinearSVC, OneVsRest
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import NGram, CountVectorizer, IDF, VectorAssembler

# ============================================================
# 0. PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# ZIP provided by user
TASK1_ZIP_PATH = "/Users/francescomorandi/Downloads/task1_dbpedia14_tfidf.zip"

# Where the zip will be extracted locally
TASK1_EXTRACT_DIR = os.path.join(OUTPUT_DIR, "task1_dbpedia14_tfidf_extracted")
TASK1_TFIDF_DIR = os.path.join(TASK1_EXTRACT_DIR, "task1_dbpedia14_tfidf")

TRAIN_PATH = os.path.join(TASK1_TFIDF_DIR, "train")
TEST_PATH = os.path.join(TASK1_TFIDF_DIR, "test")

TASK3_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "task3_dbpedia14_outputs")
TASK3_REPORT_DIR = os.path.join(OUTPUT_DIR, "task3_dbpedia14_reports")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TASK1_EXTRACT_DIR, exist_ok=True)
os.makedirs(TASK3_OUTPUT_DIR, exist_ok=True)
os.makedirs(TASK3_REPORT_DIR, exist_ok=True)

# ============================================================
# 1. UNZIP TASK 1 DATA
# ============================================================

if not os.path.exists(TASK1_ZIP_PATH):
    raise FileNotFoundError(f"Task 1 ZIP not found: {TASK1_ZIP_PATH}")

if os.path.exists(TASK1_TFIDF_DIR):
    print("Removing previous extracted Task 1 folder...")
    shutil.rmtree(TASK1_TFIDF_DIR)

print("\n================ EXTRACTING TASK 1 ZIP =================")
print("ZIP path:", TASK1_ZIP_PATH)
print("Extract to:", TASK1_EXTRACT_DIR)

with zipfile.ZipFile(TASK1_ZIP_PATH, "r") as zip_ref:
    zip_ref.extractall(TASK1_EXTRACT_DIR)

if not os.path.exists(TRAIN_PATH):
    raise FileNotFoundError(f"Train parquet path not found after unzip: {TRAIN_PATH}")

if not os.path.exists(TEST_PATH):
    raise FileNotFoundError(f"Test parquet path not found after unzip: {TEST_PATH}")

print("Unzip completed successfully.")
print("Train path:", TRAIN_PATH)
print("Test path :", TEST_PATH)

# ============================================================
# 2. SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("CN7030_DBpedia14_Task3_Local_Progress")
    .config("spark.driver.memory", "12g")
    .config("spark.executor.memory", "12g")
    .config("spark.driver.maxResultSize", "3g")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.default.parallelism", "8")
    .config("spark.python.worker.reuse", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# ============================================================
# 3. LOAD DATA
# ============================================================

train_df = spark.read.parquet(TRAIN_PATH)
test_df = spark.read.parquet(TEST_PATH)

print("\n================ INPUT DATA =================")
print("Train rows:", train_df.count())
print("Test rows :", test_df.count())

print("\n================ LABEL CHECK =================")
train_df.groupBy("label").count().orderBy("label").show(30, truncate=False)
test_df.groupBy("label").count().orderBy("label").show(30, truncate=False)

train_df = train_df.withColumn("label_indexed", F.col("label").cast("double"))
test_df = test_df.withColumn("label_indexed", F.col("label").cast("double"))

train_df = train_df.withColumn("token_count", F.size(F.col("tokens_lemmatized")).cast("double"))
test_df = test_df.withColumn("token_count", F.size(F.col("tokens_lemmatized")).cast("double"))

train_df = train_df.withColumn("review_length_chars", F.length(F.col("clean_text")).cast("double"))
test_df = test_df.withColumn("review_length_chars", F.length(F.col("clean_text")).cast("double"))

train_df = train_df.filter(F.col("label_indexed").isNotNull())
test_df = test_df.filter(F.col("label_indexed").isNotNull())

train_df = train_df.filter(F.col("tfidf_features").isNotNull())
test_df = test_df.filter(F.col("tfidf_features").isNotNull())

train_df = train_df.filter(F.size(F.col("tokens_lemmatized")) > 0)
test_df = test_df.filter(F.size(F.col("tokens_lemmatized")) > 0)

# ============================================================
# 4. STRATIFIED TUNING SAMPLE
# ============================================================

label_values = [row["label_indexed"] for row in train_df.select("label_indexed").distinct().collect()]
fractions = {float(v): 0.05 for v in label_values}

tuning_sample = train_df.sampleBy("label_indexed", fractions=fractions, seed=42)

tuning_input = tuning_sample.select(
    F.col("label_indexed").alias("label"),
    "tokens_lemmatized",
    "token_count",
    "review_length_chars"
)

full_train_input = train_df.select(
    F.col("label_indexed").alias("label"),
    "tokens_lemmatized",
    "token_count",
    "review_length_chars"
)

full_test_input = test_df.select(
    F.col("label_indexed").alias("label"),
    "tokens_lemmatized",
    "token_count",
    "review_length_chars",
    "clean_text"
)

print("\n================ TUNING SAMPLE =================")
print("Tuning sample rows:", tuning_input.count())
print("Full train rows   :", full_train_input.count())
print("Full test rows    :", full_test_input.count())

tune_train, tune_val = tuning_input.randomSplit([0.85, 0.15], seed=42)

print("\n================ INTERNAL SPLIT =================")
print("Tune train rows:", tune_train.count())
print("Tune val rows  :", tune_val.count())

# ============================================================
# 5. EVALUATORS
# ============================================================

evaluator_f1 = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="f1"
)

accuracy_eval = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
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

# ============================================================
# 6. PARAMETER GRID
# ============================================================

uni_vocab_sizes = [50000]
uni_min_dfs = [5.0]

bi_vocab_sizes = [20000, 40000]
bi_min_dfs = [3.0, 5.0]

svc_reg_params = [0.05, 0.1]
svc_max_iters = [60, 80]

param_combinations = list(product(
    uni_vocab_sizes,
    uni_min_dfs,
    bi_vocab_sizes,
    bi_min_dfs,
    svc_reg_params,
    svc_max_iters
))

print("\n================ GRID SEARCH PLAN =================")
print("Total combinations:", len(param_combinations))

# ============================================================
# 7. MANUAL GRID SEARCH WITH ETA
# ============================================================

results = []
best_f1 = -1.0
best_params = None

grid_start_time = time.time()

for idx, (uni_vocab, uni_min_df, bi_vocab, bi_min_df, reg_param, max_iter) in enumerate(param_combinations, start=1):
    combo_start = time.time()

    print("\n--------------------------------------------------")
    print(f"Combination {idx}/{len(param_combinations)}")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(
        f"Params -> uni_vocab={uni_vocab}, uni_minDF={uni_min_df}, "
        f"bi_vocab={bi_vocab}, bi_minDF={bi_min_df}, "
        f"regParam={reg_param}, maxIter={max_iter}"
    )

    pipeline = Pipeline(
        stages=[
            NGram(n=2, inputCol="tokens_lemmatized", outputCol="bigrams"),
            CountVectorizer(
                inputCol="tokens_lemmatized",
                outputCol="uni_tf",
                vocabSize=uni_vocab,
                minDF=uni_min_df
            ),
            IDF(inputCol="uni_tf", outputCol="uni_tfidf"),
            CountVectorizer(
                inputCol="bigrams",
                outputCol="bi_tf",
                vocabSize=bi_vocab,
                minDF=bi_min_df
            ),
            IDF(inputCol="bi_tf", outputCol="bi_tfidf"),
            VectorAssembler(
                inputCols=["uni_tfidf", "bi_tfidf", "token_count", "review_length_chars"],
                outputCol="features"
            ),
            OneVsRest(
                labelCol="label",
                featuresCol="features",
                classifier=LinearSVC(
                    labelCol="label",
                    featuresCol="features",
                    regParam=reg_param,
                    maxIter=max_iter
                )
            )
        ]
    )

    model = pipeline.fit(tune_train)
    val_predictions = model.transform(tune_val)

    current_f1 = evaluator_f1.evaluate(val_predictions)
    current_acc = accuracy_eval.evaluate(val_predictions)

    combo_elapsed = time.time() - combo_start
    elapsed_total = time.time() - grid_start_time
    avg_per_combo = elapsed_total / idx
    remaining_combos = len(param_combinations) - idx
    eta_seconds = avg_per_combo * remaining_combos
    eta_finish = datetime.now() + timedelta(seconds=eta_seconds)

    print(f"Validation Accuracy: {current_acc:.4f}")
    print(f"Validation F1      : {current_f1:.4f}")
    print(f"Combination time   : {combo_elapsed/60:.2f} minutes")
    print(f"Average/combo      : {avg_per_combo/60:.2f} minutes")
    print(f"ETA remaining      : {eta_seconds/60:.2f} minutes")
    print(f"Estimated finish   : {eta_finish.strftime('%Y-%m-%d %H:%M:%S')}")

    results.append({
        "uni_vocab": uni_vocab,
        "uni_min_df": uni_min_df,
        "bi_vocab": bi_vocab,
        "bi_min_df": bi_min_df,
        "reg_param": reg_param,
        "max_iter": max_iter,
        "val_accuracy": current_acc,
        "val_f1": current_f1
    })

    if current_f1 > best_f1:
        best_f1 = current_f1
        best_params = {
            "uni_vocab": uni_vocab,
            "uni_min_df": uni_min_df,
            "bi_vocab": bi_vocab,
            "bi_min_df": bi_min_df,
            "reg_param": reg_param,
            "max_iter": max_iter
        }
        print(">>> NEW BEST COMBINATION FOUND <<<")

grid_total_time = time.time() - grid_start_time

print("\n================ BEST PARAMETERS =================")
print(best_params)
print(f"Best validation F1: {best_f1:.4f}")
print(f"Total grid time   : {grid_total_time/60:.2f} minutes")

# ============================================================
# 8. FINAL TRAINING
# ============================================================

final_pipeline = Pipeline(
    stages=[
        NGram(n=2, inputCol="tokens_lemmatized", outputCol="bigrams"),
        CountVectorizer(
            inputCol="tokens_lemmatized",
            outputCol="uni_tf",
            vocabSize=best_params["uni_vocab"],
            minDF=best_params["uni_min_df"]
        ),
        IDF(inputCol="uni_tf", outputCol="uni_tfidf"),
        CountVectorizer(
            inputCol="bigrams",
            outputCol="bi_tf",
            vocabSize=best_params["bi_vocab"],
            minDF=best_params["bi_min_df"]
        ),
        IDF(inputCol="bi_tf", outputCol="bi_tfidf"),
        VectorAssembler(
            inputCols=["uni_tfidf", "bi_tfidf", "token_count", "review_length_chars"],
            outputCol="features"
        ),
        OneVsRest(
            labelCol="label",
            featuresCol="features",
            classifier=LinearSVC(
                labelCol="label",
                featuresCol="features",
                regParam=best_params["reg_param"],
                maxIter=best_params["max_iter"]
            )
        )
    ]
)

print("\n================ TRAINING FINAL TUNED MODEL =================")
final_train_start = time.time()
final_model = final_pipeline.fit(full_train_input)
final_train_elapsed = time.time() - final_train_start
print(f"Final training time: {final_train_elapsed/60:.2f} minutes")

final_predictions = final_model.transform(full_test_input)

# ============================================================
# 9. FINAL EVALUATION
# ============================================================

final_accuracy = accuracy_eval.evaluate(final_predictions)
final_f1 = evaluator_f1.evaluate(final_predictions)
final_precision = precision_eval.evaluate(final_predictions)
final_recall = recall_eval.evaluate(final_predictions)

print("\n================ TASK 3 FINAL RESULTS =================")
print(f"Tuned OVR + LinearSVC Accuracy  : {final_accuracy:.4f}")
print(f"Tuned OVR + LinearSVC F1        : {final_f1:.4f}")
print(f"Tuned OVR + LinearSVC Precision : {final_precision:.4f}")
print(f"Tuned OVR + LinearSVC Recall    : {final_recall:.4f}")

print("\n================ CONFUSION MATRIX =================")
final_predictions.groupBy("label", "prediction").count().orderBy("label", "prediction").show(300, truncate=False)

# ============================================================
# 10. SAVE OUTPUTS
# ============================================================

predictions_dir = os.path.join(TASK3_OUTPUT_DIR, "tuned_ovr_svc_predictions")
final_predictions.select(
    "label", "prediction", "clean_text"
).write.mode("overwrite").parquet(predictions_dir)

grid_results_path = os.path.join(TASK3_REPORT_DIR, "task3_grid_results.txt")
with open(grid_results_path, "w", encoding="utf-8") as f:
    f.write("TASK 3 GRID SEARCH RESULTS\n\n")
    for i, row in enumerate(results, start=1):
        f.write(f"Combination {i}\n")
        f.write(str(row) + "\n\n")

report_text = f"""
TASK 3 SUMMARY REPORT

Selected model:
OneVsRest + LinearSVC

Hyperparameter tuning method:
Manual Grid Search

Tuned parameters:
- CountVectorizer unigram vocabSize
- CountVectorizer unigram minDF
- CountVectorizer bigram vocabSize
- CountVectorizer bigram minDF
- LinearSVC regParam
- LinearSVC maxIter

Best parameters found:
Unigram vocabSize = {best_params["uni_vocab"]}
Unigram minDF     = {best_params["uni_min_df"]}
Bigram vocabSize  = {best_params["bi_vocab"]}
Bigram minDF      = {best_params["bi_min_df"]}
LinearSVC regParam= {best_params["reg_param"]}
LinearSVC maxIter = {best_params["max_iter"]}

Best validation F1:
{best_f1:.4f}

Final tuned model performance:
Accuracy  = {final_accuracy:.4f}
F1        = {final_f1:.4f}
Precision = {final_precision:.4f}
Recall    = {final_recall:.4f}

Grid search time:
{grid_total_time/60:.2f} minutes

Final training time:
{final_train_elapsed/60:.2f} minutes
"""

report_path = os.path.join(TASK3_REPORT_DIR, "task3_summary.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report_text.strip())

predictions_zip = shutil.make_archive(
    os.path.join(TASK3_OUTPUT_DIR, "tuned_ovr_svc_predictions"),
    "zip",
    predictions_dir
)

outputs_zip = shutil.make_archive(
    os.path.join(OUTPUT_DIR, "task3_dbpedia14_outputs"),
    "zip",
    TASK3_OUTPUT_DIR
)

print("\n================ OUTPUTS SAVED =================")
print("Predictions dir :", predictions_dir)
print("Predictions zip :", predictions_zip)
print("Outputs zip     :", outputs_zip)
print("Report path     :", report_path)

spark.stop()