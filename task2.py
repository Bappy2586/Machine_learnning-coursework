# -*- coding: utf-8 -*-

"""
CN7030 Coursework - Task 2
DBpedia 14 - Model Selection and Implementation with PySpark

Models implemented:
1. Naive Bayes
2. Multinomial Logistic Regression
3. OneVsRest + LinearSVC

Notes:
- This version assumes Task 1 already produced:
    outputs/task1_dbpedia14_tfidf/train
    outputs/task1_dbpedia14_tfidf/test
- Labels are assumed to already be valid non-negative integers.
- Extra checks are included to avoid common runtime issues.
"""

import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from pyspark.ml import Pipeline
from pyspark.ml.classification import NaiveBayes, LogisticRegression, LinearSVC, OneVsRest
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import NGram, CountVectorizer, IDF, VectorAssembler
from pyspark.ml.tuning import TrainValidationSplit, ParamGridBuilder

# ============================================================
# 0. PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

TASK1_TFIDF_DIR = os.path.join(OUTPUT_DIR, "task1_dbpedia14_tfidf")
TRAIN_PATH = os.path.join(TASK1_TFIDF_DIR, "train")
TEST_PATH = os.path.join(TASK1_TFIDF_DIR, "test")

TASK2_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "task2_dbpedia14_outputs")
TASK2_REPORT_DIR = os.path.join(OUTPUT_DIR, "task2_dbpedia14_reports")

os.makedirs(TASK2_OUTPUT_DIR, exist_ok=True)
os.makedirs(TASK2_REPORT_DIR, exist_ok=True)

# ============================================================
# 1. SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("CN7030_DBpedia14_Task2")
    .config("spark.sql.repl.eagerEval.enabled", "true")
    .config("spark.driver.memory", "8g")
    .config("spark.executor.memory", "8g")
    .config("spark.driver.maxResultSize", "2g")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.default.parallelism", "8")
    .config("spark.python.worker.reuse", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# ============================================================
# 2. LOAD TASK 1 OUTPUTS
# ============================================================

if not os.path.exists(TRAIN_PATH):
    raise FileNotFoundError(f"Train parquet path not found: {TRAIN_PATH}")

if not os.path.exists(TEST_PATH):
    raise FileNotFoundError(f"Test parquet path not found: {TEST_PATH}")

train_df = spark.read.parquet(TRAIN_PATH)
test_df = spark.read.parquet(TEST_PATH)

print("\n================ INPUT DATA =================")
print("Train rows:", train_df.count())
print("Test rows :", test_df.count())

print("\n================ INPUT SCHEMA =================")
train_df.printSchema()

# ============================================================
# 3. LABEL CHECK
# ============================================================

print("\n================ LABEL CHECK =================")
train_df.groupBy("label").count().orderBy("label").show(30, truncate=False)
test_df.groupBy("label").count().orderBy("label").show(30, truncate=False)

train_df.select(
    F.min("label").alias("train_min_label"),
    F.max("label").alias("train_max_label")
).show()

test_df.select(
    F.min("label").alias("test_min_label"),
    F.max("label").alias("test_max_label")
).show()

# DBpedia archive CSVs are commonly already 0-based.
# We keep labels as they are, but cast safely to double for MLlib.
train_df = train_df.withColumn("label_indexed", F.col("label").cast("double"))
test_df = test_df.withColumn("label_indexed", F.col("label").cast("double"))

# Safety check against negative labels
negative_train = train_df.filter(F.col("label_indexed") < 0).count()
negative_test = test_df.filter(F.col("label_indexed") < 0).count()

if negative_train > 0 or negative_test > 0:
    raise RuntimeError(
        f"Negative labels detected. Train negatives: {negative_train}, Test negatives: {negative_test}"
    )

# ============================================================
# 4. FEATURE PREPARATION
# ============================================================

train_df = train_df.withColumn("token_count", F.size(F.col("tokens_lemmatized")).cast("double"))
test_df = test_df.withColumn("token_count", F.size(F.col("tokens_lemmatized")).cast("double"))

train_df = train_df.withColumn("review_length_chars", F.length(F.col("clean_text")).cast("double"))
test_df = test_df.withColumn("review_length_chars", F.length(F.col("clean_text")).cast("double"))

# Keep only rows with valid labels/features
train_df = train_df.filter(F.col("label_indexed").isNotNull())
test_df = test_df.filter(F.col("label_indexed").isNotNull())

train_df = train_df.filter(F.col("tfidf_features").isNotNull())
test_df = test_df.filter(F.col("tfidf_features").isNotNull())

train_df = train_df.filter(F.size(F.col("tokens_lemmatized")) > 0)
test_df = test_df.filter(F.size(F.col("tokens_lemmatized")) > 0)

# ============================================================
# 5. MODEL 1 - NAIVE BAYES
# ============================================================

nb_train = train_df.select(
    F.col("label_indexed").alias("label"),
    F.col("tfidf_features").alias("features")
)

nb_test = test_df.select(
    F.col("label_indexed").alias("label"),
    F.col("tfidf_features").alias("features")
)

nb = NaiveBayes(
    labelCol="label",
    featuresCol="features",
    modelType="multinomial",
    smoothing=1.0
)

print("\n================ TRAINING NAIVE BAYES =================")
nb_model = nb.fit(nb_train)
nb_predictions = nb_model.transform(nb_test)

# ============================================================
# 6. TUNING SAMPLE
# ============================================================

# Smaller stratified sample to keep tuning stable on local machine
label_values = [row["label_indexed"] for row in train_df.select("label_indexed").distinct().collect()]
fractions = {float(v): 0.10 for v in label_values}

tuning_sample = train_df.sampleBy("label_indexed", fractions=fractions, seed=42)

print("\n================ TUNING SAMPLE =================")
print("Rows in tuning sample:", tuning_sample.count())

tuning_input = tuning_sample.select(
    F.col("label_indexed").alias("label"),
    "tokens_lemmatized",
    "token_count",
    "review_length_chars",
    F.col("class_weight").cast("double").alias("class_weight")
)

full_train_input = train_df.select(
    F.col("label_indexed").alias("label"),
    "tokens_lemmatized",
    "token_count",
    "review_length_chars",
    F.col("class_weight").cast("double").alias("class_weight")
)

full_test_input = test_df.select(
    F.col("label_indexed").alias("label"),
    "tokens_lemmatized",
    "token_count",
    "review_length_chars",
    "clean_text"
)

evaluator_f1 = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="f1"
)

# ============================================================
# 7. MODEL 2 - MULTINOMIAL LOGISTIC REGRESSION
# ============================================================

pipeline_lr = Pipeline(
    stages=[
        NGram(n=2, inputCol="tokens_lemmatized", outputCol="bigrams"),
        CountVectorizer(
            inputCol="tokens_lemmatized",
            outputCol="uni_tf",
            vocabSize=80000,
            minDF=5.0
        ),
        IDF(inputCol="uni_tf", outputCol="uni_tfidf"),
        CountVectorizer(
            inputCol="bigrams",
            outputCol="bi_tf",
            vocabSize=40000,
            minDF=3.0
        ),
        IDF(inputCol="bi_tf", outputCol="bi_tfidf"),
        VectorAssembler(
            inputCols=["uni_tfidf", "bi_tfidf", "token_count", "review_length_chars"],
            outputCol="features"
        ),
        LogisticRegression(
            labelCol="label",
            featuresCol="features",
            weightCol="class_weight",
            family="multinomial",
            maxIter=100
        )
    ]
)

paramGrid_lr = (
    ParamGridBuilder()
    .addGrid(pipeline_lr.getStages()[1].vocabSize, [50000, 80000])
    .addGrid(pipeline_lr.getStages()[3].vocabSize, [20000, 40000])
    .addGrid(pipeline_lr.getStages()[-1].regParam, [0.0, 0.05])
    .addGrid(pipeline_lr.getStages()[-1].elasticNetParam, [0.0, 0.2])
    .build()
)

tvs_lr = TrainValidationSplit(
    estimator=pipeline_lr,
    estimatorParamMaps=paramGrid_lr,
    evaluator=evaluator_f1,
    trainRatio=0.85,
    parallelism=1
)

print("\n================ TUNING LOGISTIC REGRESSION =================")
tvs_model_lr = tvs_lr.fit(tuning_input)
final_model_lr = tvs_model_lr.bestModel
final_predictions_lr = final_model_lr.transform(full_test_input)

# ============================================================
# 8. MODEL 3 - OVR + LINEAR SVC
# ============================================================

# IMPORTANT:
# Do NOT use weightCol inside LinearSVC here, to avoid the previous OVR field errors.

pipeline_svc = Pipeline(
    stages=[
        NGram(n=2, inputCol="tokens_lemmatized", outputCol="bigrams"),
        CountVectorizer(
            inputCol="tokens_lemmatized",
            outputCol="uni_tf",
            vocabSize=50000,
            minDF=10.0
        ),
        IDF(inputCol="uni_tf", outputCol="uni_tfidf"),
        CountVectorizer(
            inputCol="bigrams",
            outputCol="bi_tf",
            vocabSize=20000,
            minDF=5.0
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
                maxIter=80,
                regParam=0.05
            )
        )
    ]
)

paramGrid_svc = (
    ParamGridBuilder()
    .addGrid(pipeline_svc.getStages()[1].vocabSize, [50000])
    .addGrid(pipeline_svc.getStages()[3].vocabSize, [20000, 40000])
    .build()
)

tvs_svc = TrainValidationSplit(
    estimator=pipeline_svc,
    estimatorParamMaps=paramGrid_svc,
    evaluator=evaluator_f1,
    trainRatio=0.85,
    parallelism=1
)

print("\n================ TUNING OVR + LINEAR SVC =================")
tvs_model_svc = tvs_svc.fit(tuning_input)
final_model_svc = tvs_model_svc.bestModel
final_predictions_svc = final_model_svc.transform(full_test_input)

# ============================================================
# 9. EVALUATION
# ============================================================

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

# Naive Bayes
nb_accuracy = accuracy_eval.evaluate(nb_predictions)
nb_f1 = f1_eval.evaluate(nb_predictions)
nb_precision = precision_eval.evaluate(nb_predictions)
nb_recall = recall_eval.evaluate(nb_predictions)

# Logistic Regression
lr_accuracy = accuracy_eval.evaluate(final_predictions_lr)
lr_f1 = f1_eval.evaluate(final_predictions_lr)
lr_precision = precision_eval.evaluate(final_predictions_lr)
lr_recall = recall_eval.evaluate(final_predictions_lr)

# OVR + LinearSVC
svc_accuracy = accuracy_eval.evaluate(final_predictions_svc)
svc_f1 = f1_eval.evaluate(final_predictions_svc)
svc_precision = precision_eval.evaluate(final_predictions_svc)
svc_recall = recall_eval.evaluate(final_predictions_svc)

print("\n================ FINAL RESULTS =================")
print(f"Naive Bayes Accuracy          : {nb_accuracy:.4f}")
print(f"Naive Bayes F1                : {nb_f1:.4f}")
print(f"Naive Bayes Precision         : {nb_precision:.4f}")
print(f"Naive Bayes Recall            : {nb_recall:.4f}")
print()

print(f"Logistic Regression Accuracy  : {lr_accuracy:.4f}")
print(f"Logistic Regression F1        : {lr_f1:.4f}")
print(f"Logistic Regression Precision : {lr_precision:.4f}")
print(f"Logistic Regression Recall    : {lr_recall:.4f}")
print()

print(f"OVR + LinearSVC Accuracy      : {svc_accuracy:.4f}")
print(f"OVR + LinearSVC F1            : {svc_f1:.4f}")
print(f"OVR + LinearSVC Precision     : {svc_precision:.4f}")
print(f"OVR + LinearSVC Recall        : {svc_recall:.4f}")

best_model_name = "Logistic Regression"
best_predictions = final_predictions_lr
best_accuracy = lr_accuracy

if svc_accuracy > best_accuracy:
    best_model_name = "OVR + LinearSVC"
    best_predictions = final_predictions_svc
    best_accuracy = svc_accuracy

if nb_accuracy > best_accuracy:
    best_model_name = "Naive Bayes"
    best_predictions = nb_predictions
    best_accuracy = nb_accuracy

print(f"\n================ BEST MODEL: {best_model_name} =================")
print(f"Best model accuracy: {best_accuracy:.4f}")

print("\n================ BEST MODEL CONFUSION MATRIX =================")
best_predictions.groupBy("label", "prediction").count().orderBy("label", "prediction").show(300, truncate=False)

# ============================================================
# 10. SAVE OUTPUTS
# ============================================================

nb_predictions.select(
    "label", "prediction", "probability"
).write.mode("overwrite").parquet(os.path.join(TASK2_OUTPUT_DIR, "naive_bayes_predictions"))

final_predictions_lr.select(
    "label", "prediction", "probability", "clean_text"
).write.mode("overwrite").parquet(os.path.join(TASK2_OUTPUT_DIR, "logistic_regression_predictions"))

final_predictions_svc.select(
    "label", "prediction", "clean_text"
).write.mode("overwrite").parquet(os.path.join(TASK2_OUTPUT_DIR, "ovr_linear_svc_predictions"))

# ============================================================
# 11. REPORT
# ============================================================

report_text = f"""
TASK 2 SUMMARY REPORT

Selected problem type:
Multiclass text classification

Models implemented:
1. Naive Bayes
2. Multinomial Logistic Regression
3. OneVsRest + LinearSVC

Why these models were selected:
DBpedia 14 is a multiclass topic classification dataset. Naive Bayes was used as a baseline text-mining model.
Logistic Regression was used because it is efficient and strong on sparse TF-IDF text features.
OneVsRest + LinearSVC was used as an alternative higher-capacity classifier for high-dimensional sparse text spaces.

Feature improvements:
1. Reused cleaned and lemmatised text from Task 1
2. Used TF-IDF from Task 1 for Naive Bayes baseline
3. Added bigrams using NGram for the stronger models
4. Built separate unigram and bigram vocabularies using CountVectorizer
5. Applied IDF to both feature spaces
6. Added token count and review length as numeric features
7. Tuned model parameters using TrainValidationSplit
8. Added validation checks for labels to avoid invalid class encoding

Naive Bayes:
Accuracy  = {nb_accuracy:.4f}
F1        = {nb_f1:.4f}
Precision = {nb_precision:.4f}
Recall    = {nb_recall:.4f}

Logistic Regression:
Accuracy  = {lr_accuracy:.4f}
F1        = {lr_f1:.4f}
Precision = {lr_precision:.4f}
Recall    = {lr_recall:.4f}

OneVsRest + LinearSVC:
Accuracy  = {svc_accuracy:.4f}
F1        = {svc_f1:.4f}
Precision = {svc_precision:.4f}
Recall    = {svc_recall:.4f}

Best model:
{best_model_name} with accuracy = {best_accuracy:.4f}

Bias and variance discussion:
Naive Bayes is a simple baseline and can have higher bias.
Logistic Regression reduces bias by using richer sparse features while regularisation helps control variance.
OneVsRest + LinearSVC can improve class separation in high-dimensional text spaces, but it is more computationally expensive and can be less stable in local environments.
"""

report_path = os.path.join(TASK2_REPORT_DIR, "task2_summary.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report_text.strip())

print("\n================ OUTPUTS SAVED =================")
print("Task 2 outputs saved to:", TASK2_OUTPUT_DIR)
print("Task 2 report saved to :", report_path)

spark.stop()