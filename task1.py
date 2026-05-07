# -*- coding: utf-8 -*-

"""
CN7030 Coursework - Task 1
DBpedia 14 - Data Loading and Preprocessing with PySpark

Dataset structure expected:
archive/
 ├── train.csv
 └── test.csv

This script:
1. Reads the dataset using PySpark DataFrame
2. Performs preprocessing:
   - missing values
   - duplicate removal
   - text normalization
   - tokenization
   - stopword removal
   - stemming
   - lemmatization
   - TF-IDF
   - imbalance detection
   - proposed solution via class weights
3. Saves outputs for Task 2
"""

import os
import re
import unicodedata

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, ArrayType, IntegerType, DoubleType

from pyspark.ml import Pipeline
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, CountVectorizer, IDF

# ============================================================
# 0. PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

TRAIN_PATH = os.path.join(BASE_DIR, "archive", "train.csv")
TEST_PATH = os.path.join(BASE_DIR, "archive", "test.csv")

CLEAN_OUTPUT = os.path.join(OUTPUT_DIR, "task1_dbpedia14_clean_data")
TFIDF_OUTPUT = os.path.join(OUTPUT_DIR, "task1_dbpedia14_tfidf")
REPORT_OUTPUT = os.path.join(OUTPUT_DIR, "task1_dbpedia14_reports")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CLEAN_OUTPUT, exist_ok=True)
os.makedirs(TFIDF_OUTPUT, exist_ok=True)
os.makedirs(REPORT_OUTPUT, exist_ok=True)

# ============================================================
# 1. NLTK RESOURCES
# ============================================================

nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

# ============================================================
# 2. SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("CN7030_DBpedia14_Task1")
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
# 3. NLP HELPERS
# ============================================================

stop_words_set = set(stopwords.words("english"))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def clean_text_func(text):
    if text is None:
        return ""

    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("utf-8", "ignore")
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def stem_tokens_func(tokens):
    if tokens is None:
        return []
    return [stemmer.stem(tok) for tok in tokens if tok and tok not in stop_words_set]

def lemmatize_tokens_func(tokens):
    if tokens is None:
        return []
    return [lemmatizer.lemmatize(tok) for tok in tokens if tok and tok not in stop_words_set]

def token_count_func(tokens):
    if tokens is None:
        return 0
    return len(tokens)

clean_text_udf = F.udf(clean_text_func, StringType())
stem_tokens_udf = F.udf(stem_tokens_func, ArrayType(StringType()))
lemmatize_tokens_udf = F.udf(lemmatize_tokens_func, ArrayType(StringType()))
token_count_udf = F.udf(token_count_func, IntegerType())

# ============================================================
# 4. LOAD DATA
# ============================================================

if not os.path.exists(TRAIN_PATH):
    raise FileNotFoundError(f"Train file not found: {TRAIN_PATH}")

if not os.path.exists(TEST_PATH):
    raise FileNotFoundError(f"Test file not found: {TEST_PATH}")

print("\nUsing train file:", TRAIN_PATH)
print("Using test file :", TEST_PATH)

train_df = (
    spark.read
    .option("header", True)
    .option("multiLine", True)
    .option("escape", "\"")
    .option("quote", "\"")
    .csv(TRAIN_PATH)
    .withColumn("split", F.lit("train"))
)

test_df = (
    spark.read
    .option("header", True)
    .option("multiLine", True)
    .option("escape", "\"")
    .option("quote", "\"")
    .csv(TEST_PATH)
    .withColumn("split", F.lit("test"))
)

df = train_df.unionByName(test_df)

print("\n================ RAW DATA =================")
print(f"Total rows loaded: {df.count()}")
df.printSchema()
df.show(5, truncate=120)

# ============================================================
# 5. BASIC STRUCTURE
# ============================================================

# Expected DBpedia columns in the CSV:
# class, title, content
# But we detect them dynamically in case names vary slightly.

columns_lower = {c.lower(): c for c in df.columns}

label_col = None
for candidate in ["class", "label", "class_index"]:
    if candidate in columns_lower:
        label_col = columns_lower[candidate]
        break

title_col = None
for candidate in ["title", "review_title"]:
    if candidate in columns_lower:
        title_col = columns_lower[candidate]
        break

content_col = None
for candidate in ["content", "text", "review_text"]:
    if candidate in columns_lower:
        content_col = columns_lower[candidate]
        break

if label_col is None or title_col is None or content_col is None:
    raise RuntimeError(
        f"Could not identify expected columns. Found columns: {df.columns}"
    )

df = (
    df.select(
        F.monotonically_increasing_id().alias("id"),
        F.col(label_col).cast("int").alias("label"),
        F.col(title_col).alias("title"),
        F.col(content_col).alias("content"),
        F.col("split")
    )
)

print("\n================ SELECTED COLUMNS =================")
df.printSchema()

# ============================================================
# 6. MISSING VALUES + DUPLICATES
# ============================================================

print("\n================ NULL CHECK =================")
df.select([
    F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns
]).show(truncate=False)

df = df.filter(F.col("label").isNotNull())
df = df.withColumn("title", F.coalesce(F.col("title"), F.lit("")))
df = df.withColumn("content", F.coalesce(F.col("content"), F.lit("")))

df = df.withColumn("full_text", F.concat_ws(" ", F.col("title"), F.col("content")))
df = df.filter(F.length(F.trim(F.col("full_text"))) > 0)

before_dedup = df.count()
df = df.dropDuplicates(["label", "full_text"])
after_dedup = df.count()

print("\n================ DUPLICATES =================")
print(f"Rows before deduplication: {before_dedup}")
print(f"Rows after deduplication : {after_dedup}")
print(f"Duplicates removed       : {before_dedup - after_dedup}")

# ============================================================
# 7. CLASS DISTRIBUTION
# ============================================================

print("\n================ CLASS DISTRIBUTION =================")
df.groupBy("label").count().orderBy("label").show(20, truncate=False)

# ============================================================
# 8. DATA NORMALISATION
# ============================================================

df = df.withColumn("clean_text", clean_text_udf(F.col("full_text")))
df = df.filter(F.length(F.trim(F.col("clean_text"))) > 0)

print("\n================ CLEAN TEXT SAMPLE =================")
df.select("label", "full_text", "clean_text").show(5, truncate=120)

# ============================================================
# 9. TOKENISATION + STOPWORD REMOVAL
# ============================================================

tokenizer = RegexTokenizer(
    inputCol="clean_text",
    outputCol="tokens_raw",
    pattern="\\W+",
    minTokenLength=2
)

remover = StopWordsRemover(
    inputCol="tokens_raw",
    outputCol="tokens_nostop"
)

token_df = remover.transform(tokenizer.transform(df))

# ============================================================
# 10. STEMMING + LEMMATIZATION
# ============================================================

token_df = token_df.withColumn("tokens_stemmed", stem_tokens_udf(F.col("tokens_nostop")))
token_df = token_df.withColumn("tokens_lemmatized", lemmatize_tokens_udf(F.col("tokens_nostop")))

token_df = token_df.withColumn("review_length_chars", F.length(F.col("clean_text")))
token_df = token_df.withColumn("token_count", token_count_udf(F.col("tokens_lemmatized")))
token_df = token_df.filter(F.col("token_count") > 0)

print("\n================ NLP SAMPLE =================")
token_df.select(
    "label",
    "clean_text",
    "tokens_stemmed",
    "tokens_lemmatized",
    "review_length_chars",
    "token_count"
).show(5, truncate=120)

# ============================================================
# 11. TRAIN / TEST
# ============================================================

train_only = token_df.filter(F.col("split") == "train")
test_only = token_df.filter(F.col("split") == "test")

print("\n================ SPLIT COUNTS =================")
print("Train rows:", train_only.count())
print("Test rows :", test_only.count())

# ============================================================
# 12. TF-IDF
# ============================================================

vectorizer = CountVectorizer(
    inputCol="tokens_lemmatized",
    outputCol="tf_features",
    vocabSize=50000,
    minDF=5.0
)

idf = IDF(
    inputCol="tf_features",
    outputCol="tfidf_features"
)

tfidf_pipeline = Pipeline(stages=[vectorizer, idf])
tfidf_model = tfidf_pipeline.fit(train_only)

train_tfidf = tfidf_model.transform(train_only)
test_tfidf = tfidf_model.transform(test_only)

print("\n================ TF-IDF SAMPLE =================")
train_tfidf.select("label", "tokens_lemmatized", "tfidf_features").show(3, truncate=120)

# ============================================================
# 13. IMBALANCE + PROPOSED SOLUTION
# ============================================================

class_counts = (
    train_tfidf.groupBy("label")
    .count()
    .orderBy("label")
    .collect()
)

counts_dict = {row["label"]: row["count"] for row in class_counts}
min_count = min(counts_dict.values())
max_count = max(counts_dict.values())
imbalance_ratio = max_count / min_count if min_count > 0 else None

print("\n================ IMBALANCE ANALYSIS =================")
print("Class counts:", counts_dict)
print("Imbalance ratio (majority/minority):", imbalance_ratio)

total_train = train_tfidf.count()
num_classes = len(counts_dict)

weight_mapping = {
    int(label_value): float(total_train / (num_classes * label_count))
    for label_value, label_count in counts_dict.items()
}

mapping_expr = F.create_map(
    *[x for kv in weight_mapping.items() for x in (F.lit(kv[0]), F.lit(kv[1]))]
)

train_tfidf = train_tfidf.withColumn(
    "class_weight",
    mapping_expr[F.col("label")].cast(DoubleType())
)

print("\n================ CLASS WEIGHTS =================")
train_tfidf.groupBy("label").agg(
    F.count("*").alias("count"),
    F.first("class_weight").alias("weight")
).orderBy("label").show(20, truncate=False)

# ============================================================
# 14. SAVE OUTPUTS
# ============================================================

token_df.select(
    "id",
    "split",
    "label",
    "clean_text",
    "tokens_stemmed",
    "tokens_lemmatized",
    "review_length_chars",
    "token_count"
).limit(5000).coalesce(1).write.mode("overwrite").json(CLEAN_OUTPUT)

train_tfidf.select(
    "id", "label", "clean_text", "tokens_lemmatized", "tfidf_features", "class_weight"
).write.mode("overwrite").parquet(os.path.join(TFIDF_OUTPUT, "train"))

test_tfidf.select(
    "id", "label", "clean_text", "tokens_lemmatized", "tfidf_features"
).write.mode("overwrite").parquet(os.path.join(TFIDF_OUTPUT, "test"))

# ============================================================
# 15. REPORT
# ============================================================

report_text = f"""
TASK 1 SUMMARY REPORT

Dataset:
DBpedia 14

Why this dataset:
- multiclass text classification
- 14 classes
- benchmark dataset suitable for PySpark text mining

Preprocessing completed:
1. Loaded train and test data using PySpark DataFrames
2. Removed missing values
3. Removed duplicates
4. Combined title and content
5. Applied text normalization
6. Applied tokenization
7. Removed stopwords
8. Applied stemming
9. Applied lemmatization
10. Created TF-IDF features
11. Identified class imbalance
12. Prepared class weights as the proposed solution

Class counts:
{counts_dict}

Imbalance ratio:
{imbalance_ratio}
"""

with open(os.path.join(REPORT_OUTPUT, "task1_summary.txt"), "w", encoding="utf-8") as f:
    f.write(report_text.strip())

print("\n================ OUTPUTS SAVED =================")
print(f"Clean data output: {CLEAN_OUTPUT}")
print(f"TF-IDF output    : {TFIDF_OUTPUT}")
print(f"Report output    : {REPORT_OUTPUT}")

spark.stop()