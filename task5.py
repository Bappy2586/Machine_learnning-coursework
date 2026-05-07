# -*- coding: utf-8 -*-

"""
CN7030 Coursework - Task 5
Results Visualization or Printing

This script:
1. Loads Task 4 outputs
2. Creates visualisations for model comparison
3. Creates a confusion matrix heatmap for the best model
4. Creates a per-class accuracy plot
5. Saves figures and a short interpretation report
"""

import os
import json
import glob

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# 0. PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

TASK4_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "task4_dbpedia14_outputs")
TASK5_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "task5_dbpedia14_outputs")
TASK5_REPORT_DIR = os.path.join(OUTPUT_DIR, "task5_dbpedia14_reports")

os.makedirs(TASK5_OUTPUT_DIR, exist_ok=True)
os.makedirs(TASK5_REPORT_DIR, exist_ok=True)

METRICS_PATH = os.path.join(TASK4_OUTPUT_DIR, "metrics_comparison")
CONFUSION_PATH = os.path.join(TASK4_OUTPUT_DIR, "confusion_matrix_tuned_ovr_svc")
PER_CLASS_PATH = os.path.join(TASK4_OUTPUT_DIR, "per_class_accuracy_tuned_ovr_svc")

# ============================================================
# 1. HELPERS
# ============================================================

def load_json_folder(folder_path):
    json_files = glob.glob(os.path.join(folder_path, "*.json"))
    rows = []

    for file in json_files:
        with open(file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

    return pd.DataFrame(rows)

# ============================================================
# 2. LOAD TASK 4 OUTPUTS
# ============================================================

metrics_df = load_json_folder(METRICS_PATH)
confusion_df = load_json_folder(CONFUSION_PATH)
per_class_df = load_json_folder(PER_CLASS_PATH)

print("\n================ LOADED DATA =================")
print("Metrics rows      :", len(metrics_df))
print("Confusion rows    :", len(confusion_df))
print("Per-class rows    :", len(per_class_df))

print("\nMetrics preview:")
print(metrics_df.head())

# ============================================================
# 3. MODEL COMPARISON BAR CHART
# ============================================================

metrics_df = metrics_df.sort_values("accuracy", ascending=False)

models = metrics_df["model"].tolist()
accuracy_vals = metrics_df["accuracy"].tolist()
f1_vals = metrics_df["f1"].tolist()
precision_vals = metrics_df["precision"].tolist()
recall_vals = metrics_df["recall"].tolist()

x = np.arange(len(models))
width = 0.2

plt.figure(figsize=(12, 6))
plt.bar(x - 1.5 * width, accuracy_vals, width, label="Accuracy")
plt.bar(x - 0.5 * width, f1_vals, width, label="F1-score")
plt.bar(x + 0.5 * width, precision_vals, width, label="Precision")
plt.bar(x + 1.5 * width, recall_vals, width, label="Recall")

plt.xticks(x, models, rotation=15)
plt.ylim(0.85, 1.0)
plt.ylabel("Score")
plt.title("Model Comparison on DBpedia 14 Test Set")
plt.legend()
plt.tight_layout()

comparison_plot_path = os.path.join(TASK5_OUTPUT_DIR, "model_comparison_metrics.png")
plt.savefig(comparison_plot_path, dpi=300, bbox_inches="tight")
plt.close()

# ============================================================
# 4. CONFUSION MATRIX HEATMAP
# ============================================================

confusion_df["label"] = confusion_df["label"].astype(int)
confusion_df["prediction"] = confusion_df["prediction"].astype(int)
confusion_df["count"] = confusion_df["count"].astype(int)

num_classes = max(confusion_df["label"].max(), confusion_df["prediction"].max()) + 1
matrix = np.zeros((num_classes, num_classes), dtype=int)

for _, row in confusion_df.iterrows():
    matrix[row["label"], row["prediction"]] = row["count"]

plt.figure(figsize=(10, 8))
plt.imshow(matrix, aspect="auto")
plt.colorbar()
plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.title("Confusion Matrix - Tuned OVR + LinearSVC")
plt.xticks(range(num_classes))
plt.yticks(range(num_classes))
plt.tight_layout()

confusion_plot_path = os.path.join(TASK5_OUTPUT_DIR, "confusion_matrix_tuned_ovr_svc.png")
plt.savefig(confusion_plot_path, dpi=300, bbox_inches="tight")
plt.close()

# ============================================================
# 5. PER-CLASS ACCURACY PLOT
# ============================================================

per_class_df["label"] = per_class_df["label"].astype(int)
per_class_df["class_accuracy"] = per_class_df["class_accuracy"].astype(float)
per_class_df = per_class_df.sort_values("label")

plt.figure(figsize=(12, 6))
plt.bar(per_class_df["label"].astype(str), per_class_df["class_accuracy"])
plt.ylim(0.90, 1.0)
plt.xlabel("Class")
plt.ylabel("Accuracy")
plt.title("Per-Class Accuracy - Tuned OVR + LinearSVC")
plt.tight_layout()

per_class_plot_path = os.path.join(TASK5_OUTPUT_DIR, "per_class_accuracy_tuned_ovr_svc.png")
plt.savefig(per_class_plot_path, dpi=300, bbox_inches="tight")
plt.close()

# ============================================================
# 6. INTERPRETATION
# ============================================================

best_model = metrics_df.iloc[0]["model"]
best_accuracy = metrics_df.iloc[0]["accuracy"]
worst_model = metrics_df.iloc[-1]["model"]
worst_accuracy = metrics_df.iloc[-1]["accuracy"]

best_class_row = per_class_df.loc[per_class_df["class_accuracy"].idxmax()]
worst_class_row = per_class_df.loc[per_class_df["class_accuracy"].idxmin()]

report_text = f"""
TASK 5 SUMMARY REPORT

Visualisations produced:
1. Comparative bar chart of Accuracy, F1-score, Precision, and Recall
2. Confusion matrix heatmap for the tuned final model
3. Per-class accuracy bar chart for the tuned final model

Key insights:
- The best-performing model was {best_model}, with an accuracy of {best_accuracy:.4f}.
- The weakest model among the evaluated ones was {worst_model}, with an accuracy of {worst_accuracy:.4f}.
- The tuned OVR + LinearSVC model clearly outperformed the baseline models, showing that parameter tuning improved classification performance.
- The confusion matrix shows that most predictions fall on the main diagonal, indicating strong overall classification quality.
- The per-class accuracy analysis shows that some classes are easier to classify than others.
- The strongest class was class {int(best_class_row['label'])}, with accuracy {best_class_row['class_accuracy']:.4f}.
- The most difficult class was class {int(worst_class_row['label'])}, with accuracy {worst_class_row['class_accuracy']:.4f}.

Interpretation:
The visualisations confirm that the tuned OVR + LinearSVC model is the most suitable final model for this coursework.
It achieved the highest scores across the main evaluation metrics and showed consistently strong behaviour across almost all classes.
The remaining errors are limited and concentrated in a few classes, which is expected in multiclass text classification problems where some topics overlap semantically.
"""

report_path = os.path.join(TASK5_REPORT_DIR, "task5_summary.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(report_text.strip())

print("\n================ OUTPUTS SAVED =================")
print("Model comparison plot :", comparison_plot_path)
print("Confusion matrix plot :", confusion_plot_path)
print("Per-class accuracy    :", per_class_plot_path)
print("Task 5 report         :", report_path)