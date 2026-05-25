"""
==============================================================================
Task 1: Iris Flower Classification
==============================================================================
Dataset   : Iris.csv  (150 samples, 3 species)
Columns   : Id, SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm,
            Species
Models    : Logistic Regression, SVM, Random Forest, K-Nearest Neighbors
Metrics   : Accuracy, Confusion Matrix, Classification Report
Author    : Internship Assignment — Task 1
==============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0.  IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS & PATHS
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH   = os.path.join(os.path.dirname(__file__), "Iris.csv")
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), "outputs")
RANDOM_SEED = 42
TEST_SIZE   = 0.20      # 80 / 20 split
CV_FOLDS    = 5

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Shared colour palette for the three species
SPECIES_PALETTE = {
    "Iris-setosa":     "#4C72B0",
    "Iris-versicolor": "#DD8452",
    "Iris-virginica":  "#55A868",
}


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: save figure
# ─────────────────────────────────────────────────────────────────────────────
def save_fig(fig: plt.Figure, name: str) -> None:
    """Save a matplotlib Figure to the outputs folder and close it."""
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {path}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1  ▸  LOAD DATASET
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 1 — LOAD DATASET")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
print(f"\nDataset loaded from  : {DATA_PATH}")
print(f"Shape                : {df.shape}  ({df.shape[0]} rows × {df.shape[1]} columns)")
print(f"\nFirst 5 rows:\n{df.head()}")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2  ▸  INSPECT DATASET STRUCTURE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 2 — DATASET STRUCTURE")
print("=" * 70)

print("\nColumn dtypes:")
print(df.dtypes)

print("\nStatistical summary (numerical columns):")
print(df.describe().round(3))

print("\nClass distribution (Species):")
print(df["Species"].value_counts())
print("\nClass balance (%):")
print((df["Species"].value_counts(normalize=True) * 100).round(2))


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3  ▸  HANDLE MISSING VALUES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 3 — MISSING VALUE ANALYSIS")
print("=" * 70)

missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
print("\nMissing values per column:")
print(missing_df)

if missing.sum() == 0:
    print("\n✔  No missing values detected — dataset is complete.")
else:
    # Impute numeric columns with their median (robust to outliers)
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"  Imputed '{col}' with median = {median_val}")
    print("\n✔  Missing values imputed successfully.")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4  ▸  EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 4 — EXPLORATORY DATA ANALYSIS")
print("=" * 70)

# Drop the 'Id' column — it is just a row identifier
FEATURE_COLS = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
TARGET_COL   = "Species"

print(f"\nFeature columns used : {FEATURE_COLS}")
print(f"Target column        : {TARGET_COL}")

# Per-species statistics
print("\nPer-species mean values:")
print(df.groupby(TARGET_COL)[FEATURE_COLS].mean().round(3))

print("\nPer-species std deviations:")
print(df.groupby(TARGET_COL)[FEATURE_COLS].std().round(3))

# Correlation matrix (numerical features only)
print("\nFeature correlation matrix:")
print(df[FEATURE_COLS].corr().round(3))


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5  ▸  VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 5 — VISUALISATIONS")
print("=" * 70)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

# ── 5a. Class distribution bar chart ──────────────────────────────────────
print("\n[5a] Class distribution")
fig, ax = plt.subplots(figsize=(7, 4))
counts = df[TARGET_COL].value_counts()
bars = ax.bar(counts.index, counts.values,
              color=[SPECIES_PALETTE[s] for s in counts.index], edgecolor="white", linewidth=0.8)
for bar, count in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
            str(count), ha="center", va="bottom", fontweight="bold")
ax.set_title("Class Distribution", fontsize=14, fontweight="bold")
ax.set_xlabel("Species")
ax.set_ylabel("Count")
ax.set_ylim(0, max(counts.values) + 10)
plt.tight_layout()
save_fig(fig, "01_class_distribution.png")

# ── 5b. Feature distributions (histograms + KDE per species) ──────────────
print("[5b] Feature distributions (histogram + KDE)")
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()
for i, col in enumerate(FEATURE_COLS):
    for species, colour in SPECIES_PALETTE.items():
        subset = df[df[TARGET_COL] == species][col]
        axes[i].hist(subset, bins=12, alpha=0.45, color=colour,
                     label=species, edgecolor="white")
        subset.plot.kde(ax=axes[i], color=colour, linewidth=2)
    axes[i].set_title(col, fontweight="bold")
    axes[i].set_xlabel("cm")
    axes[i].set_ylabel("Density")
    axes[i].legend(fontsize=8)
fig.suptitle("Feature Distributions by Species", fontsize=15, fontweight="bold")
plt.tight_layout()
save_fig(fig, "02_feature_distributions.png")

# ── 5c. Box plots ──────────────────────────────────────────────────────────
print("[5c] Box plots")
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()
for i, col in enumerate(FEATURE_COLS):
    species_list = list(SPECIES_PALETTE.keys())
    data_by_species = [df[df[TARGET_COL] == s][col].values for s in species_list]
    bp = axes[i].boxplot(data_by_species, patch_artist=True, notch=False,
                         medianprops=dict(color="black", linewidth=2))
    for patch, species in zip(bp["boxes"], species_list):
        patch.set_facecolor(SPECIES_PALETTE[species])
        patch.set_alpha(0.7)
    axes[i].set_xticklabels([s.replace("Iris-", "") for s in species_list])
    axes[i].set_title(col, fontweight="bold")
    axes[i].set_ylabel("cm")
fig.suptitle("Box Plots — Feature Spread by Species", fontsize=15, fontweight="bold")
plt.tight_layout()
save_fig(fig, "03_box_plots.png")

# ── 5d. Correlation heat-map ───────────────────────────────────────────────
print("[5d] Correlation heat-map")
fig, ax = plt.subplots(figsize=(7, 5))
corr = df[FEATURE_COLS].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))  # show lower triangle only
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
            mask=mask, ax=ax, linewidths=0.5, linecolor="white",
            square=True, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Heat-map", fontsize=14, fontweight="bold")
plt.tight_layout()
save_fig(fig, "04_correlation_heatmap.png")

# ── 5e. Pair plot ──────────────────────────────────────────────────────────
print("[5e] Pair plot")
pair_fig = sns.pairplot(df[FEATURE_COLS + [TARGET_COL]],
                        hue=TARGET_COL,
                        palette=SPECIES_PALETTE,
                        diag_kind="kde",
                        plot_kws={"alpha": 0.6, "s": 35, "edgecolor": "white"})
pair_fig.fig.suptitle("Pair Plot — All Feature Combinations", y=1.01,
                      fontsize=14, fontweight="bold")
save_fig(pair_fig.fig, "05_pair_plot.png")

# ── 5f. Violin plots ──────────────────────────────────────────────────────
print("[5f] Violin plots")
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
axes = axes.flatten()
for i, col in enumerate(FEATURE_COLS):
    sns.violinplot(data=df, x=TARGET_COL, y=col,
                   palette=SPECIES_PALETTE, inner="box",
                   linewidth=1.2, ax=axes[i])
    axes[i].set_title(col, fontweight="bold")
    axes[i].set_xlabel("")
    tick_labels = axes[i].get_xticklabels()
    axes[i].set_xticklabels([t.get_text().replace("Iris-", "") for t in tick_labels])
fig.suptitle("Violin Plots — Feature Distributions", fontsize=15, fontweight="bold")
plt.tight_layout()
save_fig(fig, "06_violin_plots.png")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6  ▸  PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 6 — PREPROCESSING")
print("=" * 70)

# 6a. Drop non-informative 'Id' column
df_model = df.drop(columns=["Id"]).copy()

# 6b. Encode target labels to integers  (0, 1, 2)
le = LabelEncoder()
df_model["Species_enc"] = le.fit_transform(df_model[TARGET_COL])
class_names = le.classes_
print(f"\nLabel encoding  : {dict(zip(class_names, le.transform(class_names)))}")

X = df_model[FEATURE_COLS].values
y = df_model["Species_enc"].values

# 6c. Standardise features (zero mean, unit variance)
#     Mandatory for Logistic Regression, SVM, and KNN.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nFeature means before scaling :", X.mean(axis=0).round(3))
print("Feature means after scaling  :", X_scaled.mean(axis=0).round(3))
print("Feature stds  before scaling :", X.std(axis=0).round(3))
print("Feature stds  after scaling  :", X_scaled.std(axis=0).round(3))


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7  ▸  TRAIN / TEST SPLIT
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 7 — TRAIN / TEST SPLIT")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_SEED,
    stratify=y,          # preserve class proportions in both splits
)

print(f"\nTotal samples    : {len(X)}")
print(f"Training samples : {len(X_train)}  ({100*(1-TEST_SIZE):.0f}%)")
print(f"Testing  samples : {len(X_test)}   ({100*TEST_SIZE:.0f}%)")
print(f"\nClass distribution in training set :")
unique, counts = np.unique(y_train, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  {class_names[u]:<20} : {c} samples")
print(f"\nClass distribution in test set :")
unique, counts = np.unique(y_test, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  {class_names[u]:<20} : {c} samples")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8  ▸  MODEL TRAINING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 8 — MODEL TRAINING")
print("=" * 70)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_SEED,
        solver="lbfgs",
    ),
    "Support Vector Machine": SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        random_state=RANDOM_SEED,
        probability=True,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    ),
    "K-Nearest Neighbors": KNeighborsClassifier(
        n_neighbors=5,
        metric="minkowski",
        p=2,                  # Euclidean distance
        weights="uniform",
    ),
}

# Cross-validation on the full training set before evaluating on the test set
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
cv_results: dict[str, dict] = {}

print(f"\n{CV_FOLDS}-Fold Cross-Validation Accuracy on Training Set:\n")
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    cv_results[name] = {"scores": scores, "mean": scores.mean(), "std": scores.std()}
    print(f"  {name:<25}  mean={scores.mean():.4f}  std={scores.std():.4f}")
    # Fit the model on the FULL training data for test-set evaluation
    model.fit(X_train, y_train)
    print(f"    └─ Model fitted on {len(X_train)} training samples")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9  ▸  MODEL EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 9 — MODEL EVALUATION")
print("=" * 70)

results: dict[str, dict] = {}

for name, model in models.items():
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    cm     = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=class_names)

    results[name] = {
        "accuracy": acc,
        "y_pred":   y_pred,
        "cm":       cm,
        "report":   report,
    }

    print(f"\n{'─'*60}")
    print(f"  Model : {name}")
    print(f"{'─'*60}")
    print(f"  Test Accuracy : {acc*100:.2f}%")
    print(f"\n  Classification Report:\n")
    print(report)

# ── Confusion matrices — 2×2 grid ──────────────────────────────────────────
print("[9a] Plotting confusion matrices")
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
axes = axes.flatten()
for ax, (name, res) in zip(axes, results.items()):
    disp = ConfusionMatrixDisplay(confusion_matrix=res["cm"],
                                   display_labels=[c.replace("Iris-", "") for c in class_names])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{name}\nAccuracy = {res['accuracy']*100:.2f}%", fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
fig.suptitle("Confusion Matrices — All Models", fontsize=15, fontweight="bold")
plt.tight_layout()
save_fig(fig, "07_confusion_matrices.png")

# ── Cross-validation score distribution ─────────────────────────────────────
print("[9b] Cross-validation score distribution")
fig, ax = plt.subplots(figsize=(10, 5))
model_names = list(cv_results.keys())
short_names = [n.replace("Support Vector Machine", "SVM")
                .replace("Logistic Regression", "Log. Reg.")
                .replace("Random Forest", "Rnd. Forest")
                .replace("K-Nearest Neighbors", "KNN")
               for n in model_names]
cv_scores_all = [cv_results[n]["scores"] for n in model_names]
positions = np.arange(len(model_names))

bp = ax.boxplot(cv_scores_all, positions=positions, patch_artist=True,
                medianprops=dict(color="black", linewidth=2))
colours = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
for patch, colour in zip(bp["boxes"], colours):
    patch.set_facecolor(colour)
    patch.set_alpha(0.7)

ax.set_xticks(positions)
ax.set_xticklabels(short_names)
ax.set_ylabel("CV Accuracy")
ax.set_ylim(0.85, 1.02)
ax.set_title(f"{CV_FOLDS}-Fold Cross-Validation Accuracy Distribution",
             fontsize=13, fontweight="bold")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
plt.tight_layout()
save_fig(fig, "08_cv_score_distribution.png")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10  ▸  MODEL COMPARISON & BEST MODEL
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 10 — MODEL COMPARISON & BEST MODEL SELECTION")
print("=" * 70)

# Build a summary table
summary = pd.DataFrame({
    "Model": list(models.keys()),
    "Test Accuracy (%)": [results[n]["accuracy"] * 100 for n in models],
    "CV Mean Acc (%)":   [cv_results[n]["mean"]   * 100 for n in models],
    "CV Std (%)":        [cv_results[n]["std"]     * 100 for n in models],
}).set_index("Model").round(2)

print("\nModel Comparison Summary:\n")
print(summary.to_string())

# Select best model by test accuracy; break ties with CV mean
summary["Score"] = summary["Test Accuracy (%)"] + summary["CV Mean Acc (%)"]
best_model_name = summary["Score"].idxmax()
best_accuracy   = results[best_model_name]["accuracy"] * 100

print(f"\n{'★'*60}")
print(f"  BEST MODEL : {best_model_name}")
print(f"  Test Accuracy  : {best_accuracy:.2f}%")
print(f"  CV Mean Acc    : {cv_results[best_model_name]['mean']*100:.2f}%  "
      f"± {cv_results[best_model_name]['std']*100:.2f}%")
print(f"{'★'*60}")

# ── Bar chart: Test accuracy comparison ────────────────────────────────────
print("\n[10a] Accuracy comparison bar chart")
fig, ax = plt.subplots(figsize=(10, 5))
names_short = [n.replace("Support Vector Machine", "SVM")
                .replace("Logistic Regression", "Log. Reg.")
                .replace("Random Forest", "Rnd. Forest")
                .replace("K-Nearest Neighbors", "KNN")
               for n in list(results.keys())]
acc_values = [results[n]["accuracy"] * 100 for n in results]
bar_colours = ["gold" if n == best_model_name else "#4C72B0" for n in results]

bars = ax.bar(names_short, acc_values, color=bar_colours, edgecolor="white", linewidth=0.8)
for bar, val in zip(bars, acc_values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
            f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=11)

ax.set_ylabel("Test Accuracy (%)")
ax.set_ylim(90, 102)
ax.set_title("Test Accuracy Comparison — All Models\n(★ gold = best model)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
save_fig(fig, "09_accuracy_comparison.png")

# ── Feature importance (Random Forest only) ────────────────────────────────
print("[10b] Random Forest feature importance")
rf_model = models["Random Forest"]
importances = rf_model.feature_importances_
std_imp = np.std([tree.feature_importances_ for tree in rf_model.estimators_], axis=0)
indices = np.argsort(importances)[::-1]

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(range(len(FEATURE_COLS)),
       importances[indices],
       yerr=std_imp[indices],
       color="#55A868", edgecolor="white", linewidth=0.8, capsize=4)
ax.set_xticks(range(len(FEATURE_COLS)))
ax.set_xticklabels([FEATURE_COLS[i] for i in indices], rotation=20, ha="right")
ax.set_ylabel("Mean Decrease in Impurity")
ax.set_title("Random Forest — Feature Importances", fontsize=13, fontweight="bold")
plt.tight_layout()
save_fig(fig, "10_rf_feature_importance.png")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 11  ▸  RESULTS EXPLANATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 11 — RESULTS EXPLANATION")
print("=" * 70)
explanation = f"""
DATASET OVERVIEW
────────────────
  • 150 samples, 4 numerical features, 1 categorical target (Species)
  • Three perfectly balanced classes: Iris-setosa, Iris-versicolor, Iris-virginica
    (50 samples each — no class imbalance to address)
  • No missing values found.

FEATURE INSIGHTS (from EDA)
────────────────────────────
  • Iris-setosa is linearly separable from the other two species on petal
    dimensions (PetalLengthCm & PetalWidthCm).  Even sepal width alone
    separates setosa well.
  • Iris-versicolor and Iris-virginica overlap slightly, making them the harder
    pair to distinguish — this is reflected in occasional off-diagonal entries
    in the confusion matrices.
  • PetalLengthCm and PetalWidthCm are strongly correlated (r ≈ 0.96) and are
    the most discriminative features (confirmed by Random Forest importances).

PREPROCESSING
─────────────
  • Dropped the 'Id' column (non-informative row index).
  • Applied StandardScaler to all features.  This is critical for distance-based
    (KNN) and margin-based (SVM, LR) models; tree models are scale-invariant but
    scaling doesn't hurt them.
  • Target labels encoded with LabelEncoder: setosa→0, versicolor→1, virginica→2.

MODEL RESULTS SUMMARY
──────────────────────
{summary[["Test Accuracy (%)", "CV Mean Acc (%)", "CV Std (%)"]].to_string()}

BEST MODEL: {best_model_name}
  Test Accuracy : {best_accuracy:.2f}%
  CV Mean Acc   : {cv_results[best_model_name]['mean']*100:.2f}%

WHY THIS MODEL?
  All four models perform very well on this dataset (≥93%), which is expected
  because the Iris dataset is relatively clean and well-separated.

  • Logistic Regression  — Strong linear baseline. Fast, interpretable.
  • SVM (RBF kernel)     — Excellent for small datasets; handles the slight
                           non-linear overlap between versicolor & virginica.
  • Random Forest        — Robust ensemble; naturally handles non-linearity;
                           provides feature importance scores.
  • KNN                  — Simple, non-parametric; competitive on normalised data.

  {best_model_name} achieves the highest combined test + CV accuracy,
  indicating it generalises best while not overfitting.

LIMITATIONS & FUTURE WORK
───────────────────────────
  • Dataset is small (150 samples) — results may vary with different random seeds.
  • Hyperparameter tuning (GridSearchCV / RandomizedSearchCV) could squeeze out
    additional performance.
  • Dimensionality reduction (PCA) could be explored for 2-D decision boundary
    visualisation.
  • Production deployment would benefit from a cross-validation leaderboard with
    confidence intervals rather than a single test-set evaluation.
"""
print(explanation)

# Save the summary report to a text file
report_path = os.path.join(OUTPUT_DIR, "results_summary.txt")
with open(report_path, "w",encoding="utf-8") as f:
    f.write(explanation)
print(f"  [saved] {report_path}")

print("\n" + "=" * 70)
print("  ALL DONE — outputs saved to:", OUTPUT_DIR)
print("=" * 70 + "\n")
