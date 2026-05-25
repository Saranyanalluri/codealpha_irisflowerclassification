# Task 1 — Iris Flower Classification

## Overview
A complete machine learning pipeline that classifies Iris flowers into one of
three species (*Iris-setosa*, *Iris-versicolor*, *Iris-virginica*) using four
supervised learning models.

## Dataset
| File | Rows | Columns |
|------|------|---------|
| `Iris.csv` | 150 | Id, SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm, Species |

Classes are perfectly balanced (50 samples each). No missing values.

## Requirements
```
Python ≥ 3.9
numpy
pandas
matplotlib
seaborn
scikit-learn
```

Install all at once:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## How to Run
```bash
cd iris_classification
python iris_classification.py
```

All plots and the results summary are written to the `outputs/` folder.

## Project Structure
```
iris_classification/
├── Iris.csv                    ← dataset (upload here)
├── iris_classification.py      ← main script (all 11 sections)
├── README.md                   ← this file
└── outputs/                    ← generated after running the script
    ├── 01_class_distribution.png
    ├── 02_feature_distributions.png
    ├── 03_box_plots.png
    ├── 04_correlation_heatmap.png
    ├── 05_pair_plot.png
    ├── 06_violin_plots.png
    ├── 07_confusion_matrices.png
    ├── 08_cv_score_distribution.png
    ├── 09_accuracy_comparison.png
    ├── 10_rf_feature_importance.png
    └── results_summary.txt
```

## Pipeline Summary
| Section | What it does |
|---------|-------------|
| 1 | Load CSV, display head |
| 2 | Inspect dtypes, statistics, class balance |
| 3 | Detect & impute missing values (median) |
| 4 | Per-species stats, correlation matrix |
| 5 | 10 visualisations (histograms, box plots, pair plot, violins, heatmap) |
| 6 | Drop Id, encode labels, StandardScaler |
| 7 | Stratified 80/20 train-test split |
| 8 | Train LR, SVM, Random Forest, KNN + 5-fold CV |
| 9 | Test accuracy, confusion matrices, classification reports |
| 10 | Model comparison, best model selection, feature importances |
| 11 | Printed + saved explanation of all results |

## Models Trained
| Model | Key settings |
|-------|-------------|
| Logistic Regression | `solver=lbfgs`, `max_iter=1000` |
| SVM | `kernel=rbf`, `C=1.0`, `gamma=scale` |
| Random Forest | `n_estimators=200` |
| KNN | `k=5`, Euclidean distance |
