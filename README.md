# Iris Flower Classification

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E)
![CodeAlpha Internship Task 1](https://img.shields.io/badge/CodeAlpha-Task%201-4255A4)

Built for **Task 1 of the CodeAlpha internship**, this project compares four supervised classifiers for identifying iris species from sepal and petal measurements. The objectives are to understand which measurements distinguish species, compare models on the same split, and inspect where their predictions go wrong.

**Result at a glance.** The RBF support vector machine led this run with **29 of 30 test predictions correct (96.67%)** and **96.67% mean cross-validation accuracy**. The evaluation uses full-dataset scaling and test-set model selection, which limit how confidently these scores can be generalized.

[Dataset](#dataset) · [Workflow](#machine-learning-pipeline) · [Results](#model-performance) · [Limitations](#limitations-and-next-steps) · [Run locally](#run-locally)

## Problem statement

Given four measurements from one flower, predict whether it is *Iris setosa*, *Iris versicolor*, or *Iris virginica*. This is a three-class, single-label classification problem. The main challenge in this dataset is distinguishing versicolor from virginica where their measurements overlap.

## Dataset

The bundled [Iris.csv](Iris.csv) has 150 rows and six columns, with 50 flowers per species and zero missing values. The model uses the four numerical measurements below.

| Column | Role | Description | Observed range |
| --- | --- | --- | --- |
| `Id` | Identifier | Sequential row ID, excluded from training | 1–150 |
| `SepalLengthCm` | Feature | Sepal length in centimeters | 4.3–7.9 cm |
| `SepalWidthCm` | Feature | Sepal width in centimeters | 2.0–4.4 cm |
| `PetalLengthCm` | Feature | Petal length in centimeters | 1.0–6.9 cm |
| `PetalWidthCm` | Feature | Petal width in centimeters | 0.1–2.5 cm |
| `Species` | Target | One species label per flower | `Iris-setosa`, `Iris-versicolor`, `Iris-virginica` |

## Exploratory data analysis

The script checks class counts and missing values, summarizes each feature by species, and plots univariate distributions and pairwise relationships.

- **Petal size separates setosa.** Setosa's petal lengths span 1.0–1.9 cm, while the other two species start at 3.0 cm. Sepal measurements show more overlap.
- **Versicolor and virginica overlap on both petal measurements.** Every test error across the four models occurs between these two species.
- **Petal length and width are strongly correlated.** Their Pearson correlation is approximately 0.963 across all 150 flowers.

![Pair plot of four measurements colored by species, showing the distinct setosa cluster and overlap between the other two species](outputs/05_pair_plot.png)

<details>
<summary>Additional exploratory plots</summary>

![Class distribution with 50 samples per species](outputs/01_class_distribution.png)

![Histograms and kernel density curves for each measurement by species](outputs/02_feature_distributions.png)

![Box plots comparing the spread of each measurement across species](outputs/03_box_plots.png)

![Pearson correlation heatmap for the four measurements](outputs/04_correlation_heatmap.png)

![Violin plots of sepal and petal measurements by species](outputs/06_violin_plots.png)

</details>

## Machine learning pipeline

The diagram follows the order in [codealpha_irisflower.py](codealpha_irisflower.py), including the scaling step before the split.

```mermaid
flowchart TD
    A["Load Iris.csv"] --> B["Check missing values and explore the data"]
    B --> C["Drop Id and encode species labels"]
    C --> D["Fit StandardScaler on all 150 rows"]
    D --> E["Stratified 80/20 split"]
    E --> F["Training set: 120 rows"]
    E --> G["Test set: 30 rows"]
    F --> H["Five-fold stratified CV for each classifier"]
    H --> I["Refit each classifier on all 120 training rows"]
    I --> J["Predict and score on the test set"]
    G --> J
    H --> K["Rank by test accuracy plus mean CV accuracy"]
    J --> K
    K --> L["Save plots and results summary"]
```

### Preprocessing and scaling

1. Check for missing values. The script has a numeric median-imputation branch, which the bundled dataset skips because all values are present.
2. Remove `Id` and encode the target with `LabelEncoder` (`Iris-setosa` → 0, `Iris-versicolor` → 1, `Iris-virginica` → 2).
3. Standardize the four predictors with `StandardScaler`, centering and scaling each using the mean and standard deviation of all 150 rows. The common scale puts measurements on a comparable footing for Euclidean KNN, the RBF kernel, and regularized Logistic Regression. The script supplies the same scaled features to Random Forest.

### Model configurations

| Model | Approach | Settings explicitly passed in the script |
| --- | --- | --- |
| Logistic Regression | Linear classification baseline | `solver="lbfgs"`, `max_iter=1000`, `random_state=42` |
| Support Vector Machine (SVM) | Nonlinear classifier using a radial basis function kernel | `kernel="rbf"`, `C=1.0`, `gamma="scale"`, `probability=True`, `random_state=42` |
| Random Forest | Ensemble of decision trees | `n_estimators=200`, `max_depth=None`, `min_samples_split=2`, `random_state=42`, `n_jobs=-1` |
| K-Nearest Neighbors (KNN) | Uniform vote among the five closest training samples | `n_neighbors=5`, `metric="minkowski"`, `p=2` (Euclidean), `weights="uniform"` |

### Training, cross-validation, and testing

- **Split.** A stratified 80/20 split with seed `42` gives 120 training rows (40 per class) and 30 test rows (10 per class).
- **Cross-validation.** Each fixed configuration is scored by accuracy on the same shuffled five-fold `StratifiedKFold` split of the training partition, also seeded with `42`. Each fold fits on 96 rows and validates on 24.
- **Testing.** Each classifier is refit on all 120 training rows. The script predicts labels for the same 30 test rows and prints a classification report with per-class precision, recall, F1 and support, plus macro and weighted averages.
- **Selection.** The script ranks the four models by the sum of test accuracy and mean CV accuracy, using both values rounded to two decimal places.

## Model performance

Test metrics describe the 30-row test set. Accuracy is the fraction of correct predictions. Precision measures how often a predicted label is correct, recall measures how often a true label is recovered, and F1 is their harmonic mean. Macro averages give each species equal weight.

| Model | Test accuracy | Correct | Macro precision | Macro recall | Macro F1 | Mean CV accuracy ± SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 93.33% | 28/30 | 93.33% | 93.33% | 93.33% | 95.83% ± 2.64 pp |
| **SVM (RBF)** | **96.67%** | **29/30** | **96.97%** | **96.67%** | **96.66%** | **96.67% ± 1.67 pp** |
| Random Forest | 90.00% | 27/30 | 90.24% | 90.00% | 89.97% | 95.00% ± 3.12 pp |
| KNN | 93.33% | 28/30 | 94.44% | 93.33% | 93.27% | 95.00% ± 3.12 pp |

Accuracy and CV values come from the [saved results summary](outputs/results_summary.txt). Correct counts and macro metrics are calculated from the [saved confusion matrices](outputs/07_confusion_matrices.png). CV SD is the standard deviation across the five fold accuracies in percentage points (pp).

**SVM led on both accuracy measures** and had the smallest spread across CV folds. It correctly classified all ten setosa and all ten virginica flowers. Its sole error was one versicolor predicted as virginica. The lead over Logistic Regression and KNN amounts to one additional correct test prediction.

![Test accuracy comparison highlighting SVM at 96.7 percent](outputs/09_accuracy_comparison.png)

<details>
<summary>Cross-validation score distributions</summary>

![Distribution of five-fold cross-validation accuracy for each of the four classifiers](outputs/08_cv_score_distribution.png)

</details>

### Confusion matrices

Rows show true labels and columns show predictions. All four models classified all ten setosa correctly. Both KNN and Random Forest classified two virginica samples as versicolor. Random Forest also misclassified one versicolor as virginica.

![Four test confusion matrices showing that all errors were between versicolor and virginica](outputs/07_confusion_matrices.png)

### Random Forest feature importance

Petal length and petal width rank first and second by the forest's mean decrease in impurity, followed by sepal length and sepal width. Error bars show the standard deviation of feature importance across the 200 trees. Since the petal measurements are correlated, the forest can distribute importance between them. The ranking describes how this fitted forest used the features.

![Random Forest impurity-based feature importance, led by petal length and petal width](outputs/10_rf_feature_importance.png)

## Limitations and next steps

| Confirmed limitation | Improvement |
| --- | --- |
| **Preprocessing leakage.** Scaling is fitted before the split, so test rows and CV validation rows contribute to the scaling statistics. The optional median imputation would also use full-dataset statistics if triggered. | Split raw features first. Use a scikit-learn `Pipeline` to fit scaling and any imputation within each fold, then refit the chosen pipeline on the training split. |
| **Repeated measurements across CV folds.** Identical four-feature measurements appear on both the fitting and validation sides in three of the five folds. The 80/20 split has zero exact measurement matches across train and test. | Check whether these rows represent repeated records or different flowers with identical recorded measurements. If they represent repeated records, deduplicate or keep the related rows together when splitting. |
| **Test-set selection bias.** The selection score includes test accuracy, so the reported score for the winner comes from data used to choose it. | Select models and tune hyperparameters using training data only. Evaluate the selected configuration once on an untouched test set, or use nested stratified CV to estimate the performance of the selection procedure. |
| **Small sample and a single split.** Each test prediction changes accuracy by about 3.33 percentage points. Five fold scores summarize variability on this split and give limited evidence of performance on new samples. | Use repeated stratified CV for more evidence of variability and evaluate on independent data if available. |

## Run locally

The setup below uses Git and Python 3.12. The stack is **NumPy and pandas** for data handling, **scikit-learn** for preprocessing, modeling and evaluation, and **Matplotlib and seaborn** for visualization.

Clone the repository and create a virtual environment. If you already have a checkout, start in its root directory.

```sh
git clone https://github.com/Saranyanalluri/codealpha_irisflowerclassification.git
cd codealpha_irisflowerclassification
python -m venv .venv
```

Install the dependencies and run the script on Windows PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip install numpy==2.4.6 pandas==2.3.3 matplotlib==3.11.2 seaborn==0.13.2 scikit-learn==1.7.2
.\.venv\Scripts\python.exe codealpha_irisflower.py
```

On macOS or Linux, use the virtual environment's Python executable.

```sh
.venv/bin/python -m pip install numpy==2.4.6 pandas==2.3.3 matplotlib==3.11.2 seaborn==0.13.2 scikit-learn==1.7.2
.venv/bin/python codealpha_irisflower.py
```

The script reads `Iris.csv` next to the script, prints the evaluation to the terminal, and regenerates the ten PNGs and `results_summary.txt` in [outputs/](outputs/), overwriting files of the same name.

## Repository structure

```text
codealpha_irisflowerclassification/
├── README.md
├── Iris.csv
├── codealpha_irisflower.py
└── outputs/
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
