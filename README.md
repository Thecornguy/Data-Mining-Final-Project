# Heart Disease Data Mining Framework (Java / Weka)

IT160IU (Data Mining) final project built with **Java 17**, **Weka 3.8.6**, and **SMOTE 1.0.3**, managed via Maven (`pom.xml` + Maven Wrapper).

---

## Quick Start

The pre-built executable JAR is located at `target/heart-disease-mining-1.0.0.jar` (after building with Maven):

```sh
./run.sh heart_disease.csv output
# Equivalent cross-platform command (Windows/macOS/Linux):
java -jar target/heart-disease-mining-1.0.0.jar heart_disease.csv output
```

The pipeline runs three configurations using **stratified 10-fold cross-validation (`seed = 1`)**, fitting all learned preprocessing and class balancing strictly inside each training fold, and then retrains final models on all training rows:
1. `NAIVEBAYES` — Naive Bayes with fold-local `ReplaceMissingValues`
2. `RANDOMFOREST` — Random Forest (100 trees, `seed = 1`) with fold-local `ReplaceMissingValues`
3. `RANDOMFOREST_SELECTED_BALANCED` — Random Forest with fold-local `ReplaceMissingValues`, `InfoGainAttributeEval` + `Ranker` (up to 11 predictors), and `TrainingResample` (`biasToUniformClass = 1.0`)

To rebuild the JAR and run all 8 JUnit tests:

```sh
./mvnw clean package
# Windows:
mvnw.cmd clean package
```

---

## Custom Train / Test Files

```sh
./run.sh "/path/to/train.csv" "/path/to/output" "/path/to/test.csv"
# Custom target column name (use '-' if no separate test file is provided):
./run.sh train.arff output test.arff label
./run.sh train.arff output - label
```

- Relative paths are resolved from the current working directory.
- Default target column: `Heart Disease Status` (must be nominal with at least 2 classes and at least 10 labeled rows per class for 10-fold stratified CV).
- Independent test files are aligned to the training schema by column name and nominal value names; exact overlapping rows between train and test are rejected.

---

## Outputs & Project Structure

- `output/training.arff`: Dataset after deterministic duplicate/missing-label removal; predictor missingness is preserved for fold-local imputation.
- `output/analysis.txt`: Raw and cleaned dataset statistics and class distribution.
- `output/comparison.csv`: Summary table comparing accuracy, weighted precision/recall/F1, weighted ROC AUC, balanced accuracy, macro F1, and build/prediction times.
- `output/*_evaluation.txt`: Detailed 10-fold CV confusion matrices, per-class metrics, and runtime logs.
- `output/*.model`: Serialized `ModelBundle` binaries containing the trained classifier, fitted preprocessing pipeline, and original header schema.
- `output/apriori.txt`: 50 association rules mined using Weka `Apriori` (`Discretize` with 5 bins, min confidence `0.6`, lower-bound min support `0.05`, final support `0.20`).
- `report/main.tex` & `report/report.pdf`: Complete IT160IU English project report (with figures in `report/figures/`).

Note: `?` in Weka text output or `NaN` in `comparison.csv` indicates an undefined metric (for example, precision when a classifier predicts 0 instances for a class).

---

## Predicting with Saved Models

```sh
java -cp target/heart-disease-mining-1.0.0.jar project.Predict \
  output/RANDOMFOREST_SELECTED_BALANCED.model input.arff output/predictions.csv
```

Keep the target column in the input schema (use `?` in ARFF for unknown labels).

---

## Descriptive Cleaning, ARFF Conversion & Apriori

```sh
# Descriptive cleaned export (not used as CV input):
java -cp target/heart-disease-mining-1.0.0.jar project.Main heart_disease.csv output/cleaned

# Convert CSV to ARFF without altering values:
java -cp target/heart-disease-mining-1.0.0.jar project.CSVtoARFF heart_disease.csv output/raw.arff

# Run Apriori association rule mining:
java -cp target/heart-disease-mining-1.0.0.jar project.MainAppriori heart_disease.csv > output/apriori.txt
```

---

## Summary of Verified Results (`heart_disease.csv`)

- **Dataset:** 10,000 rows, 21 attributes (20 predictors + target `Heart Disease Status`: `No = 8,000` [80%], `Yes = 2,000` [20%]), 499 missing predictor cells (<1% per column), 0 missing labels, 0 exact duplicates.
- **Classification (10-fold CV, `seed = 1`):**
  - `NAIVEBAYES`: 80.00% accuracy, 0.000 `Yes` recall, 50.00% balanced accuracy, 0.4444 macro F1, 0.4928 weighted ROC AUC (predicts all instances as `No`).
  - `RANDOMFOREST`: 80.00% accuracy, 0.000 `Yes` recall, 50.00% balanced accuracy, 0.4444 macro F1, 0.5053 weighted ROC AUC (predicts all instances as `No`).
  - `RANDOMFOREST_SELECTED_BALANCED`: 62.12% accuracy, 30.3% `Yes` recall (606/2,000 detected), 50.19% balanced accuracy, 0.4949 macro F1, 0.5042 weighted ROC AUC.
- **Apriori:** Top rules conclude `Heart Disease Status=No` with confidence ~0.80–0.81 and lift ~1.00–1.02, reflecting the 80% majority-class prevalence rather than strong predictive causality.

---

## References

- [Weka Java API Guide](https://waikato.github.io/weka-wiki/use_weka_in_your_java_code/)
- [Weka FilteredClassifier](https://weka.sourceforge.io/doc.stable/weka/classifiers/meta/FilteredClassifier.html)
- [Weka Apriori](https://weka.sourceforge.io/doc.stable/weka/associations/Apriori.html)
