# ML Experiments

A collection of hands-on machine learning experiments built with Python and scikit-learn. Most of the work uses the **Wisconsin Breast Cancer dataset** (569 samples, 30 numeric features) and walks through the full ML workflow: data cleaning, preprocessing, feature selection, model comparison, ensembles, hyperparameter tuning and evaluation. One experiment covers regression on retail sales data.

## Experiments

| # | Notebook | Topic | Dataset |
|---|---|---|---|
| 1 | `MLEXP1_final.ipynb` | Logistic Regression: Z-score outlier removal, scaling, ROC-AUC | Breast cancer |
| 2 | `shifa_ml_2_WithoutZscore2.ipynb` | Linear Regression: feature engineering (cyclical week/month features), R², MAE, MAPE | Walmart weekly sales (6,435 rows) |
| 3 | `Shifa_MLEXP3final.ipynb` | Feature Selection (SelectKBest, ANOVA F-test) with Logistic Regression and SVM | Breast cancer |
| 4 | `SHIFA_MLEXP4_updated-v3.ipynb` | Feature Selection, Ensemble Learning and Hyperparameter Tuning | Breast cancer |
| 5 | `Exp5_KMeans_WBCD.ipynb` | K-Means clustering: elbow method, t-SNE visualisation | Breast cancer |
| 6 | `Exp6_PCA_KNN_WBCD.ipynb` | PCA dimensionality reduction with KNN | Breast cancer |

The repo also includes `WBCD_prognosis (2).csv` (the breast cancer data) and `Breast_Cancer_ML_Paper.docx` (a write-up of the breast cancer experiments).

## Key Results

**Experiment 1: Logistic Regression**
- Test accuracy 97.8%, ROC-AUC 0.999, average cross-validation accuracy 97.1%
- 118 outlier rows removed with Z-scores (569 → 451)

**Experiment 2: Linear Regression (sales forecasting)**
- Test R² 0.933 (cross-validated mean R² 0.934), MAPE 9.8%, MAE about $90.7K
- Model error is about 93% lower than a predict-the-mean baseline

**Experiment 3: Feature Selection**
- Test accuracy of 96.7% to 97.8% across Logistic Regression and SVM on selected features
- Cross-validated accuracy about 97% to 98%

**Experiment 4: Feature Selection, Ensembles and Tuning**
- Compared 5 base models (Logistic Regression, SVM, KNN, Random Forest, XGBoost) before and after feature selection (SelectKBest and Information Gain)
- Built ensembles (Bagging, Boosting, Hard Voting, Soft Voting, Stacking) and tuned models with Grid Search
- Best model: **tuned SVM, 98.91% test accuracy**, 97.59% CV accuracy, 0.997 ROC-AUC
- Several models reached 98.91% on the test set; cross-validation was used to separate them

**Experiment 5: K-Means**
- Elbow method suggests **k = 3** (inertia 187.03); cluster sizes 361 / 113 / 95
- Clusters visualised in 2D with t-SNE

**Experiment 6: PCA + KNN**
- PCA reduced **30 features to 11 components** with the same test accuracy (95.6%) as KNN on all features
- CV accuracy 97.2% (10-fold) and ROC-AUC 0.996 with PCA

## Workflow Used

1. Load the data and check for missing, zero and duplicate values
2. Impute missing values and label-encode the target
3. Check outliers with boxplots and remove them with Z-scores (threshold 2.5 in Experiment 4)
4. Scale the features (StandardScaler / MinMaxScaler)
5. Run an 80:20 train-test split
6. Train, cross-validate and evaluate models: accuracy, precision, recall, F1, ROC-AUC, confusion matrix
7. Compare results across runs

## Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, SciPy, Matplotlib, Seaborn, Jupyter / Google Colab

## How to Run

```bash
git clone https://github.com/shifa-mk/ML_EXPERIMENTS.git
cd ML_EXPERIMENTS
pip install pandas numpy scikit-learn xgboost scipy matplotlib seaborn jupyter
jupyter notebook
```

Open any notebook and run the cells in order. Some notebooks were written in Google Colab and load data from Google Drive. If you run them locally, change the file path to `WBCD_prognosis (2).csv` in the data loading cell.

## Notes

- The test sets are small (about 90 to 115 samples), so one extra correct prediction changes accuracy by roughly 1%. Cross-validation scores are a more reliable guide when comparing models.
- Experiment 2 expects the Walmart sales CSV, which is not included in this repo.

## Author

**Shifa Mohammad Khurshid**
[GitHub](https://github.com/shifa-mk) | shifamk.xc@gmail.com
