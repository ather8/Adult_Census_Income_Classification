# Adult Census Income Prediction

This project aims to predict whether an individual's income exceeds $50K based on various demographic and employment-related features from the Adult Census dataset.

The notebook covers the complete machine learning pipeline, including data loading, cleaning, exploratory data analysis, feature engineering, model training, and evaluation.

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Feature Engineering](#feature-engineering)
- [Model Training](#model-training)
- [Model Comparison](#model-comparison)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [Usage](#usage)

## Project Overview

The goal is to build and compare machine learning models (RandomForest Classifier and XGBoost Classifier) to classify individuals into two income categories: `<=50K` and `>50K`. The project focuses on robust preprocessing, feature engineering, and model evaluation with an emphasis on identifying high-income individuals (class `>50K`).

## Dataset

The dataset used is the Adult Census Income dataset, obtained from KaggleHub (`uciml/adult-census-income`). It contains 14 features and a target variable (`income`).

### Data Preprocessing Steps:
- Handling missing values (represented as `?`) by replacing them with the mode of their respective columns.
- Mapping the target variable `income` to numerical values (`0` for `<=50K` and `1` for `>50K`).
- Dropping the `fnlwgt` feature due to its low correlation with the target.

## Feature Engineering

Several custom feature engineering steps were performed to enhance model performance:
- **Capital Net:** Combined `capital_gain` and `capital_loss` into a new feature `capital_net` and binned it into `Minor` and `Major` categories.
- **Age Binning:** Categorized `age` into `Young`, `Adult`, and `Old` groups.
- **Hours Per Week Binning:** Categorized `hours_per_week_raw` into `Lesser Hours`, `Normal Hours`, and `Extra Hours`.
- **Race Grouping:** Combined all non-White races into an `Other` category.
- **Education Grouping:** Grouped lower education levels into a `School` category.
- **Native Country Grouping:** Combined all non-United States countries into an `Other` category.

## Model Training

Two classification models were trained and evaluated:
1.  **RandomForest Classifier**
2.  **XGBoost Classifier**

Both models were trained within an `ImbPipeline` that includes:
- Custom feature engineering (`FunctionTransformer`)
- Preprocessing (`ColumnTransformer` for one-hot encoding and custom binarization for specific categorical features)
- SMOTE for handling class imbalance (sampling strategy = 0.4)
- The respective classifier (`RandomForestClassifier` or `xgb.XGBClassifier`)

Hyperparameter tuning was performed using `GridSearchCV` with `StratifiedKFold` cross-validation.

## Model Comparison

| Model        | Best CV AUC | Test AUC | Test F1 Macro | Test F1 Micro |
|--------------|-------------|----------|---------------|---------------|
| RandomForest | 0.8973      | 0.8904   | 0.7743        | 0.8422        |
| XGBoost      | 0.6388      | 0.8927   | 0.7799        | 0.8446        |

**Class 1 (income >50K) Metrics (95% Confidence Interval):**

| Model        | Precision (Mean, CI)      | Recall (Mean, CI)         | F1 (Mean, CI)             |
|--------------|---------------------------|---------------------------|---------------------------|
| RandomForest | 0.696 (0.672-0.719)       | 0.610 (0.586-0.634)       | 0.650 (0.631-0.669)       |
| XGBoost      | 0.696 (0.673-0.721)       | 0.627 (0.604-0.650)       | 0.660 (0.640-0.680)       |

### Key Findings:
- Both models performed similarly in terms of overall accuracy and ROC AUC.
- **XGBoost showed slightly better performance in terms of `class_1` recall (0.627) compared to RandomForest (0.610).**

### Feature Importance (Top 10):
- `marital_status_Married-civ-spouse`
- `relationship_Husband`
- `capital_net`
- `education_School`
- `relationship_Own-child`
- `occupation_Exec-managerial`
- `occupation_Other-service`
- `age_Old`
- `education_Bachelors`
- `age_Young`

## Conclusion

Given the primary business metric of identifying high-income individuals (class `>50K`), **XGBoost is marginally preferred due to its slightly higher `class_1` recall (0.627).** Further improvements could involve more advanced feature engineering, trying other ensemble methods, or optimizing the SMOTE strategy.

**Rollout Recommendation:**
- Establish a minimum acceptable `class_1` recall threshold (e.g., >0.75) before production deployment.
- Use model gating: if a candidate model meets `class_1` recall + F1 thresholds, proceed to A/B rollout; otherwise, continue tuning.

## Installation

To run this notebook, you will need the following Python libraries. You can install them using pip:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost kagglehub
```

## Usage

1.  Clone the repository:
    ```bash
    git clone <https://github.com/ather8/Adult_Census_Income_Classification.git>
    cd <Adult_Census_Income_Classification>
    ```
2.  Open the Jupyter notebook (`census_income_prediction.ipynb`) in your preferred environment.
3.  Run all cells to replicate the analysis and model training.
