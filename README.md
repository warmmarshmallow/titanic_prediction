# Titanic Survival Prediction | Kaggle Competition

This project is my solution to Kaggle's **Titanic: Machine Learning from Disaster** competition.

**Competition:** https://www.kaggle.com/competitions/titanic

## Overview

The goal of this competition is to build a machine learning model that predicts whether a passenger survived the sinking of the RMS Titanic. Using passenger information such as age, sex, ticket class, fare, family size, and embarkation port, the model learns patterns associated with survival and predicts the survival status of passengers in the test dataset. :contentReference[oaicite:0]{index=0}

## Dataset

The competition provides:

- **train.csv**
  - 891 passengers
  - Passenger information and survival labels
  - Binary target: `Survived` (0 = Did Not Survive, 1 = Survived)

- **test.csv**
  - 418 passengers
  - Same passenger features
  - Survival labels removed for evaluation

The dataset contains demographic, socioeconomic, and travel-related information for Titanic passengers. :contentReference[oaicite:1]{index=1}

## Project Pipeline

The workflow for this project consists of:

1. Exploratory Data Analysis (EDA)
2. Data Cleaning
3. Missing Value Imputation
4. Feature Engineering
5. Categorical Feature Encoding
6. Feature Scaling
7. Model Training
8. Prediction and Kaggle Submission

## Feature Engineering

Some of the engineered features used in this project include:

- Family Size
- Is Alone
- One-Hot Encoding of Categorical Variables
- Numerical Feature Standardization
- Missing Value Imputation

## Techniques Used

- Python
- Pandas
- NumPy
- Scikit-learn
- PyTorch
- Feature Engineering
- Binary Classification

## Evaluation Metric

Submissions are evaluated using **Classification Accuracy**, which measures the percentage of passengers whose survival status is predicted correctly.

\[
\text{Accuracy}=\frac{\text{Number of Correct Predictions}}{\text{Total Number of Predictions}}
\]

Higher scores indicate better predictive performance. :contentReference[oaicite:2]{index=2}

## Learning Objectives

Through this project I practiced:

- Data preprocessing
- Cross-validation
- Feature engineering
- Categorical variable encoding
- Binary classification
- Model evaluation
- Logistic Regression
- End-to-end machine learning workflow for structured datasets

## Result

**Best Kaggle Public Leaderboard Score:** **0.77272 (77.272% Accuracy)**

## Future Improvements

Potential improvements include:

- More advanced feature engineering
- Hyperparameter optimization
- Cross-validation
- Ensemble learning
- Random Forests
- Gradient Boosting (XGBoost, LightGBM, CatBoost)
- Neural network architectures
