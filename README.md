# Customer Churn Prediction Using Machine Learning

## Project Overview

This project focuses on predicting customer churn using machine learning techniques. The main objective is to identify customers who are likely to stop using a company's services.

Two machine learning models, **XGBoost Classifier** and **Multilayer Perceptron (MLP)**, were developed and compared using hyperparameter optimization (HPO).

The project covers data preprocessing, exploratory data analysis (EDA), model development, hyperparameter tuning, and performance evaluation.

## Dataset Description

The Customer Churn Dataset contains **64,374 customer records** and 12 columns.

### Customer Churn Dataset
![Customer Churn Dataset](./images/Summary%20of%20Customer%20Churn%20Dataset.png)


The dataset includes the following variables:

- CustomerID
- Age
- Gender
- Tenure
- Usage Frequency
- Support Calls
- Payment Delay
- Subscription Type
- Contract Length
- Total Spend
- Last Interaction
- Churn (Target Variable)

**Target Variable:**
- `0` – Retained customers
- `1` – Churned customers
  
### Customer Churn Distribution
![Customer Churn Distribution](./images/Customer%20Churn%20Distribution.png)

The dataset contains 33,881 retained customers and 30,493 churned customers, with no missing values.

## Project Workflow

1. Data Loading and Exploration
2. Exploratory Data Analysis (EDA)
3. Data Preprocessing
4. Feature Scaling and Encoding
5. Stratified Train-Test Split (80:20)
6. Machine Learning Model Development
7. Hyperparameter Optimization
8. Model Evaluation and Comparison

## Data Preprocessing

The following preprocessing techniques were applied:

- Removed the CustomerID column because it provides no predictive information.
- Separated the target variable (Churn) from the input features.
- Standardized seven numerical features using StandardScaler.
- Applied One-Hot Encoding to three categorical features using ColumnTransformer.
- Expanded the feature representation from 10 to 15 columns.
- Performed an 80:20 stratified train-test split.

**Training samples:** 51,499

**Testing samples:** 12,875

## Machine Learning Models

### 1. XGBoost Classifier

A baseline XGBoost classifier was developed, followed by hyperparameter optimization using RandomizedSearchCV.

**Optimization configuration:**
- 20 candidate parameter combinations.
- 5-fold cross-validation.
- F1-score as the optimization metric.

**Best hyperparameters:**
- n_estimators = 100
- max_depth = 5
- learning_rate = 0.2
- subsample = 1.0
- colsample_bytree = 0.9

The best configuration achieved a cross-validated F1-score of 0.9999.

### XGBoost Confusion Matrix
![XGBoost Confusion Matrix](./images/xgboost%20confusion%20matrix.png)

### 2. Multilayer Perceptron (MLP)

A feed-forward neural network was developed using TensorFlow/Keras.

**Model architecture:**
- 15 input features.
- Two hidden layers with ReLU activation.
- Dropout regularization.
- Sigmoid output layer.
- Adam optimizer.
- Binary cross-entropy loss.
- Early stopping.

Hyperparameter optimization was conducted using 12 combinations.

**Best hyperparameters:**
- Hidden layer 1: 128 units
- Hidden layer 2: 16 units
- Dropout rate: 0.2
- Learning rate: 0.003
- Batch size: 128

The best configuration achieved a validation F1-score of 0.9921.

### MLP Confusion Matrix
![MLP Confusion Matrix](./images/mlp%20confusion%20matrix.png)

## Model Performance Comparison

The final models were evaluated using the held-out test dataset.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| XGBoost | 0.9997 | 0.9998 | 0.9995 | 0.9997 |
| MLP | 0.9929 | 0.9899 | 0.9952 | 0.9952 |

### Key Findings

- XGBoost achieved the highest accuracy of 99.97%.
- XGBoost achieved an F1-score of 99.97%.
- MLP also demonstrated strong predictive performance.
- XGBoost outperformed MLP across all four test evaluation metrics.

**Best Performing Model: XGBoost Classifier**

## Technologies and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- TensorFlow
- Keras
- Keras Tuner


## Conclusion

This project demonstrates a complete machine learning pipeline for customer churn prediction, including data preprocessing, exploratory data analysis, hyperparameter optimization, model training, and evaluation.

Both models achieved excellent predictive performance. However, XGBoost outperformed the MLP model across all evaluation metrics.

Based on the experimental results, XGBoost was identified as the preferred model due to its superior predictive performance and training-time efficiency.

## Author

**Buddhi Dhananjana**

Data Science Undergraduate | Aspiring Data Analyst

GitHub: [@buddhi20010406](https://github.com/buddhi20010406)
