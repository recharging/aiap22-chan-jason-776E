# Task2.py
# Phishing Detection Machine Learning Pipeline

## Overview

This project implements a machine learning pipeline for the detection of phishing attempts, utilizing several algorithms including Logistic Regression, Random Forest, Support Vector Machine, XGBoost, and Neural Networks. The primary objective is to accurately identify and classify phishing activities based on feature data within the dataset.

## Algorithms Used

### 1. Logistic Regression
- **Description:** Logistic Regression is a linear model utilized for binary classification tasks. It effectively interprets the relationship between dependent and independent variables.
- **Context of Use:** Ideal for datasets exhibiting linear separability among classes.

### 2. Random Forest
- **Description:** Random Forest is an ensemble learning method that constructs multiple decision trees and aggregates their results to enhance predictive accuracy and mitigate overfitting.
- **Context of Use:** Effective for complex datasets, accommodating both categorical and numerical data, and robust against noise.

### 3. Support Vector Machine (SVM)
- **Description:** SVM is effective for high-dimensional spaces and is particularly suited for scenarios where the number of features exceeds the number of observations.
- **Context of Use:** Appropriate for datasets with distinct class boundaries or when identifying outliers in the data is necessary.

### 4. XGBoost
- **Description:** XGBoost is an optimized gradient boosting framework known for its efficiency and high performance in processing structured data.
- **Context of Use:** Exemplary for large datasets and competitive machine learning applications, as it provides superior handling of complex patterns.

### 5. Neural Network
- **Description:** Neural Networks are designed to model complex non-linear relationships between features, leveraging multiple layers of processing.
- **Context of Use:** Suitable for scenarios involving extensive feature sets, allowing for the identification of intricate data patterns.

## Metrics for Evaluation

The evaluation of model performance utilizes the following metrics:

### 1. F1 Score
- **Definition:** The F1 score represents the harmonic mean of precision and recall. It is a balanced metric that focuses on the trade-off between the two.
- **Significance:** Particularly useful in contexts where class imbalances are present, ensuring a comprehensive evaluation of model performance.

### 2. Accuracy
- **Definition:** Accuracy measures the proportion of correctly predicted instances relative to the total instances.
- **Significance:** A straightforward metric, though it may not sufficiently reflect model performance in imbalanced datasets.

### 3. Precision
- **Definition:** Precision quantifies the ratio of true positives to the sum of true positives and false positives.
- **Significance:** Indicates the correctness of positive predictions, which is critical in scenarios where false positives carry significant consequences.

### 4. Recall
- **Definition:** Recall measures the ratio of true positives to the sum of true positives and false negatives.
- **Significance:** Highlights the model's capacity to identify all relevant cases, which is essential for detecting phishing effectively.

## Data Processing Steps

1. **Database Connection:** Establish a connection to the SQLite database housing the phishing dataset.
2. **Data Sanitization:** Clean the dataset by managing negative values, converting categorical variables to categorical types, and addressing any missing data.
3. **Feature Encoding:** Transform categorical features into numeric formats suitable for machine learning algorithms.
4. **Feature Scaling:** Normalize numerical features to optimize model performance.
5. **Data Splitting:** Partition the dataset into training and testing subsets for model evaluation.

## Visualization

The pipeline includes visual components to display model performance metrics and feature importances.

### Neural Network Training and Validation Visualization

- **Description:** The training and validation accuracy and loss for the Neural Network model are visualized to provide insights into the model's learning process.
- **Significance:** Monitoring these metrics allows for the detection of overfitting or underfitting, guiding adjustments to hyperparameters and model architecture. The ability to visualize performance across epochs aids in understanding model convergence and stability, ultimately enhancing the efficacy of the model training process.
- **Observations for this dataset:** Validation loss creeps up which indicates a chance of overfitting. The model's performance on unseen data is degrading. While the model may not have overfit significantly yet, it suggests that learning is not improving anymore.

![alt text](<NN Epoch Plot.png>)

### Random Forest Feature Importance Plot
- **Description:** The feature importance plot for the Random Forest model visually represents which features have the most significant impact on the model's predictions.
- **Significance:** Understanding feature importance aids in feature selection and may reveal underlying trends in the data that are crucial for effective classification. This plot helps stakeholders make informed decisions about which features to focus on in future iterations of the model and offers insights into the model's behavior and decision-making process.
- **Observations for this dataset:** While Random Forest may not be the highest f1 rated model, the marginal difference in f1 score from SVM may make its list of feature importance relevant. Here we see that LineOfCode, LargestLineLength and DomainAgeMonths have the highest correlation to correctly labelling phishing websites. 
![alt text](<Feature Importance Plot.png>)

## Conclusion

This phishing detection machine learning pipeline is designed to provide a robust framework for accurately identifying phishing attempts. The selection of algorithms and evaluation metrics is strategically aligned with the characteristics of the dataset, facilitating effective classification. The outcome is aimed at delivering actionable insights while maintaining a high standard of accuracy and relevance in the detection process. Here we observe that the chosen models have good accuracy > 0.75 and f1 scores > 0.85. There is good potential for the more flexible neural network to accept more varied datasets.
![alt text](<Model Eval Plot.png>)

### Machine specific logs:
Logs when running the ML Pipeline in the specific conda environment defined by requirements.txt
![alt text](<Machine Logs.png>)