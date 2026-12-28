# HR Metrics & Predictive Analytics – Employee Attrition Prediction

## Project Overview

This project focuses on applying Machine Learning techniques to Human Resource (HR) analytics to predict employee attrition. Employee attrition is a major concern for organizations because employee turnover can affect productivity, recruitment expenses, workforce planning, and organizational performance.

The main objective of this project is to develop and evaluate predictive models that can identify employees who may be at risk of leaving an organization based on available HR metrics.

The project uses a cleaned HR dataset containing 250 employee records and 14 attributes. Three Machine Learning algorithms are implemented and compared: Logistic Regression, Decision Tree, and Random Forest.

## Project Objectives

- Apply predictive analytics to an HR-related business problem.
- Prepare and preprocess employee data for Machine Learning.
- Identify relevant features associated with employee attrition.
- Train and compare multiple classification algorithms.
- Evaluate models using appropriate performance metrics.
- Apply class balancing to address the imbalanced target variable.
- Experiment with different probability thresholds.
- Save the final trained model and document the complete workflow.

## Dataset Description

**Dataset Name:** `HR_Cleaned_Dataset.csv`

**Dataset Size:** 250 records × 14 columns.

The dataset contains the following attributes:

- Employee_ID
- Employee_Name
- Age
- Gender
- Department
- Job_Role
- Monthly_Salary_INR
- Joining_Date
- Years_of_Experience
- Performance_Rating
- Training_Hours_Last_Year
- Projects_Completed
- Overtime_Hours_Monthly
- Attrition

### Target Variable Distribution

| Attrition Status | Employee Count | Percentage |
|---|---:|---:|
| No | 202 | 80.8% |
| Yes | 48 | 19.2% |
| **Total** | **250** | **100%** |

The target variable is imbalanced, with fewer employees belonging to the attrition category.

## Data Preprocessing

The following preprocessing operations were performed:

1. Removed employee identifiers and names from the predictive features.
2. Converted Joining_Date into datetime format.
3. Extracted Joining_Month and Joining_Year.
4. Handled missing numerical values using median imputation.
5. Handled missing categorical values using mode imputation.
6. Applied one-hot encoding to Gender, Department, and Job_Role.
7. Encoded the target variable as No = 0 and Yes = 1.
8. Separated independent features and the target variable.

After preprocessing, the dataset contained 250 records and 34 predictive features with no remaining missing feature values.

## Train-Test Split

The dataset was divided into training and testing subsets using an 80:20 ratio.

- Training records: 200
- Testing records: 50
- Random state: 42
- Stratified splitting was used to maintain the target distribution.

## Machine Learning Algorithms

Three classification algorithms were implemented:

### 1. Logistic Regression
Used as a baseline classification algorithm to estimate the probability of employee attrition. Feature scaling was applied using StandardScaler.

### 2. Decision Tree Classifier
Used to identify patterns and relationships between employee-related features and attrition through tree-based classification.

### 3. Random Forest Classifier
An ensemble learning algorithm using 100 decision trees to generate classification predictions.

## Model Evaluation

The models were evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- ROC Curve

### Original Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.72 | 0.167 | 0.10 | 0.125 | 0.328 |
| Decision Tree | 0.68 | 0.200 | 0.20 | 0.200 | 0.500 |
| Random Forest | 0.80 | 0.000 | 0.00 | 0.000 | 0.366 |

Although Random Forest achieved the highest accuracy, it failed to identify any employees who actually left. Therefore, accuracy alone was not considered sufficient for selecting the best model.

## Class Balancing

To address class imbalance, the models were retrained using:

`class_weight='balanced'`

### Balanced Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.46 | 0.130 | 0.30 | 0.182 | 0.340 |
| Decision Tree | 0.66 | 0.182 | 0.20 | 0.190 | 0.488 |
| Random Forest | 0.80 | 0.000 | 0.00 | 0.000 | 0.266 |

Class balancing improved Logistic Regression recall from 0.10 to 0.30. However, the improvement was not consistent across all algorithms.

## Probability Threshold Comparison

Different probability thresholds (0.2, 0.3, 0.4, and 0.5) were tested using the balanced models.

The best tested configuration was:

- **Selected Model:** Balanced Logistic Regression
- **Selected Threshold:** 0.4
- **Precision:** 0.154
- **Recall:** 0.40
- **F1-Score:** 0.222

This configuration identified 4 out of 10 employees who actually left in the test dataset.

The selected model provides the best F1-score among the tested configurations. However, its precision and overall predictive performance remain limited.

## Model Visualizations

The project includes:

- Confusion matrices for all three original models.
- ROC curves for model comparison.
- Threshold comparison results.

These visualizations help understand classification performance, false predictions, and the ability of models to identify attrition cases.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning algorithms and evaluation |
| Google Colab | Development and execution environment |
| Joblib | Saving trained model artifacts |

## Project Folder Structure

```text
Week_4_HR_Predictive_Analytics/
│
├── README.md
│
├── Dataset/
│   └── HR_Cleaned_Dataset.csv
│
├── Notebook/
│   └── HR_Week_4_Predictive_Analytics.ipynb
│
├── Models/
│   ├── HR_Attrition_Model.pkl
│   └── HR_Attrition_Scaler.pkl
│
├── Results/
│   ├── Original_Model_Evaluation.csv
│   ├── Balanced_Model_Evaluation.csv
│   ├── Threshold_Comparison.csv
│   └── HR_Model_Evaluation_Visualizations.png
│
└── Report/
    └── Week_4_HR_Metrics_Predictive_Analytics_Report.docx
```

## Final Deliverables

- Complete Jupyter Notebook containing preprocessing, model training, and evaluation.
- Cleaned HR dataset.
- Three model evaluation result files.
- Saved Logistic Regression model and StandardScaler.
- Confusion matrix and ROC curve visualizations.
- Detailed project report.

## Limitations and Future Scope

The dataset contains only 250 records, and the testing subset contains just 10 employees who left. Consequently, the evaluation results may vary considerably with a different data split.

The selected model has limited precision and recall and should be treated as an experimental prototype rather than a production-ready HR prediction system.

Future improvements may include:

- Using a larger and more representative HR dataset.
- Applying stratified cross-validation.
- Performing hyperparameter tuning.
- Improving feature selection and preprocessing pipelines.
- Evaluating fairness across employee groups.
- Testing additional classification algorithms.

## Conclusion

This project demonstrates an end-to-end Machine Learning workflow for employee attrition prediction using HR metrics. It covers data preprocessing, feature engineering, model training, performance evaluation, class balancing, threshold adjustment, and model saving.

Balanced Logistic Regression with a threshold of 0.4 was selected as the best-performing tested configuration based on recall and F1-score. The project provides practical experience in applying predictive analytics to HR problems and demonstrates how Machine Learning can support data-driven workforce analysis.

**Project Category:** Data Analytics | Machine Learning | HR Analytics | Predictive Analytics

**Task:** Week 4 – HR Metrics & Predictive Analytics
