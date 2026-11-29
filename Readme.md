# Flipkart Customer Satisfaction (CSAT) Prediction

## Project Overview

Customer satisfaction plays an important role in the success of e-commerce platforms. Understanding customer experiences and predicting satisfaction levels can help businesses improve their services, identify potential issues, and make data-driven decisions.

This project focuses on analyzing Flipkart customer satisfaction data and developing Machine Learning classification models to predict Customer Satisfaction (CSAT) scores ranging from 1 to 5.

The project involves data cleaning, Exploratory Data Analysis (EDA), statistical hypothesis testing, feature engineering, handling class imbalance, model development, hyperparameter optimization, and model evaluation.

The primary objective is to identify patterns in customer interactions and build a classification model that can predict customer satisfaction levels based on available customer, order, product, and support-related information.

---

## Project Objectives

- Analyze customer satisfaction patterns and understand the distribution of CSAT scores.
- Perform data cleaning and preprocessing to prepare the dataset for Machine Learning.
- Conduct Exploratory Data Analysis to identify trends, patterns, and relationships.
- Perform statistical hypothesis testing to investigate relationships between selected variables and customer satisfaction.
- Handle class imbalance using SMOTE.
- Develop and compare multiple Machine Learning classification models.
- Optimize model hyperparameters using GridSearchCV.
- Identify important features influencing customer satisfaction predictions.
- Derive meaningful business insights and recommendations.

---

## Dataset Description

The dataset contains customer interaction and order-related information from Flipkart, along with the corresponding Customer Satisfaction (CSAT) Score.

**Dataset dimensions:**
- Number of records: 85,907
- Number of original columns: 20
- Target variable: `CSAT Score`
- Classification type: Multiclass Classification

### Target Variable Distribution

The target variable, `CSAT Score`, contains five classes ranging from 1 to 5.

| CSAT Score | Number of Records |
|---|---:|
| 1 | 11,230 |
| 2 | 1,283 |
| 3 | 2,558 |
| 4 | 11,219 |
| 5 | 59,617 |

**Key Observation:** The dataset is highly imbalanced, with CSAT score 5 representing approximately 69.4% of the observations. Classes 2 and 3 have significantly fewer records than the other classes.

This imbalance was an important consideration during model development and evaluation.

---

## Technologies and Libraries Used

| Category | Tools and Libraries |
|---|---|
| Programming Language | Python |
| Development Environment | Google Colab / Jupyter Notebook |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Statistical Analysis | SciPy |
| Machine Learning | Scikit-learn |
| Imbalance Handling | Imbalanced-learn (SMOTE) |
| Model Optimization | GridSearchCV |

---

## Project Workflow

### 1. Data Loading and Understanding

- Loaded the dataset using Pandas.
- Examined dataset dimensions, column names, and data types.
- Analyzed missing values and duplicate records.
- Checked the distribution of the target variable.

### 2. Data Cleaning and Preprocessing

Performed the following preprocessing operations:

- Handled missing values in categorical and numerical columns.
- Replaced missing categorical values with `Unknown` where appropriate.
- Handled missing customer remarks using `No Remark`.
- Removed duplicate records.
- Converted date and time columns into appropriate datetime formats.
- Created response-time-related features.
- Removed irrelevant identifiers and unnecessary columns.
- Retained `Item_price` despite its high percentage of missing values and applied median imputation.
- Applied appropriate categorical encoding.
- Scaled numerical features using StandardScaler.
- Applied logarithmic transformation to skewed numerical features.

The original dataset was preserved, and preprocessing was performed on a working copy.

### 3. Exploratory Data Analysis (EDA)

Performed Exploratory Data Analysis to understand customer satisfaction patterns and relationships between different variables.

The analysis included:

- CSAT score distribution.
- Customer satisfaction across different channels.
- Customer satisfaction across product categories and subcategories.
- Relationship between response time and customer satisfaction.
- Distribution of item prices.
- Customer tenure analysis.
- Analysis of numerical and categorical variables.

Visualizations were created using Matplotlib and Seaborn to identify patterns and trends.

### 4. Statistical Hypothesis Testing

Conducted statistical tests to investigate relationships between selected variables and customer satisfaction.

The following tests were performed:

| Analysis | Statistical Test | Result |
|---|---|---|
| CSAT Score across different channels | One-Way ANOVA | p-value ≈ 2.319 × 10⁻⁴³ |
| Response Time and CSAT Score | Spearman Correlation | ρ ≈ -0.1851 |
| CSAT Score across customer tenure groups | One-Way ANOVA | p-value ≈ 3.72 × 10⁻⁴² |

**Key Findings:**

- Customer satisfaction scores differed significantly across communication channels.
- Response time showed a weak negative correlation with CSAT scores.
- Customer tenure groups showed statistically significant differences in their CSAT score distributions.

These findings helped provide additional statistical insights into customer satisfaction patterns.

### 5. Feature Engineering and Selection

Performed feature engineering to improve the quality of the input variables.

Key operations included:

- Creating response-time features from datetime information.
- Applying logarithmic transformations to skewed numerical variables.
- Removing redundant and irrelevant columns.
- Encoding categorical variables.
- Scaling numerical features.
- Examining feature correlations and constant features.

The final modeling dataset contained 104 features.

No dimensionality reduction was performed because the feature set was retained for model development.

### 6. Train-Test Split

The dataset was divided into training and testing sets using an 80:20 split.

| Dataset | Records |
|---|---:|
| Training Set | 68,725 |
| Testing Set | 17,182 |

Stratified sampling was used to preserve the original CSAT class distribution in both sets.

The test dataset was kept separate and was not used for SMOTE or model training.

### 7. Handling Class Imbalance using SMOTE

Since the target variable was highly imbalanced, the Synthetic Minority Over-sampling Technique (SMOTE) was applied to the training dataset.

SMOTE generates synthetic samples for minority classes to improve their representation during model training.

**Before SMOTE:**
- Training records: 68,725

**After SMOTE:**
- Total training records: 238,465
- Each of the five CSAT classes contained 47,693 samples.

SMOTE was applied only to the training dataset, while the original test dataset remained unchanged.

---

## Machine Learning Models

Three classification algorithms were implemented and evaluated.

### 1. Logistic Regression

Logistic Regression was implemented as the first classification model to establish a baseline for multiclass CSAT prediction.

GridSearchCV was used to optimize the regularization parameter `C`.

**Best hyperparameter:**
- C = 1

### 2. Decision Tree Classifier

A Decision Tree Classifier was implemented to capture nonlinear relationships and decision patterns in the dataset.

Hyperparameter tuning was performed using GridSearchCV.

**Best hyperparameters:**
- `max_depth = 20`
- `min_samples_leaf = 2`

### 3. Random Forest Classifier

Random Forest was implemented as an ensemble learning algorithm that combines multiple Decision Trees to improve prediction performance.

Hyperparameter optimization was performed using GridSearchCV.

**Best hyperparameters:**
- `n_estimators = 150`
- `max_depth = 20`

Random Forest achieved the best overall test performance among the three evaluated models and was selected as the final prediction model.

---

## Model Evaluation

The models were evaluated using the following classification metrics:

- **Accuracy:** Measures the proportion of correctly classified observations.
- **Precision:** Measures how many predicted class labels were correct.
- **Recall:** Measures how effectively the model identifies actual observations belonging to each class.
- **F1 Score:** Represents the harmonic mean of precision and recall.
- **Macro F1 Score:** Calculates the average F1 score across all classes, giving equal importance to each class.

### Model Performance Comparison

The following table presents the test-set evaluation results.

| Evaluation Metric | Logistic Regression | Decision Tree | Random Forest (Tuned) |
|---|---:|---:|---:|
| Accuracy | 31.10% | 49.27% | **53.63%** |
| Weighted Precision | **58.81%** | 54.76% | 56.45% |
| Weighted Recall | 31.10% | 49.27% | **53.63%** |
| Weighted F1 Score | 38.53% | 51.68% | **54.93%** |
| Macro F1 Score | 19.94% | 23.00%* | **24.50%** |

*Decision Tree Macro F1 is an approximate value from the model comparison.*

### Final Model Selection: Random Forest Classifier

The Tuned Random Forest Classifier was selected as the final model because it achieved:

- Highest test accuracy among the three models: 53.63%.
- Highest weighted F1 score: 54.93%.
- Highest Macro F1 score: 24.50%.

Although Logistic Regression achieved slightly higher weighted precision, Random Forest demonstrated better overall test performance.

### Model Limitations

Despite being the best-performing model among the three evaluated algorithms, Random Forest still faces challenges in predicting minority CSAT categories.

Its test classification report showed:

| CSAT Score | Precision | Recall | F1 Score |
|---|---:|---:|---:|
| 1 | 0.26 | 0.32 | 0.29 |
| 2 | 0.03 | 0.05 | 0.04 |
| 3 | 0.04 | 0.06 | 0.05 |
| 4 | 0.14 | 0.14 | 0.15 |
| 5 | 0.74 | 0.68 | 0.71 |

The model performs considerably better on CSAT score 5 but struggles to identify classes 2 and 3.

This indicates that class imbalance and overlapping customer patterns remain challenges even after applying SMOTE.

---

## Model Explainability and Feature Importance

The built-in feature importance functionality of the Random Forest Classifier was selected for model explainability.

Feature importance helps identify which input variables contribute most to the model's predictions.

The analysis can help understand the relative predictive contribution of customer, order, product, and support-related features.

These insights can support business decisions related to customer service, order handling, and customer experience improvements.

Feature importance indicates predictive contribution and should not be interpreted as proof of causation.

---

## Key Business Insights

Based on the EDA and statistical analysis:

1. CSAT score 5 represents the majority of customer satisfaction observations.
2. Customer satisfaction distributions vary across communication channels.
3. Response time has a weak negative relationship with CSAT scores.
4. Customer tenure groups exhibit statistically significant differences in CSAT score distributions.
5. The classification models demonstrate that predicting minority satisfaction categories is more challenging than predicting the majority category.

### Potential Business Recommendations

- Improve customer support response times.
- Monitor customer interactions across different communication channels.
- Identify recurring issues affecting dissatisfied customers.
- Improve complaint resolution and order-handling processes.
- Monitor customer satisfaction across different tenure groups.
- Use predictive insights as decision-support information for customer experience improvement.

---

## Project Conclusion

This project involved an end-to-end Machine Learning workflow for Flipkart Customer Satisfaction Prediction, covering data preprocessing, exploratory analysis, statistical hypothesis testing, feature engineering, class imbalance handling, model development, and evaluation.

Three classification algorithms were implemented and compared: Logistic Regression, Decision Tree, and Random Forest.

Among these models, the Tuned Random Forest Classifier achieved the best overall performance on the unseen test dataset, with an accuracy of 53.63% and a weighted F1 score of 54.93%.

However, its low Macro F1 score of 24.50% highlights the difficulty of predicting minority CSAT categories, particularly scores 2 and 3.

Overall, the project demonstrates how Machine Learning and statistical analysis can be used to understand customer satisfaction patterns and support data-driven business decisions.

Further improvements in feature engineering, minority-class prediction, and cross-validation methodology could help improve the model's generalization and predictive performance.

---

## Repository Structure

```text
Flipkart-Customer-Satisfaction-Prediction/
│
├── Flipkart_Customer_Satisfaction.ipynb
└── README.md
```

---

## How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/your-username/your-repository-name.git
```

2. Navigate to the project directory:

```bash
cd Flipkart-Customer-Satisfaction-Prediction
```

3. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn imbalanced-learn
```

4. Open the Jupyter Notebook or upload it to Google Colab.

5. Update the dataset path if required.

6. Execute the notebook cells sequentially to reproduce the analysis and model development workflow.

---

## Skills Demonstrated

- Python Programming
- Data Cleaning and Preprocessing
- Exploratory Data Analysis (EDA)
- Data Visualization
- Statistical Hypothesis Testing
- Feature Engineering
- Handling Imbalanced Datasets
- SMOTE
- Multiclass Classification
- Logistic Regression
- Decision Tree
- Random Forest
- Cross-Validation
- GridSearchCV
- Model Evaluation
- Feature Importance
- Business Insight Generation

---

---

*If you find this project useful, feel free to explore the repository and share your feedback.*
