# AI-Driven-Bankruptcy-Prediction
# Bankruptcy Prediction using Machine Learning

## Project Overview
This project aims to predict corporate bankruptcy using various machine learning models. The dataset consists of financial attributes of companies, and the goal is to classify whether a company is likely to go bankrupt (`class = 1`) or not (`class = 0`). The project involves data preprocessing, feature selection, model training, evaluation, and interpretation.

## Data Source
The data is sourced from multiple ARFF files (1year.arff, 2year.arff, 3year.arff, 4year.arff, 5year.arff) which were concatenated into a single dataset. These files likely contain financial indicators and a target variable indicating bankruptcy status.

## Technologies Used
- Python
- Pandas (for data manipulation)
- NumPy (for numerical operations)
- Matplotlib & Seaborn (for data visualization)
- Scikit-learn (for machine learning models and utilities)
- Imbalanced-learn (for handling imbalanced datasets)
- CatBoost, XGBoost (for gradient boosting models)
- SHAP (for model interpretability)

## Methodology

### 1. Data Loading and Initial Exploration
- Loaded ARFF files and concatenated them into a single Pandas DataFrame.
- Performed initial descriptive statistics and checked for missing values.

### 2. Univariate and Multivariate Analysis
- Conducted univariate analysis using histograms and box plots to understand the distribution of individual features.
- Performed multivariate analysis, including correlation matrices, scatter plots, and grouped box plots, to identify relationships between features and with the target variable.

### 3. Data Processing
- **Missing Value Imputation**: Missing values were handled using `KNNImputer`.
- **Feature Scaling**: Numerical features were scaled using `StandardScaler` to ensure they contribute equally to the models.
- **Outlier Handling**: Outliers were detected using the IQR method and handled using Winsorizing (`np.clip`) to cap values at defined bounds.

### 4. Feature Selection
- **Clustering-Based Feature Selection**: Features were clustered using KMeans. Within each cluster, a Gradient Boosting model was trained, and the top 15 most important features (based on `feature_importances_`) were selected.
- **Permutation Importance Validation**: The selected features were further validated using permutation importance to confirm their relevance to the target variable.

### 5. Class Balancing
- The dataset exhibited class imbalance. Various oversampling techniques were compared:
    - SMOTE
    - SMOTE+Tomek
    - SMOTE+ENN
    - ADASYN
- The comparison results showed that **SMOTE** offered a good balance of performance metrics, and it was chosen for resampling the training data.

### 6. Dimensionality Reduction (PCA)
- Principal Component Analysis (PCA) was applied to the SMOTE-resampled data to reduce dimensionality while retaining 95% of the variance. The resulting principal components were used as features for model training.

### 7. Model Training and Evaluation
Several classification models were trained and evaluated on the PCA-transformed data:
- Random Forest Classifier
- Support Vector Machine (SVM)
- Gradient Boosting Classifier
- XGBoost Classifier
- CatBoost Classifier
- Decision Tree Classifier
- Logistic Regression

Each model was evaluated using:
- Cross-validation with Stratified K-Fold.
- Confusion Matrix to understand classification performance.
- Learning Curves to assess bias-variance trade-off.
- Metrics: Accuracy, Precision, Recall, F1-score, and AUC.

### 8. Model Comparison
A comparison table and line plot were generated to visualize the performance of all trained models across different metrics. The models using PCA features after SMOTE showed significantly improved performance compared to earlier stages.

### 9. Hyperparameter Tuning (Baseline)
- Baseline performance of XGBoost and CatBoost models were established using default hyperparameters.

### 10. Model Interpretation
- **Feature Importance**: Feature importances from the CatBoost model were extracted and visualized to understand which principal components were most influential in the predictions.
- **SHAP (SHapley Additive exPlanations)**: SHAP values were computed to provide detailed insights into how each feature contributed to individual predictions, offering greater transparency.

## Results and Conclusion
Based on the model comparison, the gradient boosting models (XGBoost and CatBoost) generally outperformed other models in terms of accuracy and AUC, especially after data preprocessing, feature selection, and class balancing. CatBoost, in particular, showed strong performance with high accuracy and recall. Model interpretation using SHAP values helped in understanding the model's decisions.

## How to Run the Project (Simplified)
1.  **Clone the Repository**:
    ```bash
    git clone <repository-url>
    cd <repository-name>
    ```
2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
3.  **Run the Jupyter Notebook**:
    Open the `bankruptcy_prediction.ipynb` notebook in a Jupyter environment (e.g., Jupyter Lab, VS Code with Python extension, Google Colab) and run all cells sequentially.
