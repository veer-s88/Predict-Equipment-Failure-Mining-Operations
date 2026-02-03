### Predictive Maintenance: Equipment Failure Prediction

This project implements a comprehensive machine learning pipeline to predict machine failures using sensor data. It covers the entire lifecycle from data cleaning and exploratory analysis to advanced feature engineering and hyperparameter tuning of high-performance models.

#### Project Overview
The primary goal is to identify equipment failure before it occurs, allowing for proactive maintenance. The notebook addresses the significant challenge of class imbalance (only ~3.4% failure rate) and focuses on maximizing the F1-score and PR-AUC to ensure a balance between precision and recall.

#### Dataset Summary
- **Source File**: `Dataset.csv`
- **Observations**: 10,000 rows
- **Initial Features**: 14 columns including `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, and `Tool wear [min]`.
- **Target Variable**: `Machine failure` (Binary: 0 or 1).
- **Data Quality**: Minor missing values in temperature and torque columns were handled; no duplicate rows were found.

#### Feature Engineering
The notebook expands the initial feature set from 14 to 34 columns to capture complex physical relationships between sensors. Key engineered features include:
- **Thermal Dynamics**: `temp_diff` (Process - Air temp) and `temp_ratio`.
- **Operational Strain**: `power_load` (Torque × Rotational Speed) and `torque_per_wear`.
- **Efficiency & Intensity**: `torque_efficiency`, `power_density`, and `operational_intensity`.
- **Health Indicators**: `remaining_life_ratio` and `wear_torque_interaction`.
- **Statistical Normalization**: Z-scores for all primary sensor readings to assist linear models.

#### Modeling & Performance
The pipeline evaluates three primary algorithms, with a focus on handling the minority class.

##### 1. XGBoost (Top Performer)
- **Handling Imbalance**: Utilized `scale_pos_weight`.
- **Tuned Hyperparameters**: `max_depth: 6`, `n_estimators: 400`, `learning_rate: 0.1`.
- **Results**:
  - **F1-Score**: 0.824
  - **Precision/Recall**: 0.824 / 0.824
  - **ROC-AUC**: 0.977
  - **PR-AUC**: 0.884
  - **CV F1-Score**: ~0.8325

##### 2. Random Forest
- **Handling Imbalance**: Utilized `class_weight="balanced"`.
- **Key Features**: `Rotational speed [rpm]`, `torque_efficiency`, and `power_load` were identified as the most influential predictors.

##### 3. Logistic Regression
- **Role**: Served as a baseline model.
- **Observation**: High recall (~91%) but low precision (~21%), making it a conservative model that flags many false positives to ensure no failures are missed.

#### Key Insights
- **Feature Importance**: Engineered features like `torque_efficiency` and `power_load` consistently ranked higher in importance than raw sensor data, validating the domain-driven feature engineering approach.
- **Leakage Prevention**: The model strictly excludes failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) during training to ensure the model predicts failure based on sensor trends rather than post-failure labels.

#### Requirements
- **Environment**: Python 3.8.8
- **Libraries**: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`

#### How to Use
1. Ensure `Dataset.csv` is in the same directory as the notebook.
2. Run the EDA cells to visualize sensor distributions and correlations.
3. Execute the feature engineering steps to generate the expanded dataset.
4. Run the model training cells to evaluate the Random Forest and XGBoost classifiers.
5. Use the final section to perform Grid Search and optimize XGBoost parameters for the highest F1-score.