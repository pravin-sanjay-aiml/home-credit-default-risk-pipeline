
# Home Credit Default Risk - Multi-Table Pipeline

An end-to-end Machine Learning pipeline built for the **Home Credit Default Risk** Kaggle competition. The project handles complex relational database structures, extensive feature engineering across multiple auxiliary tables, and robust model validation using LightGBM.

---

##  Project Overview
- **Problem Statement**: Predict how capable each applicant is of repaying a loan (Binary Classification).
- **Dataset Scale**: ~307,500 applicants, ~8% default rate, spanning **7 relational tables** with over 300+ raw columns before feature engineering.
- **Evaluation Metric**: Out-of-Fold (OOF) **ROC-AUC**.

---

##  7-Phase Architecture & Pipeline Structure

The project is structured into 7 sequential Jupyter notebooks to handle memory efficiency, relational data joins, and robust cross-validation:

1. **`01_Data_Loading_and_Preparation.ipynb`**: Dataset understanding, target distribution analysis (~8% imbalance), and missing value auditing.
2. **`02_Multi_Table_Data_Integration.ipynb`**: Initial chunk-based loading and aggregation of bureau records.
3. **`03_Baseline_Model_Training_and_Evaluation.ipynb`**: Initial LightGBM baseline model setup and validation.
4. **`04_Stratified_5Fold_Cross_Validation.ipynb`**: Implementation of Stratified 5-Fold Cross-Validation to ensure robust generalization.
5. **`05_Test_Prediction_and_Submission_Generation.ipynb`**: Test set feature alignment and baseline submission generation.
6. **`06_Advanced_Multi_Table_Integration.ipynb`**: Comprehensive feature engineering and integration across secondary tables (`previous_application`, `POS_CASH_balance`, `installments_payments`, `credit_card_balance`), creating the final master training dataset (`307511, 147`).
7. **`07_Cross_Validation_and_Final_Submission.ipynb`**: Final model training with 5-fold CV, early stopping, and exporting the final `submission.csv` for the leaderboard.

---

##  Key Results & Performance
- **Model**: LightGBM Classifier with custom hyperparameters (`learning_rate=0.03`, `num_leaves=31`, `subsample=0.8`).
- **Cross-Validation Score**: Achieved an overall Out-of-Fold (OOF) **ROC-AUC Score of 0.7590**.
- **Deliverable**: Fully generated `submission.csv` ready for Kaggle submission.

---

##  Tech Stack & Libraries
- **Language**: Python
- **Data Manipulation**: Pandas, NumPy
- **Modeling**: LightGBM, Scikit-Learn
- **Validation**: Stratified K-Fold, Early Stopping

---

##  How to Run
1. Clone the repository and place the Kaggle dataset CSV files (`application_train.csv`, `application_test.csv`, `bureau.csv`, etc.) in the root directory.
2. Run the Jupyter notebooks sequentially from **Phase 1 to Phase 7**.
3. The final `submission.csv` file will be generated automatically in your working directory.
