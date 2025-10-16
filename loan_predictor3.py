import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support
)
import warnings

# Suppress all warnings
warnings.filterwarnings('ignore')

# Load dataset
data = pd.read_csv('loan_data_set.csv')

# Preprocessing
# Fill missing numerical values with median
num_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
for col in num_cols:
    data[col].fillna(data[col].median(), inplace=True)

# Fill missing categorical values with mode
cat_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']
for col in cat_cols:
    data[col].fillna(data[col].mode()[0], inplace=True)

# Feature engineering
data['TotalIncome'] = data['ApplicantIncome'] + data['CoapplicantIncome']
# Income to Loan Amount Ratio (handle division by zero or nulls)
data['Income_Loan_Ratio'] = data['TotalIncome'] / data['LoanAmount']
data['Income_Loan_Ratio'].replace([np.inf, -np.inf], np.nan, inplace=True)
data['Income_Loan_Ratio'].fillna(data['Income_Loan_Ratio'].median(), inplace=True)

# Encode categorical columns
label_enc_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status']
le_dict = {}
for col in label_enc_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    le_dict[col] = le

# Select features and target
X = data.drop(columns=['Loan_ID', 'Loan_Status'])
y = data['Loan_Status']

# Stratified train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Random Forest Classifier with fixed parameters for balanced accuracy and speed
rf_clf = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=4,
    random_state=42,
    n_jobs=-1
)

# Train the model
print("Training Random Forest Model...")
rf_clf.fit(X_train, y_train)
print("Model training complete.")

# Predict on test set
y_pred = rf_clf.predict(X_test)

# Evaluation
print("Accuracy on Test Set:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

# ======== NEW: Save numbers for genuine figures ========
# 1) Cross-validation (5-fold) on full dataset
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
acc_scores = cross_val_score(rf_clf, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
f1_scores = cross_val_score(rf_clf, X, y, cv=cv, scoring='f1', n_jobs=-1)
pd.DataFrame({
    'metric': ['accuracy_mean','accuracy_std','f1_mean','f1_std'],
    'value': [acc_scores.mean(), acc_scores.std(), f1_scores.mean(), f1_scores.std()]
}).to_csv('cv_summary.csv', index=False)

# 2) Test metrics and confusion matrix
prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
acc = accuracy_score(y_test, y_pred)
pd.DataFrame({
    'metric': ['accuracy','precision','recall','f1'],
    'value': [acc, prec, rec, f1]
}).to_csv('test_metrics.csv', index=False)

cm = confusion_matrix(y_test, y_pred)
pd.DataFrame(cm, columns=['Pred_0','Pred_1'], index=['True_0','True_1']).to_csv('confusion_matrix.csv')

# 3) Feature importances
pd.DataFrame({'feature': X.columns, 'importance': rf_clf.feature_importances_}) \
  .sort_values('importance', ascending=False) \
  .to_csv('feature_importances.csv', index=False)

# (Optional) 4) Full classification report
report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
pd.DataFrame(report).to_csv('classification_report.csv')

# ======== Inference demo (fixed) ========
user_input = {
  'Gender': 'Male',
  'Married': 'Yes',
  'Dependents': '1',
  'Education': 'Graduate',
  'Self_Employed': 'No',
  'ApplicantIncome': 600,
  'CoapplicantIncome': 200,
  'LoanAmount': 500000,
  'Loan_Amount_Term': 360,
  'Credit_History': 1,
  'Property_Area': 'Urban'
}

# Preprocess user input
input_df = pd.DataFrame([user_input])

# numeric imputation
for col in num_cols:
    input_df[col].fillna(data[col].median(), inplace=True)

# categorical imputation: use first mode value
for col in cat_cols:
    input_df[col].fillna(data[col].mode()[0], inplace=True)

# label encode using fitted encoders
for col in label_enc_cols[:-1]:  # skip Loan_Status
    input_df[col] = le_dict[col].transform(input_df[col])

# feature engineering identical to train-time
input_df['TotalIncome'] = input_df['ApplicantIncome'] + input_df['CoapplicantIncome']
input_df['Income_Loan_Ratio'] = input_df['TotalIncome'] / input_df['LoanAmount']
input_df['Income_Loan_Ratio'].replace([np.inf, -np.inf], np.nan, inplace=True)
input_df['Income_Loan_Ratio'].fillna(data['Income_Loan_Ratio'].median(), inplace=True)

# align columns
input_X = input_df[X.columns]

# predict and show result (use scalars)
pred = rf_clf.predict(input_X)[0]
pred_label = le_dict['Loan_Status'].inverse_transform([pred])[0]
print("Loan Status:", "Approved" if pred_label == 'Y' else "Rejected")
