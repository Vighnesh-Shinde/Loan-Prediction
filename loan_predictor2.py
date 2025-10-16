import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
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
    X, y, test_size=0.2, random_state=42, stratify=y)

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
print("\nClassification Report:\n", classification_report(y_test, y_pred))
# Example user input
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
for col in num_cols:
    input_df[col].fillna(data[col].median(), inplace=True)
for col in cat_cols:
    input_df[col].fillna(data[col].mode(), inplace=True)
for col in label_enc_cols[:-1]:  # skip Loan_Status
    input_df[col] = le_dict[col].transform(input_df[col])
input_df['TotalIncome'] = input_df['ApplicantIncome'] + input_df['CoapplicantIncome']
input_df['Income_Loan_Ratio'] = input_df['TotalIncome'] / input_df['LoanAmount']
input_df['Income_Loan_Ratio'].replace([np.inf, -np.inf], np.nan, inplace=True)
input_df['Income_Loan_Ratio'].fillna(data['Income_Loan_Ratio'].median(), inplace=True)
input_X = input_df[X.columns]

# Predict and show result
pred = rf_clf.predict(input_X)
pred_label = le_dict['Loan_Status'].inverse_transform([pred])
if pred_label == 'Y':
    print("Loan Status: Approved")
else:
    print("Loan Status: Rejected")

