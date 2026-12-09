
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 1: Load Dataset
data = pd.read_csv("data/diabetes.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", data.shape)

# Step 2: Dataset Information
print("\nFirst 5 Rows:")
print(data.head())

print("\nMissing Values:")
print(data.isnull().sum())

print("\nDuplicate Rows:")
print(data.duplicated().sum())

# Step 3: Handle Invalid Zero Values
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

for column in zero_columns:
    data[column] = data[column].replace(0, np.nan)
    data[column] = data[column].fillna(data[column].median())

print("\nMissing Values After Preprocessing:")
print(data.isnull().sum())

# Step 4: Separate Features and Target
X = data.drop("Outcome", axis=1)
y = data["Outcome"]
# Step 4: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# Step 5: Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel Training Completed!")

# Step 6: Prediction
y_pred = model.predict(X_test)

# Step 7: Model Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Step 8: Save Model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/disease_model.pkl")

print("\nModel Saved Successfully!")

# Step 9: Sample Prediction
sample = X_test.iloc[[0]]
prediction = model.predict(sample)

print("\nSample Prediction:")
if prediction[0] == 1:
    print("Diabetes Prediction: Positive")
else:
    print("Diabetes Prediction: Negative")
