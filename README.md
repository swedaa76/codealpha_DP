
# Diabetes Prediction Using Machine Learning

## Project Description
This project predicts diabetes using patient medical data and a Machine Learning algorithm.

## Dataset
Pima Indians Diabetes Dataset.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

## Machine Learning Algorithm
Random Forest Classifier.

## Project Workflow
1. Load the diabetes dataset.
2. Check missing and duplicate values.
3. Separate features and target.
4. Split the dataset into training and testing data.
5. Train the Random Forest model.
6. Evaluate model performance.
7. Save the trained model.
8. Perform sample prediction.

## Model Evaluation
Accuracy, Precision, Recall, F1-score and Confusion Matrix.
## Model Results

Algorithm: Random Forest Classifier

Accuracy: 77.92%

Precision (Diabetes): 0.73
Recall (Diabetes): 0.59
F1-Score (Diabetes): 0.65

Data preprocessing:
- Replaced invalid zero values with median values.
- Checked missing values.
- Checked duplicate records.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

## Disclaimer
This is an educational machine learning project. It is not intended for medical diagnosis.
