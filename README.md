# Student Performance Prediction

## Project Overview
A Machine Learning classification project that predicts student performance based on study habits, attendance, previous grades, sleep hours, and other student-related features.

## Objective
The goal is to predict the student's result:
- `0`: Unsuccessful
- `1`: Successful

*The meaning of these labels depends on the dataset's original encoding.*

## Dataset
The dataset contains student information, including:

- Hours Studied
- Attendance
- Previous Grades
- Sleep Hours
- Study Method
- Internet Access
- Parent Education
- Gender

**Target:** `Result`

## Tools & Libraries
- Python
- Pandas
- Scikit-learn
- Joblib

## Project Workflow
1. Data Collection
2. Data Inspection
3. Train-Test Split
4. Data Preprocessing
   - StandardScaler for numerical features
   - OneHotEncoder for categorical features
5. Model Comparison
6. Cross Validation
7. Hyperparameter Tuning using RandomizedSearchCV
8. Model Evaluation
9. Model Saving and Loading
10. Prediction on New Student Data

## Models Compared
- K-Nearest Neighbors (KNN)
- Random Forest
- Support Vector Machine (SVM)
- Logistic Regression
- Decision Tree

## Final Model
Logistic Regression with `class_weight="balanced"`.

## Evaluation Results
Results on the held-out test set:

| Metric | Score |
|---|---:|
| Accuracy | 63% |
| F1-score (Class 0) | 55% |
| F1-score (Class 1) | 68% |
| Macro F1-score | 62% |
| Weighted F1-score | 64% |

Cross-validation F1-score: **75.17%**

These results show that the model identifies the two classes with different levels of performance. Further improvements may be possible.

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the Python file:

```bash
python student_performance.py
```

## Model Saving
The trained model is saved using Joblib:

```python
joblib.dump(randomized.best_estimator_, "FINAL PROJECT.pkl")
```

It can be loaded later:

```python
loaded_model = joblib.load("FINAL PROJECT.pkl")
```

## Future Improvements
- Improve model performance.
- Test additional classification algorithms.
- Explore more evaluation metrics.
- Build a simple user interface for predictions.

---
**Project:** Student Performance Prediction  
**Field:** Machine Learning  
**Language:** Python