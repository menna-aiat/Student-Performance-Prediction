import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import  LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import(
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import joblib







#Data Collection
df = pd.read_csv("student_performance_encoding_scaling.csv")
df.head()
print(df.shape)
df.info()
print(df.isnull().sum())
print(df.duplicated().sum())




#Train_Test_Split
X = df[["Hours_Studied", "Attendance", "Previous_Grades",
        "Sleep_Hours", "Study_Method", "Internet_Access",
        "Parent_Education", "Gender"
         	]]

y = df["Result"]

X_train,X_test,y_train, y_test = train_test_split(X,
                                                  y,
                                                  test_size = 0.2,
                                                  random_state =42,
                                                  stratify=y
                                                  )
numerical_Features = ["Hours_Studied", "Attendance",
                      "Previous_Grades", "Sleep_Hours"]
categorical_Features = ["Internet_Access", "Parent_Education",
                        "Gender","Study_Method"]





#Data Cleaning
'''scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train[numerical_Features])
X_test_scaled = scaler.transform(X_test[numerical_Features])

encoder = OneHotEncoder(sparse_output=False)
X_train_encoded = encoder.fit_transform(X_train[categorical_Features])
X_test_encoded = encoder.transform(X_test[categorical_Features])'''



#Model Comparison
scaled_preprocessor = ColumnTransformer([
    ("numerical", StandardScaler(), numerical_Features),
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_Features)
])

tree_processor = ColumnTransformer([
    ("categorical", OneHotEncoder(handle_unknown="ignore"),
     categorical_Features),
    ("numerical","passthrough",numerical_Features)
])


models = {
    "KNN":Pipeline([
        ("preprocessor",scaled_preprocessor),
        ("model",KNeighborsClassifier(n_neighbors=5))
    ]),
    "Random Forest":Pipeline([
        ("preprocessor",tree_processor),
        ("model",RandomForestClassifier(random_state=42))
    ]),
    "SVM":Pipeline([
        ("preprocessor",scaled_preprocessor),
        ("model",SVC())
    ]),
    "Logistic Regression":Pipeline([
        ("preprocessor",scaled_preprocessor),
        ("model",LogisticRegression())
    ]),
    "Dicision Tree":Pipeline([
        ("preprocessor",tree_processor),
        ("model",DecisionTreeClassifier(random_state=42))
    ])

}


for name,model in models.items():

  score = cross_val_score(model,
                          X_train,
                          y_train,
                          cv=5,
                          scoring ="f1")

  print(name,"score: ",score)
  print("mean: ",score.mean())




#Pipeline
pipe = Pipeline([
    ("preprocessing",scaled_preprocessor),
    ("model",LogisticRegression(max_iter=2000,
                                class_weight="balanced"))
])



#4 HyperParameters
params ={"model__C":[0.01, 0.1, 1, 10, 100],
         "model__solver": ["liblinear", "lbfgs"],
         }


randomized = RandomizedSearchCV(
    pipe,
    params,
    n_iter=15,
    cv=5,
    scoring="f1",
    random_state=42
)




#Model Training
randomized.fit(X_train,y_train)
print("best model : ", randomized.best_estimator_)
print("best Parameters:", randomized.best_params_)
print("best CV F1 Score:", randomized.best_score_)

#Prediction

pred = randomized.predict(X_test)
print("pred: ",pred,"\n")



#Evalution
acc = accuracy_score(y_test,pred)
print("accuracy: ",acc,"\n")
print("Classification Report: ",classification_report(y_test, pred))
print("Confusion Matrix: ",confusion_matrix(y_test, pred))




#Saving
joblib.dump(randomized.best_estimator_,"FINAL PROJECT.pkl")


#loeding
loaded_model = joblib.load("FINAL PROJECT.pkl")


new_student= pd.DataFrame([{

    "Hours_Studied": 7,
    "Attendance": 90,
    "Previous_Grades": 85,
    "Sleep_Hours": 8,
    "Study_Method": "Online",
    "Internet_Access": "Yes",
    "Parent_Education": "Doctor",
    "Gender": "Female"

}])


prediction = loaded_model.predict(new_student)
print(prediction)
