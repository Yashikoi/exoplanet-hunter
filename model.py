import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE

train = pd.read_csv("exoTrain.csv")  # reads the training dataset from a CSV file named "exoTrain.csv" and stores it in a DataFrame called 'train'. This dataset contains information about stars, including their flux values over time and whether they have planets (labels). The DataFrame allows for easy manipulation and analysis of the data, which is essential for preprocessing and training machine learning models.
test = pd.read_csv("exoTest.csv")  # reads the test dataset from a CSV file named "exoTest.csv" and stores it in a DataFrame called 'test'. This dataset is used to evaluate the performance of the machine learning model after it has been trained on the training dataset. Similar to the training dataset, it contains information about stars, including their flux values over time and their corresponding labels indicating the presence or absence of planets. The test DataFrame allows for easy manipulation and analysis of the data during the evaluation phase of the machine learning workflow.

X_train = train.iloc[:, 1:].values
y_train = train['LABEL'].values

X_test = test.iloc[:, 1:].values
y_test = test['LABEL'].values

scaler = StandardScaler()  # transforms the data such that the distribution of each feature has a mean of 0 and a standard deviation of 1. This is important for many machine learning algorithms that are sensitive to the scale of the input features, as it can improve convergence and performance. By applying StandardScaler, we ensure that all features contribute equally to the model training process, preventing any single feature from dominating due to its scale.
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

print("After SMOTE:", X_train.shape)

model = RandomForestClassifier(
    n_estimators=300, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

probs = model.predict_proba(X_test)[:, 1]
predictions = (probs >= 0.3).astype(int) + 1


print(classification_report(y_test, predictions, zero_division=0))
