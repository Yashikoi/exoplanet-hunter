from sklearn.preprocessing import StandardScaler
import pandas as pd
# Exploratoy Data Analysis (EDA) is the process of analyzing and summarizing a dataset to understand its main characteristics, often using visual methods. It helps in identifying patterns, spotting anomalies, testing hypotheses, and checking assumptions with the help of summary statistics and graphical representations. EDA is a crucial step in the data analysis process as it allows us to gain insights into the data before applying any machine learning models or statistical techniques.
train = pd.read_csv("exoTrain.csv")
test = pd.read_csv("exoTest.csv")

print("Missing values in train:", train.isnull().sum().sum())
print("Missing values in test:", test.isnull().sum().sum())
print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("Max value in train:", train.iloc[:, 1:].max().max())
print("Min value in train:", train.iloc[:, 1:].min().min())
print("Max value in test:", test.iloc[:, 1:].max().max())
# iloc here is used to select all columns except the first one (which is the 'LABEL' column) to get the flux values over time for all stars in the train and test datasets. We then use the max() and min() functions to find the maximum and minimum flux values across all these columns, which can help us understand the range of flux values in the datasets.
print("Min value in test:", test.iloc[:, 1:].min().min())

# x is the input features (flux values) and y is the target variable (labels). We use iloc to select all columns except the first one (which is the 'LABEL' column) to get the flux values over time for all stars in the train dataset. The resulting DataFrame is then converted to a NumPy array using the .values attribute, which is stored in the variable X_train. This array will be used as input features for training machine learning models.
X_train = train.iloc[:, 1:].values
# y is the output variable (labels) that we want to predict. We select the 'LABEL' column from the train DataFrame, which contains the labels for each star (1 for stars without planets and 2 for stars with planets). The resulting Series is then converted to a NumPy array using the .values attribute, which is stored in the variable y_train. This array will be used as the target variable for training machine learning models.
y_train = train['LABEL'].values
# given x predict y, we do the same for the test dataset to prepare the input features (X_test) and target variable (y_test) for evaluating the performance of machine learning models on unseen data.
X_test = test.iloc[:, 1:].values
y_test = test['LABEL'].values

scaler = StandardScaler()  # StandardScaler is a preprocessing technique that standardizes the features by removing the mean and scaling to unit variance. It transforms the data such that the distribution of each feature has a mean of 0 and a standard deviation of 1. This is important for many machine learning algorithms that are sensitive to the scale of the input features, as it can improve convergence and performance. By applying StandardScaler, we ensure that all features contribute equally to the model training process, preventing any single feature from dominating due to its scale.
X_train = scaler.fit_transform(X_train)  # The fit_transform() method of the StandardScaler is used to first compute the mean and standard deviation of the training data (fit) and then apply the transformation to standardize the training data (transform). This ensures that the training data is scaled appropriately for machine learning models. It is important to fit the scaler on the training data only, as it should not have access to the test data during this process to avoid data leakage and ensure that the model generalizes well to unseen data.
X_test = scaler.transform(X_test)  # The transform() method of the StandardScaler is used to apply the same scaling transformation to the test data that was computed from the training data. This ensures that the test data is standardized in the same way as the training data, allowing for consistent feature scaling when evaluating the performance of machine learning models on the test set. It is crucial to use the same scaler fitted on the training data to avoid data leakage and ensure that the model's performance is evaluated accurately on unseen data.

print("Done. X_train shape:", X_train.shape)
