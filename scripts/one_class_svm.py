import joblib
from sklearn.svm import OneClassSVM
import pandas as pd
from feature_extraction import extract_features

data = pd.read_csv("datasets/urls.csv")
X = data["url"].apply(extract_features).tolist()

model = OneClassSVM(nu=0.1, kernel="rbf")
model.fit(X)

joblib.dump(model, "models/one_class_svm.pkl")
print("One-Class SVM trained and saved!")
