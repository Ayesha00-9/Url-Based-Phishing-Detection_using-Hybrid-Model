import joblib
from sklearn.cluster import KMeans
import pandas as pd
from feature_extraction import extract_features

data = pd.read_csv("datasets/urls.csv")
X = data["url"].apply(extract_features).tolist()

model = KMeans(n_clusters=2, random_state=42)
model.fit(X)

joblib.dump(model, "models/k_means.pkl")
print("K-Means trained and saved!")
