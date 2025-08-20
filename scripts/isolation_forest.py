import joblib
from sklearn.ensemble import IsolationForest
import pandas as pd
from feature_extraction import extract_features

# Load dataset (Assuming `urls.csv` contains URL data)
data = pd.read_csv("datasets/urls.csv")
X = data["url"].apply(extract_features).tolist()

# Train Isolation Forest
model = IsolationForest(contamination=0.1, random_state=42)
model.fit(X)

# Save model
joblib.dump(model, "models/isolation_forest.pkl")
print("Isolation Forest trained and saved!")
