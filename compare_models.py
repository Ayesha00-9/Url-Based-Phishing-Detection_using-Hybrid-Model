import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import joblib

# Load test dataset (using datasets/manual_url.csv)
test_data = pd.read_csv("datasets/manual_url.csv")  # Updated to match your dataset location
true_labels = test_data['label'].values  # Ensure 'label' column exists with 0 (normal) and 1 (phishing)

# Load trained models
iso_forest = joblib.load("models/isolation_forest.pkl")
oc_svm = joblib.load("models/one_class_svm.pkl")
MODEL_PATH = "models/phishing_bert"
tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
bert_model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bert_model.to(device)
bert_model.eval()

# Feature extraction function (same as in train_all_models.py)
def safe_extract(url):
    try:
        from feature_extraction import extract_features
        return extract_features(url)
    except Exception as e:
        print(f"⚠️ Feature extraction error for {url}: {e}")
        return np.zeros(100)  # Adjust based on expected feature vector length

# Extract features for test data
X_test = np.array([safe_extract(url) for url in test_data["url"]], dtype=np.float32)
X_test = (X_test - X_test.min()) / (X_test.max() - X_test.min() + 1e-8)

# Convert to tensor for BERT
inputs = tokenizer(list(test_data["url"]), return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)

# Predictions
# Isolation Forest: -1 (outlier/phishing), 1 (normal)
iso_pred = iso_forest.predict(X_test)
iso_pred = (iso_pred == -1).astype(int)  # Convert to 0 (normal), 1 (phishing)

# One-Class SVM: -1 (outlier/phishing), 1 (normal)
oc_svm_pred = oc_svm.predict(X_test)
oc_svm_pred = (oc_svm_pred == -1).astype(int)  # Convert to 0 (normal), 1 (phishing)

# BERT: Get logits and convert to predictions
with torch.no_grad():
    outputs = bert_model(**inputs).logits
    bert_pred = torch.argmax(outputs, dim=1).cpu().numpy()

# Compute metrics
def compute_metrics(y_true, y_pred):
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    return precision, recall, f1

iso_precision, iso_recall, iso_f1 = compute_metrics(true_labels, iso_pred)
oc_svm_precision, oc_svm_recall, oc_svm_f1 = compute_metrics(true_labels, oc_svm_pred)
bert_precision, bert_recall, bert_f1 = compute_metrics(true_labels, bert_pred)

# Print results
print("Model Comparison:")
print(f"Isolation Forest - Precision: {iso_precision:.4f}, Recall: {iso_recall:.4f}, F1: {iso_f1:.4f}")
print(f"One-Class SVM - Precision: {oc_svm_precision:.4f}, Recall: {oc_svm_recall:.4f}, F1: {oc_svm_f1:.4f}")
print(f"BERT - Precision: {bert_precision:.4f}, Recall: {bert_recall:.4f}, F1: {bert_f1:.4f}")