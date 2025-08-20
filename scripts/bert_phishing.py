import torch
from transformers import BertTokenizer, BertForSequenceClassification

# ✅ Load BERT Model Trained on `manual_urls.csv`
MODEL_PATH = "models/phishing_bert"  # ✅ Ensure this folder contains trained BERT files
try:
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    bert_model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    bert_model.eval()  # ✅ Set model to evaluation mode
    print("✅ BERT phishing model loaded successfully from", MODEL_PATH)
except Exception as e:
    print(f"❌ Error loading BERT model: {e}")

def predict_phishing(url):
    """Predict if a URL is phishing using a locally trained BERT model."""
    try:
        # ✅ Tokenize URL
        inputs = tokenizer(url, return_tensors="pt", truncation=True, max_length=128)

        # ✅ Predict with BERT
        with torch.no_grad():
            logits = bert_model(**inputs).logits

        # ✅ Convert logits to prediction
        prediction = torch.argmax(logits).item()
        return "Phishing" if prediction == 1 else "Legitimate"

    except Exception as e:
        print(f"❌ Error in BERT Prediction: {e}")
        return "Error"
