# import joblib
# import torch
# import torch.nn as nn
# import torch.optim as optim
# import numpy as np
# import pandas as pd
# from sklearn.ensemble import IsolationForest
# from sklearn.svm import OneClassSVM
# from sklearn.cluster import KMeans
# from feature_extraction import extract_features
# from scripts.autoencoder import Autoencoder
# from scripts.gan import Generator, Discriminator

# # -------------------- Load & Process Dataset --------------------
# print("Loading dataset...")
# data = pd.read_csv("datasets/urls.csv")

# # Extract features safely
# def safe_extract(url):
#     try:
#         return extract_features(url)
#     except Exception as e:
#         print(f"Feature extraction error for {url}: {e}")
#         return np.zeros(100)  # Adjust based on expected feature vector length

# X = np.array([safe_extract(url) for url in data["url"]], dtype=np.float32)

# # Normalize features
# X = (X - X.min()) / (X.max() - X.min() + 1e-8)  # Min-max normalization

# # Convert dataset to tensor & move to GPU if available
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# X_tensor = torch.tensor(X, dtype=torch.float32).to(device)

# # Get input dimension for models
# input_dim = X.shape[1]

# # -------------------- Train Isolation Forest --------------------
# print("Training Isolation Forest...")
# iso_forest = IsolationForest(contamination=0.1, random_state=42)
# iso_forest.fit(X)
# joblib.dump(iso_forest, "models/isolation_forest.pkl")
# print("✅ Isolation Forest saved!")

# # -------------------- Train One-Class SVM --------------------
# print("Training One-Class SVM...")
# oc_svm = OneClassSVM(nu=0.1, kernel="rbf")
# oc_svm.fit(X)
# joblib.dump(oc_svm, "models/one_class_svm.pkl")
# print("✅ One-Class SVM saved!")

# # -------------------- Train K-Means --------------------
# print("Training K-Means...")
# k_means = KMeans(n_clusters=2, random_state=42)
# k_means.fit(X)
# joblib.dump(k_means, "models/k_means.pkl")
# print("✅ K-Means saved!")

# # -------------------- Train Autoencoder --------------------
# print("Training Autoencoder...")
# autoencoder = Autoencoder(input_dim=input_dim).to(device)
# criterion = nn.MSELoss()
# optimizer = optim.Adam(autoencoder.parameters(), lr=0.001)

# for epoch in range(50):
#     optimizer.zero_grad()
#     output = autoencoder(X_tensor)
#     loss = criterion(output, X_tensor)
#     loss.backward()
#     optimizer.step()

#     if (epoch + 1) % 10 == 0 or epoch == 0:
#         print(f"Autoencoder Epoch [{epoch+1}/50], Loss: {loss.item():.6f}")

# torch.save(autoencoder.state_dict(), "models/autoencoder.pth")
# print("✅ Autoencoder saved!")

# # -------------------- Train GAN --------------------
# print("Training GAN...")
# # generator = Generator(input_dim=input_dim).to(device)
# # discriminator = Discriminator(input_dim=input_dim).to(device)
# input_dim = 100  # Ensure this matches feature extraction output
# generator = Generator(input_dim=input_dim)
# discriminator = Discriminator(input_dim=input_dim)


# criterion = nn.BCELoss()
# optimizer_g = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
# optimizer_d = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

# batch_size = 32
# num_epochs = 50

# for epoch in range(num_epochs):
#     for i in range(0, len(X_tensor), batch_size):
#         batch_real = X_tensor[i:i+batch_size]

#         # Create real and fake labels
#         real_labels = torch.ones(len(batch_real), 1).to(device)
#         fake_labels = torch.zeros(len(batch_real), 1).to(device)

#         # Train Discriminator
#         optimizer_d.zero_grad()
#         real_loss = criterion(discriminator(batch_real), real_labels)

#         noise = torch.randn(len(batch_real), input_dim).to(device)
#         fake_data = generator(noise)
#         fake_loss = criterion(discriminator(fake_data.detach()), fake_labels)

#         d_loss = real_loss + fake_loss
#         d_loss.backward()
#         optimizer_d.step()

#         # Train Generator
#         optimizer_g.zero_grad()
#         g_loss = criterion(discriminator(fake_data), real_labels)
#         g_loss.backward()
#         optimizer_g.step()

#     if (epoch + 1) % 10 == 0 or epoch == 0:
#         print(f"GAN Epoch [{epoch+1}/50], D Loss: {d_loss.item():.6f}, G Loss: {g_loss.item():.6f}")

# torch.save(generator.state_dict(), "models/gan.pth")
# print("✅ GAN saved!")

# print("🎉 All models trained and saved successfully!")
import pandas as pd
import torch
import numpy as np
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.cluster import KMeans
import joblib

from feature_extraction import extract_features
from scripts.autoencoder import Autoencoder
from scripts.gan import Generator, Discriminator

# -------------------- Load & Process Datasets --------------------

print("📌 Loading datasets...")

# ✅ Load phishing dataset for BERT (manual_url.csv)
bert_data = pd.read_csv("datasets/manual_url.csv")

# ✅ Load dataset for all other models (urls.csv)
data = pd.read_csv("datasets/urls.csv")

# Extract features safely
def safe_extract(url):
    try:
        return extract_features(url)
    except Exception as e:
        print(f"⚠️ Feature extraction error for {url}: {e}")
        return np.zeros(100)  # Adjust based on expected feature vector length

X = np.array([safe_extract(url) for url in data["url"]], dtype=np.float32)
X_bert = np.array([safe_extract(url) for url in bert_data["url"]], dtype=np.float32)  # For BERT phishing

# Normalize features
X = (X - X.min()) / (X.max() - X.min() + 1e-8)  # Min-max normalization
X_bert = (X_bert - X_bert.min()) / (X_bert.max() - X_bert.min() + 1e-8)

# Convert dataset to tensor & move to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
X_bert_tensor = torch.tensor(X_bert, dtype=torch.float32).to(device)

# Get input dimension for models
input_dim = X.shape[1]

# -------------------- Train BERT Phishing Model --------------------

print("🚀 Training BERT Phishing Model...")
MODEL_PATH = "models/phishing_bert"  # Ensure this folder exists
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
bert_model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
bert_model.to(device)
bert_model.train()

optimizer = torch.optim.Adam(bert_model.parameters(), lr=2e-5)
criterion = torch.nn.CrossEntropyLoss()

# Tokenize URLs for BERT training
inputs = tokenizer(list(bert_data["url"]), return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
labels = torch.tensor(bert_data["label"].values, dtype=torch.long).to(device)  # Ensure label column exists

# ✅ Fix label issue: Ensure labels are within the valid range (0 or 1)
labels = torch.clamp(labels, min=0, max=1)

# Training loop with batches
batch_size = 16  # Adjust batch size if needed
num_epochs = 10
for epoch in range(num_epochs):
    optimizer.zero_grad()
    
    # Get batch samples
    for i in range(0, len(labels), batch_size):
        batch_inputs = {key: val[i : i + batch_size] for key, val in inputs.items()}
        batch_labels = labels[i : i + batch_size]

        outputs = bert_model(**batch_inputs).logits
        loss = criterion(outputs, batch_labels)

        loss.backward()
        optimizer.step()

    print(f"📌 BERT Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.6f}")

# ✅ Save trained BERT model
bert_model.save_pretrained(MODEL_PATH)
tokenizer.save_pretrained(MODEL_PATH)
print("✅ BERT Phishing Model saved!")

# -------------------- Train Isolation Forest --------------------
print("Training Isolation Forest...")
iso_forest = IsolationForest(contamination=0.1, random_state=42)
iso_forest.fit(X)
joblib.dump(iso_forest, "models/isolation_forest.pkl")
print("✅ Isolation Forest saved!")

# -------------------- Train One-Class SVM --------------------
print("Training One-Class SVM...")
oc_svm = OneClassSVM(nu=0.1, kernel="rbf")
oc_svm.fit(X)
joblib.dump(oc_svm, "models/one_class_svm.pkl")
print("✅ One-Class SVM saved!")

# -------------------- Train K-Means --------------------
print("Training K-Means...")
k_means = KMeans(n_clusters=2, random_state=42, n_init=10)
k_means.fit(X)
joblib.dump(k_means, "models/k_means.pkl")
print("✅ K-Means saved!")

# -------------------- Train Autoencoder --------------------
print("Training Autoencoder...")
autoencoder = Autoencoder(input_dim=input_dim).to(device)
criterion = torch.nn.MSELoss()
optimizer = torch.optim.Adam(autoencoder.parameters(), lr=0.001)

for epoch in range(50):
    optimizer.zero_grad()
    output = autoencoder(X_tensor)
    loss = criterion(output, X_tensor)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"📌 Autoencoder Epoch [{epoch+1}/50], Loss: {loss.item():.6f}")

torch.save(autoencoder.state_dict(), "models/autoencoder.pth")
print("✅ Autoencoder saved!")

# -------------------- Train GAN --------------------
print("Training GAN...")
generator = Generator(input_dim=input_dim).to(device)
discriminator = Discriminator(input_dim=input_dim).to(device)

criterion = torch.nn.BCELoss()
optimizer_g = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

batch_size = 32
num_epochs = 50

for epoch in range(num_epochs):
    for i in range(0, len(X_tensor), batch_size):
        batch_real = X_tensor[i:i+batch_size]

        real_labels = torch.ones(len(batch_real), 1).to(device)
        fake_labels = torch.zeros(len(batch_real), 1).to(device)

        # Train Discriminator
        optimizer_d.zero_grad()
        real_loss = criterion(discriminator(batch_real), real_labels)

        noise = torch.randn(len(batch_real), input_dim).to(device)
        fake_data = generator(noise)
        fake_loss = criterion(discriminator(fake_data.detach()), fake_labels)

        d_loss = real_loss + fake_loss
        d_loss.backward()
        optimizer_d.step()

        # Train Generator
        optimizer_g.zero_grad()
        g_loss = criterion(discriminator(fake_data), real_labels)
        g_loss.backward()
        optimizer_g.step()

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"📌 GAN Epoch [{epoch+1}/50], D Loss: {d_loss.item():.6f}, G Loss: {g_loss.item():.6f}")

torch.save(generator.state_dict(), "models/gan.pth")
print("✅ GAN saved!")

print("🎉 All models trained and saved successfully!")



