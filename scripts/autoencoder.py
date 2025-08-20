import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from feature_extraction import extract_features  # Ensure feature_extraction.py is implemented

class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
            nn.Sigmoid()  # Use Sigmoid for normalized output
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

# Load dataset
data = pd.read_csv("datasets/urls.csv")

# Extract features safely
def safe_extract(url):
    try:
        return extract_features(url)
    except Exception as e:
        print(f"Feature extraction error for {url}: {e}")
        return np.zeros(100)  # Adjust based on feature vector length

X = np.array([safe_extract(url) for url in data["url"]], dtype=np.float32)

# Convert to tensor
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X_tensor = torch.tensor(X).to(device)

# Initialize model
input_dim = X.shape[1]  # Ensure the model dynamically adjusts to feature size
model = Autoencoder(input_dim=input_dim).to(device)

# Training setup
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train model
num_epochs = 50
for epoch in range(num_epochs):
    optimizer.zero_grad()
    output = model(X_tensor)
    loss = criterion(output, X_tensor)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.6f}")

# Save trained model
torch.save(model.state_dict(), "models/autoencoder.pth")
print("✅ Autoencoder trained and saved successfully!")
