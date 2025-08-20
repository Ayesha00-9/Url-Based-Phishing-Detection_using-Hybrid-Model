# import torch
# import torch.nn as nn
# import torch.optim as optim
# import numpy as np
# import pandas as pd
# from feature_extraction import extract_features
# # from models.gan_model import Generator, Discriminator
# # from scripts.gan_model import Generator, Discriminator
# from scripts.gan import Generator, Discriminator



# # Load dataset
# data = pd.read_csv("datasets/urls.csv")
# X = np.array(data["url"].apply(extract_features).tolist(), dtype=np.float32)
# X_tensor = torch.tensor(X)

# # Initialize models
# generator = Generator()
# discriminator = Discriminator()
# criterion = nn.BCELoss()
# optimizer_g = optim.Adam(generator.parameters(), lr=0.001)
# optimizer_d = optim.Adam(discriminator.parameters(), lr=0.001)

# # Training loop
# for epoch in range(50):
#     real_labels = torch.ones(len(X_tensor), 1)
#     fake_labels = torch.zeros(len(X_tensor), 1)

#     # Train discriminator
#     optimizer_d.zero_grad()
#     real_loss = criterion(discriminator(X_tensor), real_labels)
#     fake_data = generator(X_tensor)
#     fake_loss = criterion(discriminator(fake_data.detach()), fake_labels)
#     d_loss = real_loss + fake_loss
#     d_loss.backward()
#     optimizer_d.step()

#     # Train generator
#     optimizer_g.zero_grad()
#     g_loss = criterion(discriminator(fake_data), real_labels)
#     g_loss.backward()
#     optimizer_g.step()

#     print(f"Epoch [{epoch+1}/50], D Loss: {d_loss.item()}, G Loss: {g_loss.item()}")

# # Save generator model
# torch.save(generator.state_dict(), "models/gan.pth")
# print("GAN trained and saved!")
import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, input_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim),
            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)

class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)
