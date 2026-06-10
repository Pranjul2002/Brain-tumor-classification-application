"""
=========================================================
Brain Tumor Detection using Deep Neural Network (DNN)
=========================================================

Approach:
1. Load MRI brain scan images from dataset folders.
2. Preprocess images by converting them to grayscale,
   resizing them to a fixed size (128x128), and converting
   them into tensors.
3. Split the dataset into training and testing sets.
4. Build a Deep Neural Network (DNN) using fully connected
   layers for binary classification (Tumor / No Tumor).
5. Train the model using CrossEntropy Loss and Adam optimizer.
6. Evaluate the trained model on unseen test data and
   calculate classification accuracy.

Dataset Structure:
BrainTumorDataSet/
│
├── no/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
│
└── yes/
    ├── image1.jpg
    ├── image2.jpg
    └── ...

Classes:
0 -> No Tumor
1 -> Tumor
=========================================================
"""



import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import torch.nn as nn


# PHASE 2: DATA PREPROCESSING
# Convert images to grayscale
# Resize all images to 128x128
# Convert images into PyTorch tensors

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])


# PHASE 3: LOAD DATASET
# ImageFolder automatically assigns labels based on
# folder names.
#
# no  -> 0
# yes -> 1

dataset = datasets.ImageFolder(
    root="BrainTumorDataSet",
    transform=transform
)

print("Classes:", dataset.classes)



# PHASE 4: TRAIN-TEST SPLIT
# 80% data for training
# 20% data for testing

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

train_dataset, test_dataset = random_split(
    dataset,
    [train_size, test_size]
)



# PHASE 5: CREATE DATA LOADERS
# DataLoader loads data in batches for efficient training

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)


# PHASE 6: DEFINE DNN MODEL

# Architecture:
#
# Input Image (128x128)
#       ↓
# Flatten Layer
#       ↓
# Dense Layer (16384 → 1024)
#       ↓
# ReLU + Dropout
#       ↓
# Dense Layer (1024 → 512)
#       ↓
# ReLU + Dropout
#       ↓
# Dense Layer (512 → 128)
#       ↓
# ReLU
#       ↓
# Output Layer (128 → 2)
#
# Output:
# Class 0 -> No Tumor
# Class 1 -> Tumor

class BrainTumorDNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            # Convert image matrix into a 1D vector
            nn.Flatten(),

            # Hidden Layer 1
            nn.Linear(128 * 128, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Hidden Layer 2
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),

            # Hidden Layer 3
            nn.Linear(512, 128),
            nn.ReLU(),

            # Output Layer
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.network(x)


model = BrainTumorDNN()
print(model)



# PHASE 7: DEVICE CONFIGURATION
# Use GPU if available, otherwise CPU

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = model.to(device)


# PHASE 8: LOSS FUNCTION & OPTIMIZER
# CrossEntropyLoss:
# Used for multi-class classification problems.
#
# Adam:
# Adaptive optimizer that updates model weights
# efficiently during training.

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# PHASE 9: MODEL TRAINING
# Steps:
# 1. Forward Pass
# 2. Calculate Loss
# 3. Backpropagation
# 4. Update Weights

num_epochs = 20

for epoch in range(num_epochs):

    model.train()
    running_loss = 0

    for images, labels in train_loader:

        # Move data to CPU/GPU
        images = images.to(device)
        labels = labels.to(device)

        # Clear old gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)

        # Compute loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        running_loss += loss.item()

    print(
        f"Epoch [{epoch+1}/{num_epochs}] "
        f"Loss: {running_loss / len(train_loader):.4f}"
    )


# PHASE 10: MODEL EVALUATION
# Calculate classification accuracy on test dataset

correct = 0
total = 0

model.eval()

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        # Predicted class index
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print(f"\nTest Accuracy: {accuracy:.2f}%")