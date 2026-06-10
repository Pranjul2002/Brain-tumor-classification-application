# Switching to a CNN is a good choice for brain MRI classification because
# CNNs preserve spatial relationships between pixels and can learn features such as:
# # Edges # Texture patterns # Tumor boundaries # Abnormal regions
# # A DNN treats every pixel independently after flattening, while a CNN first extracts meaningful visual features.



import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from PIL import Image


# =========================================================
# IMAGE PREPROCESSING
# =========================================================

transform = transforms.Compose([

    transforms.Grayscale(num_output_channels=1),

    transforms.Resize((128, 128)),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(10),

    transforms.ToTensor()
])


# =========================================================
# LOAD DATASET
# =========================================================

dataset = datasets.ImageFolder(
    root="BrainTumorDataSet",
    transform=transform
)

print("\nClasses Found:")
print(dataset.classes)

print("\nClass Mapping:")
print(dataset.class_to_idx)

print("\nTotal Images:", len(dataset))


# =========================================================
# TRAIN TEST SPLIT
# =========================================================

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

train_dataset, test_dataset = random_split(
    dataset,
    [train_size, test_size]
)

print("\nTraining Images:", len(train_dataset))
print("Testing Images:", len(test_dataset))


# =========================================================
# DATA LOADERS
# =========================================================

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


# =========================================================
# CNN MODEL
# =========================================================

class BrainTumorCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                1,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                128 * 16 * 16,
                512
            ),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(
                512,
                128
            ),

            nn.ReLU(),

            nn.Linear(
                128,
                2
            )
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


# =========================================================
# CREATE MODEL
# =========================================================

model = BrainTumorCNN()

print("\nCNN Architecture:\n")
print(model)


# =========================================================
# DEVICE CONFIGURATION
# =========================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("\nUsing Device:", device)

model = model.to(device)


# =========================================================
# LOSS FUNCTION & OPTIMIZER
# =========================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# =========================================================
# TRAINING VARIABLES
# =========================================================

num_epochs = 20

train_losses = []

test_accuracies = []

best_accuracy = 0


# =========================================================
# TRAINING
# =========================================================

print("\nTraining Started...\n")

for epoch in range(num_epochs):

    model.train()

    running_loss = 0

    for images, labels in train_loader:

        images = images.to(device)

        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    model.eval()

    correct = 0

    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(
                outputs,
                dim=1
            )

            total += labels.size(0)

            correct += (
                predicted == labels
            ).sum().item()

    accuracy = 100 * correct / total

    epoch_loss = (
        running_loss /
        len(train_loader)
    )

    train_losses.append(
        epoch_loss
    )

    test_accuracies.append(
        accuracy
    )

    if accuracy > best_accuracy:

        best_accuracy = accuracy

        torch.save(
            model.state_dict(),
            "best_brain_tumor_cnn.pth"
        )

        print(
            f"Best Model Saved "
            f"({accuracy:.2f}%)"
        )

    print(
        f"Epoch [{epoch+1}/{num_epochs}] "
        f"| Loss: {epoch_loss:.4f} "
        f"| Accuracy: {accuracy:.2f}%"
    )


# =========================================================
# FINAL EVALUATION
# =========================================================

print("\n================================")
print("FINAL EVALUATION")
print("================================")

model.eval()

correct = 0
total = 0

all_labels = []
all_predictions = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(
            outputs,
            dim=1
        )

        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predicted.cpu().numpy()
        )

final_accuracy = (
    100 * correct / total
)

print(
    f"\nFinal Accuracy: "
    f"{final_accuracy:.2f}%"
)


# =========================================================
# CLASSIFICATION REPORT
# =========================================================

print("\n================================")
print("CLASSIFICATION REPORT")
print("================================")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=[
            "No Tumor",
            "Tumor"
        ]
    )
)


# =========================================================
# CONFUSION MATRIX
# =========================================================

cm = confusion_matrix(
    all_labels,
    all_predictions
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "No Tumor",
        "Tumor"
    ]
)

disp.plot()

plt.title(
    "Confusion Matrix"
)

plt.show()


# =========================================================
# LOSS GRAPH
# =========================================================

plt.figure(
    figsize=(8,5)
)

plt.plot(
    range(
        1,
        num_epochs + 1
    ),
    train_losses,
    marker="o"
)

plt.title(
    "Training Loss vs Epoch"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid(True)

plt.show()


# =========================================================
# ACCURACY GRAPH
# =========================================================

plt.figure(
    figsize=(8,5)
)

plt.plot(
    range(
        1,
        num_epochs + 1
    ),
    test_accuracies,
    marker="o"
)

plt.title(
    "Validation Accuracy vs Epoch"
)

plt.xlabel("Epoch")

plt.ylabel("Accuracy (%)")

plt.grid(True)

plt.show()


# =========================================================
# SAVE FINAL MODEL
# =========================================================

torch.save(
    model.state_dict(),
    "brain_tumor_cnn.pth"
)

print("\nFinal Model Saved")
print("brain_tumor_cnn.pth")


# =========================================================
# SINGLE IMAGE PREDICTION
# =========================================================

def predict_image(image_path):

    image = Image.open(
        image_path
    )

    image = transform(
        image
    )

    image = image.unsqueeze(0)

    image = image.to(device)

    model.eval()

    with torch.no_grad():

        output = model(image)

        _, prediction = torch.max(
            output,
            dim=1
        )

    classes = [
        "No Tumor",
        "Tumor"
    ]

    print(
        "\nPrediction:",
        classes[
            prediction.item()
        ]
    )


# Example:
# predict_image("test.jpg")
