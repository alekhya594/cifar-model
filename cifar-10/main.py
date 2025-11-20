############################################################
# CIFAR-10 Classification with PyTorch
# - Trains CNN
# - Plots accuracy & loss
# - Saves best model
# - Confusion matrix & simple metrics WITHOUT scikit-learn
############################################################

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

############################################################
# 1. DEVICE CONFIG (CPU / GPU)
############################################################

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

############################################################
# 2. HYPERPARAMETERS
############################################################

num_epochs = 10
batch_size = 64
learning_rate = 0.001
num_classes = 10  # CIFAR-10 has 10 classes

# CIFAR-10 class names
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

############################################################
# 3. DATA TRANSFORMS
############################################################

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2023, 0.1994, 0.2010]
    ),
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2023, 0.1994, 0.2010]
    ),
])

############################################################
# 4. DATASETS & DATALOADERS
############################################################

train_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=True,
    transform=train_transform,
    download=True
)

test_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    transform=test_transform,
    download=True
)

# num_workers=0 => safe for Windows
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)

############################################################
# 5. MODEL DEFINITION
############################################################

class Cifar10CNN(nn.Module):
    def __init__(self, num_classes=10):
        super(Cifar10CNN, self).__init__()

        # Block 1: 3 -> 32
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)       # 32x32 -> 16x16
        )

        # Block 2: 32 -> 64
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)       # 16x16 -> 8x8
        )

        # Fully connected
        self.fc = nn.Sequential(
            nn.Flatten(),            # 64 * 8 * 8 = 4096
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.fc(x)
        return x

############################################################
# 6. TRAIN & EVAL FUNCTIONS
############################################################

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(loader)
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(loader)
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def get_predictions_and_labels(model, loader, device):
    """Run through loader and return all true labels and predicted labels."""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = outputs.max(1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    return all_labels, all_preds

############################################################
# 7. HELPER: SINGLE IMAGE PREDICTION
############################################################

def predict_single_image(model, image_path, device):
    """Load an image file and predict its CIFAR-10 class."""
    model.eval()

    img = Image.open(image_path).convert("RGB")
    img = test_transform(img)          # same normalization as test set
    img = img.unsqueeze(0).to(device)  # add batch dimension

    with torch.no_grad():
        outputs = model(img)
        _, predicted = outputs.max(1)
        class_idx = predicted.item()
        class_name = classes[class_idx]

    print(f"Predicted class index: {class_idx}, label: {class_name}")
    return class_idx, class_name

############################################################
# 8. SIMPLE CONFUSION MATRIX & METRICS (NO sklearn)
############################################################

def compute_confusion_matrix(y_true, y_pred, num_classes):
    """Compute confusion matrix with NumPy only."""
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

def print_classification_metrics(cm, class_names):
    """Compute per-class precision, recall, F1 and print them."""
    num_classes = cm.shape[0]
    print("\nPer-class metrics:")
    print(f"{'Class':15s} {'Precision':>10s} {'Recall':>10s} {'F1-score':>10s} {'Support':>10s}")

    for i in range(num_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = cm[i, :].sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        print(f"{class_names[i]:15s} {precision:10.3f} {recall:10.3f} {f1:10.3f} {support:10d}")

############################################################
# 9. MAIN TRAINING LOOP + PLOTS + CONFUSION MATRIX
############################################################

def main():
    model = Cifar10CNN(num_classes=num_classes).to(device)
    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_acc_history = []
    test_acc_history = []
    train_loss_history = []
    test_loss_history = []
    best_test_acc = 0.0

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device
        )

        train_loss_history.append(train_loss)
        test_loss_history.append(test_loss)
        train_acc_history.append(train_acc)
        test_acc_history.append(test_acc)

        # Save best model
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), "best_cifar10_cnn.pth")
            print(f"  --> Saved new best model: Test Acc = {best_test_acc:.4f}")

        print(
            f"Epoch [{epoch+1}/{num_epochs}]  "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}  "
            f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}"
        )

    print("\nTraining Completed Successfully!")
    print(f"Best Test Accuracy: {best_test_acc:.4f}")

    ########################################################
    # PLOTS: ACCURACY & LOSS
    ########################################################
    epochs_range = range(1, num_epochs + 1)

    plt.figure(figsize=(12, 5))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, train_acc_history, label="Train Accuracy")
    plt.plot(epochs_range, test_acc_history, label="Test Accuracy")
    plt.title("Accuracy Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, train_loss_history, label="Train Loss")
    plt.plot(epochs_range, test_loss_history, label="Test Loss")
    plt.title("Loss Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.show()

    ########################################################
    # CONFUSION MATRIX & SIMPLE METRICS (NO sklearn)
    ########################################################

    print("\nLoading best model for evaluation...")
    best_model = Cifar10CNN(num_classes=num_classes).to(device)
    best_model.load_state_dict(torch.load("best_cifar10_cnn.pth", map_location=device))

    true_labels, pred_labels = get_predictions_and_labels(best_model, test_loader, device)

    cm = compute_confusion_matrix(true_labels, pred_labels, num_classes)
    print("\nConfusion Matrix:\n", cm)

    print_classification_metrics(cm, classes)

    ########################################################
    # OPTIONAL: PREDICT A SINGLE IMAGE FROM DISK
    ########################################################
    # Example usage (uncomment and set correct path):
    # img_path = "path_to_some_cifar_like_image.png"
    # predict_single_image(best_model, img_path, device)


if __name__ == "__main__":
    main()
