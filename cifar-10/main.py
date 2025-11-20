############################################################
# 1. Imports
############################################################

import torch                     # Core PyTorch library
import torch.nn as nn            # Neural network layers
import torch.optim as optim      # Optimizers (Adam, SGD, etc.)
from torch.utils.data import DataLoader  # For batching data
import torchvision               # Datasets and pre-trained models
import torchvision.transforms as transforms  # Data augmentation & normalization
import numpy as np               # For some numerical operations
import matplotlib.pyplot as plt  # For plotting images / results

############################################################
# 2. Device configuration (GPU if available)
############################################################

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

############################################################
# 3. Hyperparameters
############################################################

num_classes = 10        # CIFAR-10 has 10 classes
num_epochs = 20         # Number of training epochs
batch_size = 64         # Batch size
learning_rate = 1e-3    # Learning rate for Adam optimizer

############################################################
# 4. Data transforms (similar to ImageDataGenerator in Keras)
############################################################

# For training data: we add some augmentation (random cropping, flipping)
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),         # Randomly flip images horizontally
    transforms.RandomCrop(32, padding=4),      # Randomly crop images with padding
    transforms.ToTensor(),                     # Convert PIL image to PyTorch tensor
    transforms.Normalize(                      # Normalize with mean & std of CIFAR-10
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2023, 0.1994, 0.2010]
    ),
])

# For test data: we do not augment, only convert & normalize
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2023, 0.1994, 0.2010]
    ),
])

############################################################
# 5. Download and prepare CIFAR-10 dataset
############################################################

# root='./data' is where the data will be stored
train_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=True,             # Load training set
    transform=train_transform,
    download=True           # Download automatically if not present
)

test_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,            # Load test set
    transform=test_transform,
    download=True
)

############################################################
# 6. Data loaders (similar to Keras fit with batches)
############################################################

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=batch_size,
    shuffle=True,       # Shuffle training data each epoch
    num_workers=0       # Number of subprocesses for data loading (adjust as needed)
)

test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=batch_size,
    shuffle=False,      # No need to shuffle test data
    num_workers=0
)

############################################################
# 7. Define the CNN model (similar to your Keras Sequential)
############################################################

class Cifar10CNN(nn.Module):
    def __init__(self, num_classes=10):
        super(Cifar10CNN, self).__init__()
        
        # First conv block: 3 -> 32 filters
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.MaxPool2d(kernel_size=2, stride=2),   # Downsample 32x32 -> 16x16
            nn.Dropout(0.25),
        )
        
        # Second conv block: 32 -> 64 filters
        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.MaxPool2d(kernel_size=2, stride=2),   # 16x16 -> 8x8
            nn.Dropout(0.25),
        )
        
        # Third conv block: 64 -> 128 filters
        self.block3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.MaxPool2d(kernel_size=2, stride=2),   # 8x8 -> 4x4
            nn.Dropout(0.25),
        )
        
        # After block3, the feature map size is (128, 4, 4)
        # Flatten size = 128 * 4 * 4 = 2048
        self.fc = nn.Sequential(
            nn.Flatten(),                     # Flatten to (batch_size, 2048)
            nn.Linear(128 * 4 * 4, 128),      # Dense layer with 128 units (like Dense(128) in Keras)
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes)       # Final layer: logits for 10 classes
        )
    
    def forward(self, x):
        # Forward pass through the three conv blocks
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        
        # Forward pass through the fully connected classifier
        x = self.fc(x)
        return x

# Create model instance and move it to GPU/CPU
model = Cifar10CNN(num_classes=num_classes).to(device)
print(model)

############################################################
# 8. Loss function and optimizer (like model.compile in Keras)
############################################################

criterion = nn.CrossEntropyLoss()                # Combines softmax + cross-entropy
optimizer = optim.Adam(model.parameters(), lr=learning_rate)  # Adam optimizer

############################################################
# 9. Training and evaluation functions
############################################################

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()           # Set model to training mode (enables dropout, batchnorm updates)
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in loader:  # Loop over all batches
        # Move data to device
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        outputs = model(images)            # Shape: (batch_size, num_classes)
        loss = criterion(outputs, labels)  # Compute loss
        
        # Backward pass and optimization
        optimizer.zero_grad()    # Reset gradients
        loss.backward()          # Backpropagation
        optimizer.step()         # Update parameters
        
        # Keep track of statistics
        running_loss += loss.item() * images.size(0)  # Sum of batch losses
        _, predicted = outputs.max(1)                 # Get predicted class indices
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def evaluate(model, loader, criterion, device):
    model.eval()             # Set model to evaluation mode (disables dropout, uses running stats for batchnorm)
    running_loss = 0.0
    correct = 0
    total = 0
    
    # We don't need gradients for evaluation
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

############################################################
# 10. Training loop (like model.fit in Keras)
############################################################

best_test_acc = 0.0  # To keep track of the best test accuracy

for epoch in range(num_epochs):
    # Train for one epoch on the training data
    train_loss, train_acc = train_one_epoch(
        model, train_loader, criterion, optimizer, device
    )
    
    # Evaluate on the test data
    test_loss, test_acc = evaluate(
        model, test_loader, criterion, device
    )
    
    # Print epoch statistics
    print(
        f"Epoch [{epoch+1}/{num_epochs}] "
        f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} "
        f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}"
    )
    
    # Save the model if test accuracy improved
    if test_acc > best_test_acc:
        best_test_acc = test_acc
        torch.save(model.state_dict(), "best_cifar10_cnn.pth")
        print(f"  --> Saved new best model with test accuracy: {best_test_acc:.4f}")

############################################################
# 11. Load best model (optional) and test on a few images
############################################################

# Load the saved model weights (if you want to use later)
model.load_state_dict(torch.load("best_cifar10_cnn.pth", map_location=device))

# CIFAR-10 class names (same as in your TF notebook)
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

# Get a batch of test images
dataiter = iter(test_loader)
images, labels = next(dataiter)

# Move images to device
images = images.to(device)
labels = labels.to(device)

# Get predictions
model.eval()
with torch.no_grad():
    outputs = model(images)
    _, predicted = torch.max(outputs, 1)

# Move images back to CPU for plotting
images = images.cpu()
labels = labels.cpu()
predicted = predicted.cpu()

# Denormalize for visualization
def denormalize(img):
    # img: Tensor (C, H, W)
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std  = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)
    return img * std + mean

# Plot some sample predictions
fig, axes = plt.subplots(3, 4, figsize=(10, 8))
axes = axes.flatten()

for i in range(12):   # Show first 12 images
    img = denormalize(images[i]).permute(1, 2, 0).numpy()  # C,H,W -> H,W,C
    true_label = classes[labels[i].item()]
    pred_label = classes[predicted[i].item()]
    
    axes[i].imshow(img)
    axes[i].set_title(f"T: {true_label}\nP: {pred_label}")
    axes[i].axis("off")

plt.tight_layout()
plt.show()
