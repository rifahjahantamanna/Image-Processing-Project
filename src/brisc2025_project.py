# BRISC2025 Brain Tumor Classification and Segmentation Project
# Local implementation adapted from Kaggle notebook

# Part 2: Dataset Class and Preprocessing
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.transforms import functional as TF

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
import pandas as pd

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# Dataset path
data_path = 'FT Project/brisc2025_data/brisc2025/segmentation_task/train'

print("Using local dataset path:", data_path)

# Explore the dataset structure
def explore_dataset(path):
    """Explore the dataset structure"""
    for root, dirs, files in os.walk(path):
        level = root.replace(path, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f'{indent}{os.path.basename(root)}/')
        subindent = ' ' * 2 * (level + 1)
        for file in files[:5]:  # Show only first 5 files
            print(f'{subindent}{file}')
        if len(files) > 5:
            print(f'{subindent}... and {len(files) - 5} more files')

explore_dataset(data_path)
            
# Part 2: Dataset Class and Preprocessing
class MedicalDataset(Dataset):
    def __init__(self, image_paths, mask_paths, labels, transform=None, image_size=(256, 256)):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.labels = labels
        self.transform = transform
        self.image_size = image_size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load image
        image = cv2.imread(self.image_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image is not None else np.zeros((256,256,3), dtype=np.uint8)
        image = cv2.resize(image, self.image_size)
        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2,0,1)

        # Load mask (binary segmentation)
        mask_path = self.mask_paths[idx]
        if mask_path and os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, self.image_size)
            mask = (mask > 127).astype(np.float32)  # Ensure binary
        else:
            mask = np.zeros(self.image_size, dtype=np.float32)
        mask = torch.from_numpy(mask).unsqueeze(0)

        # Label for classification
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return image, mask, label


def load_dataset(data_path):
    """Load images, masks, and labels for BRISC25 dataset"""
    class_map = {'gl': 0, 'me': 1, 'no': 2, 'pi': 3}

    image_paths = []
    mask_paths = []
    labels = []

    images_dir = os.path.join(data_path, 'images')
    masks_dir = os.path.join(data_path, 'masks')

    if os.path.exists(images_dir):
        for file in os.listdir(images_dir):
            if file.endswith(('.jpg', '.jpeg', '.png')):
                image_path = os.path.join(images_dir, file)
                image_paths.append(image_path)

                # Corresponding mask
                mask_file = file.replace('.jpg', '.png').replace('.jpeg', '.png')
                mask_path = os.path.join(masks_dir, mask_file)
                mask_paths.append(mask_path if os.path.exists(mask_path) else None)

                # Label from filename
                if 'gl' in file:
                    label = 0
                elif 'me' in file:
                    label = 1
                elif 'no' in file:
                    label = 2
                elif 'pi' in file:
                    label = 3
                else:
                    label = 0  # Default
                labels.append(label)

    return image_paths, mask_paths, labels
                    


# Load dataset
print("Loading dataset...")
image_paths, mask_paths, labels = load_dataset(data_path) # corrected to point to the train data

print(f"Total images found: {len(image_paths)}")
print(f"Total masks found: {len(mask_paths)}")
print(f"Total labels: {len(labels)}")

# Split dataset
train_images, val_images, train_masks, val_masks, train_labels, val_labels = train_test_split(
    image_paths, mask_paths, labels, test_size=0.2, random_state=42, stratify=labels
)

# Create datasets
train_dataset = MedicalDataset(train_images, train_masks, train_labels)
val_dataset = MedicalDataset(val_images, val_masks, val_labels)

# Create data loaders
batch_size = 8
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

print(f"Training batches: {len(train_loader)}")
print(f"Validation batches: {len(val_loader)}")

# Visualize some samples
def visualize_samples(dataset, num_samples=4):
    fig, axes = plt.subplots(3, num_samples, figsize=(15, 10))

    for i in range(num_samples):
        image, mask, label = dataset[i]

        # Convert tensors to numpy for visualization
        img_np = image.permute(1, 2, 0).numpy()
        mask_np = mask.squeeze().numpy()

        axes[0, i].imshow(img_np)
        axes[0, i].set_title(f'Image {i+1}')
        axes[0, i].axis('off')

        axes[1, i].imshow(mask_np, cmap='gray')
        axes[1, i].set_title(f'Mask {i+1}')
        axes[1, i].axis('off')

        axes[2, i].imshow(img_np)
        axes[2, i].imshow(mask_np, alpha=0.3, cmap='jet')
        axes[2, i].set_title(f'Overlay {i+1} (Label: {label.item()})')
        axes[2, i].axis('off')

    plt.tight_layout()
    plt.show()

visualize_samples(train_dataset)

# Part 3: U-Net Architecture Implementation

class DoubleConv(nn.Module):
    """Double Convolution block used in U-Net"""
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    def __init__(self, in_channels, out_channels):
        super(Down, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    """Upscaling then double conv"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super(Up, self).__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        # Input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, n_channels=3, n_classes_seg=1, n_classes_clf=4, bilinear=True):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes_seg = n_classes_seg
        self.n_classes_clf = n_classes_clf
        self.bilinear = bilinear

        # Encoder
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        # Decoder for segmentation
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes_seg)

        # Classification head
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(1024 // factor, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, n_classes_clf)
        )

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)  # Bottleneck

        # Classification branch from bottleneck
        clf_features = self.global_pool(x5)
        clf_features = clf_features.view(clf_features.size(0), -1)
        clf_output = self.classifier(clf_features)

        # Segmentation decoder
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        seg_output = self.outc(x)

        return seg_output, clf_output

# Initialize model
model = UNet(n_channels=3, n_classes_seg=1, n_classes_clf=4).to(device)

# Count parameters
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Total trainable parameters: {count_parameters(model):,}")

# Test model with dummy input
dummy_input = torch.randn(2, 3, 256, 256).to(device)
seg_out, clf_out = model(dummy_input)
print(f"Segmentation output shape: {seg_out.shape}")
print(f"Classification output shape: {clf_out.shape}")
print("Model architecture created successfully!")

# Part 4: Training Functions and Loss Functions

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        intersection = (inputs * targets).sum()
        dice = (2. * intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth)
        return 1 - dice

class CombinedLoss(nn.Module):
    def __init__(self, seg_weight=1.0, clf_weight=1.0):
        super(CombinedLoss, self).__init__()
        self.seg_weight = seg_weight
        self.clf_weight = clf_weight
        self.dice_loss = DiceLoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.ce_loss = nn.CrossEntropyLoss()  # Multi-class classification

    def forward(self, seg_pred, seg_true, clf_pred, clf_true):
        # Segmentation loss
        seg_loss = self.dice_loss(seg_pred, seg_true) + self.bce_loss(seg_pred, seg_true)
        # Classification loss
        clf_loss = self.ce_loss(clf_pred, clf_true)
        # Total
        total_loss = self.seg_weight * seg_loss + self.clf_weight * clf_loss
        return total_loss, seg_loss, clf_loss


def calculate_iou(pred, target, threshold=0.5):
    """Calculate IoU metric for segmentation"""
    pred = torch.sigmoid(pred) > threshold
    target = target > threshold

    intersection = (pred & target).float().sum((1, 2, 3))
    union = (pred | target).float().sum((1, 2, 3))

    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.mean()

def train_epoch(model, train_loader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    total_seg_loss = 0
    total_clf_loss = 0
    total_iou = 0
    correct_clf = 0
    total_samples = 0

    pbar = tqdm(train_loader, desc='Training')

    for batch_idx, (images, masks, labels) in enumerate(pbar):
        images, masks, labels = images.to(device), masks.to(device), labels.to(device)

        optimizer.zero_grad()

        seg_pred, clf_pred = model(images)

        loss, seg_loss, clf_loss = criterion(seg_pred, masks, clf_pred, labels)

        loss.backward()
        optimizer.step()

        # Calculate metrics
        iou = calculate_iou(seg_pred, masks)
        clf_pred_class = clf_pred.argmax(dim=1)
        correct_clf += (clf_pred_class == labels).sum().item()

        total_loss += loss.item()
        total_seg_loss += seg_loss.item()
        total_clf_loss += clf_loss.item()
        total_iou += iou.item()
        total_samples += images.size(0)

        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'IoU': f'{iou.item():.4f}',
            'Acc': f'{correct_clf/total_samples:.4f}'
        })

    avg_loss = total_loss / len(train_loader)
    avg_seg_loss = total_seg_loss / len(train_loader)
    avg_clf_loss = total_clf_loss / len(train_loader)
    avg_iou = total_iou / len(train_loader)
    avg_acc = correct_clf / total_samples

    return avg_loss, avg_seg_loss, avg_clf_loss, avg_iou, avg_acc

def validate_epoch(model, val_loader, criterion, device):
    """Validate for one epoch"""
    model.eval()
    total_loss = 0
    total_seg_loss = 0
    total_clf_loss = 0
    total_iou = 0
    correct_clf = 0
    total_samples = 0

    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')

        for images, masks, labels in pbar:
            images, masks, labels = images.to(device), masks.to(device), labels.to(device)

            seg_pred, clf_pred = model(images)

            loss, seg_loss, clf_loss = criterion(seg_pred, masks, clf_pred, labels)

            # Calculate metrics
            iou = calculate_iou(seg_pred, masks)
            clf_pred_class = clf_pred.argmax(dim=1)
            correct_clf += (clf_pred_class == labels).sum().item()

            total_loss += loss.item()
            total_seg_loss += seg_loss.item()
            total_clf_loss += clf_loss.item()
            total_iou += iou.item()
            total_samples += images.size(0)

            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'IoU': f'{iou.item():.4f}',
                'Acc': f'{correct_clf/total_samples:.4f}'
            })

    avg_loss = total_loss / len(val_loader)
    avg_seg_loss = total_seg_loss / len(val_loader)
    avg_clf_loss = total_clf_loss / len(val_loader)
    avg_iou = total_iou / len(val_loader)
    avg_acc = correct_clf / total_samples

    return avg_loss, avg_seg_loss, avg_clf_loss, avg_iou, avg_acc

# Initialize training components
criterion = CombinedLoss(seg_weight=1.0, clf_weight=1.0)
optimizer = optim.Adam(model.parameters(), lr=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

print("Training components initialized successfully!")

# Part 5: Training Loop and Model Evaluation



def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=50, patience=10, min_delta=0.0001, start_epoch=0, history=None, model_name='unet'):
    """Training loop with Early Stopping and Checkpoint Saving"""

    # Initialize history if not resuming
    if history is None:
        history = {
            'train_loss': [], 'val_loss': [],
            'train_seg_loss': [], 'val_seg_loss': [],
            'train_clf_loss': [], 'val_clf_loss': [],
            'train_iou': [], 'val_iou': [],
            'train_acc': [], 'val_acc': []
        }

    best_val_loss = float('inf')
    best_model_state = None
    epochs_no_improve = 0
    early_stop = False

    for epoch in range(start_epoch, num_epochs):
        if early_stop:
            print("Early stopping triggered.")
            break

        print(f'\nEpoch {epoch+1}/{num_epochs}')
        print('-' * 50)

        # Training phase
        train_loss, train_seg_loss, train_clf_loss, train_iou, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device
        )

        # Validation phase
        val_loss, val_seg_loss, val_clf_loss, val_iou, val_acc = validate_epoch(
            model, val_loader, criterion, device
        )

        # Update learning rate
        scheduler.step(val_loss)

        # Check for early stopping
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                early_stop = True

        # Store history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_seg_loss'].append(train_seg_loss)
        history['val_seg_loss'].append(val_seg_loss)
        history['train_clf_loss'].append(train_clf_loss)
        history['val_clf_loss'].append(val_clf_loss)
        history['train_iou'].append(train_iou)
        history['val_iou'].append(val_iou)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        # Check for early stopping and save best model
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            epochs_no_improve = 0
            # Save best model checkpoint
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': val_loss,
                'history': history
            }
            model_filename = f'best_{model_name}_model.pth'
            torch.save(checkpoint, model_filename)
            print(f"Best checkpoint saved as '{model_filename}'")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                early_stop = True
                
        # Print epoch summary
        print(f'Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')
        print(f'Train IoU: {train_iou:.4f} | Val IoU: {val_iou:.4f}')
        print(f'Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}')
        print(f'Current LR: {optimizer.param_groups[0]["lr"]:.6f}')

    # Load best model (optional)
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("Loaded best model (lowest val_loss).")

    return history

import itertools
from sklearn.metrics import confusion_matrix

def plot_confusion_matrix(y_true, y_pred, classes,
                          normalize=False,
                          title='Confusion matrix',
                          cmap=plt.cm.Blues):
    """
    This function prints and plots the confusion matrix.
    Normalization can be applied by setting `normalize=True`.
    """
    if normalize:
        cm = confusion_matrix(y_true, y_pred, normalize='true')
    else:
        cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = range(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.show()

def evaluate_classification(model, data_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, masks, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            _, clf_pred = model(images)
            preds = clf_pred.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return all_labels, all_preds

def plot_comparison_graph(metrics_dict):
    """
    Plot comparison bar graph for different models and metrics.
    metrics_dict: dict of {model_name: {metric_name: value}}
    """
    import pandas as pd
    df = pd.DataFrame(metrics_dict).T
    df.plot(kind='bar', figsize=(10, 6))
    plt.title('Model Performance Comparison')
    plt.ylabel('Score')
    plt.ylim(0, 1)
    plt.grid(axis='y')
    plt.show()
            

def plot_training_history(history):
    """Plot training history"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Total Loss
    axes[0, 0].plot(history['train_loss'], label='Train Loss')
    axes[0, 0].plot(history['val_loss'], label='Val Loss')
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Segmentation Loss
    axes[0, 1].plot(history['train_seg_loss'], label='Train Seg Loss')
    axes[0, 1].plot(history['val_seg_loss'], label='Val Seg Loss')
    axes[0, 1].set_title('Segmentation Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Classification Loss
    axes[0, 2].plot(history['train_clf_loss'], label='Train Clf Loss')
    axes[0, 2].plot(history['val_clf_loss'], label='Val Clf Loss')
    axes[0, 2].set_title('Classification Loss')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Loss')
    axes[0, 2].legend()
    axes[0, 2].grid(True)

    # IoU
    axes[1, 0].plot(history['train_iou'], label='Train IoU')
    axes[1, 0].plot(history['val_iou'], label='Val IoU')
    axes[1, 0].set_title('IoU Score')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('IoU')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # Accuracy
    axes[1, 1].plot(history['train_acc'], label='Train Acc')
    axes[1, 1].plot(history['val_acc'], label='Val Acc')
    axes[1, 1].set_title('Classification Accuracy')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    # Learning Rate (if tracked)
    axes[1, 2].axis('off')  # Hide the last subplot

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    
    print("Starting U-Net training...")
    history = train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=20, model_name='unet')

    # Plot training history
    plot_training_history(history)
    plt.savefig('unet_training_history.png')
    print("Training history plot saved as 'unet_training_history.png'")

    # Save the trained model
    torch.save(model.state_dict(), 'unet_model.pth')
    print("Model saved as 'unet_model.pth'")

    # Generate confusion matrix for U-Net
    print("Generating confusion matrix for U-Net...")
    y_true, y_pred = evaluate_classification(model, val_loader, device)
    class_names = ['glioma', 'meningioma', 'no_tumor', 'pituitary']
    plot_confusion_matrix(y_true, y_pred, class_names, title='U-Net Confusion Matrix')
    plt.savefig('unet_confusion_matrix.png')
    print("Confusion matrix saved as 'unet_confusion_matrix.png'")

    # Part 6: Attention U-Net Implementation
class AttentionGate(nn.Module):
    """Attention Gate module for Attention U-Net"""
    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)

        return x * psi

class AttentionUp(nn.Module):
    """Upscaling with attention then double conv"""
    def __init__(self, in_channels, out_channels, skip_channels, bilinear=True):
        super(AttentionUp, self).__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

        # Attention gate
        self.attention = AttentionGate(F_g=in_channels//2, F_l=skip_channels, F_int=out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        # Apply attention gate
        x2 = self.attention(g=x1, x=x2)

        # Input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class AttentionUNet(nn.Module):
    """Attention U-Net implementation"""
    def __init__(self, n_channels=3, n_classes_seg=1, n_classes_clf=4, bilinear=True):
        super(AttentionUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes_seg = n_classes_seg
        self.n_classes_clf = n_classes_clf
        self.bilinear = bilinear

        # Encoder
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        # Decoder with attention for segmentation
        self.up1 = AttentionUp(1024, 512 // factor, skip_channels=512, bilinear=bilinear)
        self.up2 = AttentionUp(512, 256 // factor, skip_channels=256, bilinear=bilinear)
        self.up3 = AttentionUp(256, 128 // factor, skip_channels=128, bilinear=bilinear)
        self.up4 = AttentionUp(128, 64, skip_channels=64, bilinear=bilinear)
        self.outc = OutConv(64, n_classes_seg)

        # Classification head
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(1024 // factor, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, n_classes_clf)
        )

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)  # Bottleneck

        # Classification branch from bottleneck
        clf_features = self.global_pool(x5)
        clf_features = clf_features.view(clf_features.size(0), -1)
        clf_output = self.classifier(clf_features)

        # Segmentation decoder with attention
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        seg_output = self.outc(x)

        return seg_output, clf_output

# Initialize Attention U-Net
attention_model = AttentionUNet(n_channels=3, n_classes_seg=1, n_classes_clf=4).to(device)

print(f"Attention U-Net parameters: {count_parameters(attention_model):,}")

# Test Attention U-Net with dummy input
dummy_input = torch.randn(2, 3, 256, 256).to(device)
att_seg_out, att_clf_out = attention_model(dummy_input)
print(f"Attention U-Net Segmentation output shape: {att_seg_out.shape}")
print(f"Attention U-Net Classification output shape: {att_clf_out.shape}")

# Training components for Attention U-Net
att_criterion = CombinedLoss(seg_weight=1.0, clf_weight=1.0)
att_optimizer = optim.Adam(attention_model.parameters(), lr=1e-4)
att_scheduler = optim.lr_scheduler.ReduceLROnPlateau(att_optimizer, mode='min', patience=5, factor=0.5)

print("Attention U-Net created successfully!")


# Train Attention U-Net
print("\nStarting Attention U-Net training...")
att_history = train_model(attention_model, train_loader, val_loader, att_criterion, att_optimizer, att_scheduler, num_epochs=20, model_name='attention_unet')

# Plot Attention U-Net training history
print("Attention U-Net Training History:")
plot_training_history(att_history)
plt.savefig('attention_unet_training_history.png')
print("Attention U-Net training history plot saved as 'attention_unet_training_history.png'")

# Save the trained Attention U-Net model
torch.save(attention_model.state_dict(), 'attention_unet_model.pth')
print("Attention U-Net model saved as 'attention_unet_model.pth'")

# Generate confusion matrix for Attention U-Net
print("Generating confusion matrix for Attention U-Net...")
y_true_att, y_pred_att = evaluate_classification(attention_model, val_loader, device)
plot_confusion_matrix(y_true_att, y_pred_att, class_names, title='Attention U-Net Confusion Matrix')
plt.savefig('attention_unet_confusion_matrix.png')
print("Confusion matrix saved as 'attention_unet_confusion_matrix.png'")

# Model Comparison
print("\nGenerating model comparison graph...")
# Get final metrics
unet_final_metrics = {
    'val_loss': history['val_loss'][-1],
    'val_iou': history['val_iou'][-1],
    'val_acc': history['val_acc'][-1]
}

att_unet_final_metrics = {
    'val_loss': att_history['val_loss'][-1],
    'val_iou': att_history['val_iou'][-1],
    'val_acc': att_history['val_acc'][-1]
}

comparison_metrics = {
    'U-Net': unet_final_metrics,
    'Attention U-Net': att_unet_final_metrics
}

plot_comparison_graph(comparison_metrics)
plt.savefig('model_comparison.png')
print("Model comparison graph saved as 'model_comparison.png'")

# ------------------------
# Part 7: Image Display Function and Model Comparison (GT + Predicted)
# ------------------------

# Class mapping for BRISC25 dataset
class_map = {0: 'glioma', 1: 'meningioma', 2: 'no_tumor', 3: 'pituitary'}

# Recreate val_dataset if it's not defined
if 'val_dataset' not in locals():
    print("Recreating val_dataset...")
    val_dataset = MedicalDataset(val_images, val_masks, val_labels)
    print("val_dataset recreated successfully!")


def display_image_with_masks(model, dataset, idx, device, image_size=(256, 256)):
    """
    Display:
    1. Original Image
    2. Original Mask (GT)
    3. Original Image + GT Mask Overlay
    4. Predicted Mask
    5. Original Image + Predicted Mask Overlay
    6. Classification Result (GT vs Pred)
    """
    model.eval()

    # Get image, mask, and label from dataset
    image, mask, label = dataset[idx]
    image_np = image.permute(1, 2, 0).numpy()
    image_np_resized = cv2.resize((image_np * 255).astype(np.uint8), image_size)

    mask_np = mask.squeeze().numpy()
    mask_np_resized = cv2.resize(mask_np, image_size)

    # Convert image to tensor for model
    image_tensor = torch.from_numpy(image_np_resized.astype(np.float32)/255.0).permute(2,0,1).unsqueeze(0).to(device)

    with torch.no_grad():
        seg_pred, clf_pred = model(image_tensor)
        seg_pred_np = torch.sigmoid(seg_pred).cpu().numpy()[0,0]
        seg_pred_bin = (seg_pred_np > 0.5).astype(np.uint8)
        clf_probs = torch.softmax(clf_pred, dim=1).cpu().numpy()[0]
        pred_class = np.argmax(clf_probs)
        pred_conf = clf_probs[pred_class]

    gt_class_name = class_map[label.item()]
    pred_class_name = class_map[pred_class]

    # Plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Row 1
    axes[0,0].imshow(image_np_resized)
    axes[0,0].set_title("Original Image")
    axes[0,0].axis('off')

    axes[0,1].imshow(mask_np_resized, cmap='gray')
    axes[0,1].set_title("Original Mask (GT)")
    axes[0,1].axis('off')

    axes[0,2].imshow(image_np_resized)
    axes[0,2].imshow(mask_np_resized, cmap='jet', alpha=0.4)
    axes[0,2].set_title("Original Image + GT Mask")
    axes[0,2].axis('off')

    # Row 2
    axes[1,0].imshow(seg_pred_bin, cmap='gray')
    axes[1,0].set_title("Predicted Mask")
    axes[1,0].axis('off')

    axes[1,1].imshow(image_np_resized)
    axes[1,1].imshow(seg_pred_bin, cmap='jet', alpha=0.4)
    axes[1,1].set_title("Original Image + Predicted Mask")
    axes[1,1].axis('off')

    axes[1,2].bar(range(len(clf_probs)), clf_probs)
    axes[1,2].set_title(f"Classification: GT={gt_class_name} | Pred={pred_class_name} (Conf: {pred_conf:.2f})")
    axes[1,2].set_xticks(range(len(clf_probs)))
    axes[1,2].set_xticklabels([class_map[i] for i in range(len(clf_probs))], rotation=45)
    axes[1,2].set_ylabel("Probability")

    plt.tight_layout()
    plt.savefig(f'display_image_masks_{idx}.png')
    plt.show()

    return seg_pred_bin, pred_class, pred_conf


def compare_models(original_model, attention_model, dataset, device, num_samples=5):
    """
    Compare Original U-Net vs Attention U-Net for selected samples.
    Displays GT + predicted masks for both models.
    Prints classification accuracy and confidence for each sample.
    Prints overall best validation scores for both models.
    """
    print(f"\nComparing Original U-Net vs Attention U-Net for {num_samples} samples...")
    for idx in range(min(num_samples, len(dataset))):
        print(f"\nSample {idx+1}:")
        print("-" * 50)

        print("Original U-Net Results:")
        seg_bin_orig, pred_class_orig, pred_conf_orig = display_image_with_masks(original_model, dataset, idx, device)
        print(f"Classification: Predicted class = {class_map[pred_class_orig]}, Confidence = {pred_conf_orig:.4f}")

        print("Attention U-Net Results:")
        seg_bin_att, pred_class_att, pred_conf_att = display_image_with_masks(attention_model, dataset, idx, device)
        print(f"Classification: Predicted class = {class_map[pred_class_att]}, Confidence = {pred_conf_att:.4f}")

    # Print best validation scores summary
    print("\nBest Validation Scores Summary:")
    print(f"U-Net: Val Loss = {history['val_loss'][-1]:.4f}, Val IoU = {history['val_iou'][-1]:.4f}, Val Accuracy = {history['val_acc'][-1]:.4f}")
    print(f"Attention U-Net: Val Loss = {att_history['val_loss'][-1]:.4f}, Val IoU = {att_history['val_iou'][-1]:.4f}, Val Accuracy = {att_history['val_acc'][-1]:.4f}")

    print("\nComparison completed for selected samples!")
    
# ------------------------
# Test the display function with a single sample
# ------------------------
print("Testing image display function with first validation sample...")
display_image_with_masks(model, val_dataset, 0, device)
display_image_with_masks(attention_model, val_dataset, 0, device)

# ------------------------
# Compare both models for multiple samples
# ------------------------
compare_models(model, attention_model, val_dataset, device, num_samples=5)

print("\nProject completed successfully!")
"""print("="*60)
print("SUMMARY:")
print("1. ✓ U-Net architecture implemented and trained")
print("2. ✓ Classification head attached to encoder output")
print("3. ✓ Display function shows GT + Predicted masks")
print("4. ✓ Attention U-Net implemented and trained")
print("5. ✓ Comparison of models completed")
print("="*60)"""