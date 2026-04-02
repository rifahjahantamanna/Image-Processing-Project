
# BRISC2025 Brain Tumor Classification & Segmentation

A PyTorch implementation of dual-task deep learning for brain tumor analysis using the BRISC2025 dataset. The project trains and compares two architectures — **U-Net** and **Attention U-Net** — performing simultaneous tumor **segmentation** and **classification** from MRI images.

---

## Overview

This project tackles two tasks in a single forward pass:

- **Segmentation** — Pixel-wise binary mask prediction of tumor regions
- **Classification** — Multi-class tumor type prediction (glioma, meningioma, no tumor, pituitary)

Both models share an encoder backbone, with the classification head branching off the bottleneck and the segmentation decoder reconstructing spatial detail via skip connections.

---

## Dataset

The project uses the **BRISC2025** segmentation task dataset with the following structure:

```
brisc2025/segmentation_task/train/
├── images/        # MRI scans (.jpg / .png)
└── masks/         # Binary segmentation masks (.png)
```

**Classes** (inferred from filename prefix):

| Label | Class | Code |
|-------|-------|------|
| 0 | Glioma | `gl` |
| 1 | Meningioma | `me` |
| 2 | No Tumor | `no` |
| 3 | Pituitary | `pi` |

The dataset is split 80/20 into train and validation sets using stratified sampling.

---

## Architecture

### U-Net
A standard encoder-decoder with skip connections:
- **Encoder**: 4 downsampling stages (64 → 128 → 256 → 512 → 512 channels)
- **Decoder**: 4 upsampling stages with bilinear interpolation
- **Segmentation head**: 1×1 convolution to binary mask
- **Classification head**: Global average pooling → 3-layer MLP (512 → 256 → 4)

### Attention U-Net
Extends U-Net by adding **Attention Gates** at each skip connection in the decoder:
- Gates suppress irrelevant activations from encoder features
- Uses a gating signal from the decoder path to compute soft spatial attention
- Same classification head as U-Net

---

## Loss Function

A combined loss is used for joint optimization:

```
Total Loss = seg_weight × (Dice Loss + BCE Loss) + clf_weight × Cross-Entropy Loss
```

Both weights default to `1.0`.

---





## Outputs

| File | Description |
|------|-------------|
| `best_unet_model.pth` | Best U-Net checkpoint (lowest val loss) |
| `best_attention_unet_model.pth` | Best Attention U-Net checkpoint |
| `unet_model.pth` | Final U-Net weights |
| `attention_unet_model.pth` | Final Attention U-Net weights |
| `unet_training_history.png` | Loss/IoU/Accuracy curves for U-Net |
| `attention_unet_training_history.png` | Training curves for Attention U-Net |
| `unet_confusion_matrix.png` | Classification confusion matrix (U-Net) |
| `attention_unet_confusion_matrix.png` | Classification confusion matrix (Attention U-Net) |
| `model_comparison.png` | Side-by-side metric comparison bar chart |
| `display_image_masks_<idx>.png` | Per-sample visualization (GT vs predicted) |

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Image size | 256 × 256 |
| Batch size | 8 |
| Optimizer | Adam (lr=1e-4) |
| LR scheduler | ReduceLROnPlateau (patience=5, factor=0.5) |
| Max epochs | 20 |
| Early stopping patience | 10 |
| Segmentation threshold | 0.5 |

---

## Metrics

- **Segmentation**: IoU (Intersection over Union)
- **Classification**: Accuracy, Confusion Matrix, per-class report

---

## Visualization

The `display_image_with_masks()` function produces a 2×3 panel for any validation sample:

1. Original MRI image
2. Ground truth mask
3. Image + GT overlay
4. Predicted mask
5. Image + predicted mask overlay
6. Classification probability bar chart (GT vs predicted label)

The `compare_models()` function runs this for both models across multiple samples and prints a summary of final validation scores.

---


---

## Notes

- Training uses CPU if no CUDA GPU is detected; expect slower runtimes on CPU.
- `num_workers=0` is set in DataLoader for compatibility across platforms.
- Matplotlib uses the `Agg` (non-interactive) backend — all plots are saved to disk rather than displayed in a GUI window.
- Checkpoint saving stores the full training state (model weights, optimizer, scheduler, epoch, history) for easy resumption.
