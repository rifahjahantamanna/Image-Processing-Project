# TODO List for Model Training Modifications

## 1. Modify train_model function
- [x] Change checkpoint saving to save only the best epoch model based on validation loss
- [x] Remove saving checkpoints for every epoch
- [x] Save best model as 'best_unet_model.pth' or similar

## 2. Add Confusion Matrix Visualization
- [ ] Create function to compute predictions on validation set
- [ ] Generate confusion matrix for classification results
- [ ] Plot confusion matrix using seaborn/matplotlib

## 3. Add Comparison Graph
- [ ] Create function to compare metrics between U-Net and Attention U-Net
- [ ] Plot bar chart comparing final validation metrics (loss, IoU, accuracy)
- [ ] Include both models in comparison

## 4. Enhance Training History Plots
- [ ] Ensure train loss vs validation loss graph is clear
- [ ] Ensure IoU score graph is included
- [ ] Add any missing plots if needed

## 5. Run Training and Generate Visualizations
- [ ] Execute training for both models
- [ ] Generate all visualizations after training
- [ ] Save plots as image files
