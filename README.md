# Medical Image Classification using Deep Convolutional Neural Networks

Chest X-ray image classification (Normal vs Pneumonia) using custom and pre-trained CNN architectures, with comprehensive hyperparameter analysis and evaluation.

---

## Table of Contents

1. [Environment Setup](#1-environment-setup)
2. [Dataset Acquisition & Organization](#2-dataset-acquisition--organization)
3. [Exploratory Data Analysis (EDA)](#3-exploratory-data-analysis-eda)
4. [Data Preprocessing & Augmentation](#4-data-preprocessing--augmentation)
5. [Custom CNN Architecture Design](#5-custom-cnn-architecture-design)
6. [Pre-trained Model Setup (Transfer Learning)](#6-pre-trained-model-setup-transfer-learning)
7. [Training Pipeline](#7-training-pipeline)
8. [Hyperparameter Experimentation](#8-hyperparameter-experimentation)
9. [Evaluation & Metrics](#9-evaluation--metrics)
10. [Experimental Analysis & Discussion](#10-experimental-analysis--discussion)
11. [Project Structure](#11-project-structure)

---

## 1. Environment Setup

### 1.1 Install Python Dependencies

Create a virtual environment, activate it, then install dependencies.

**Windows (PowerShell)**

```
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Now pick **one** framework option below.

**Option A: TensorFlow (Keras)**

```
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn opencv-python kaggle
```

**Option B: PyTorch**

```
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn opencv-python kaggle
```

### 1.2 GPU Configuration

- Verify GPU availability: `tf.config.list_physical_devices('GPU')` (TensorFlow) or `torch.cuda.is_available()` (PyTorch).
- If no local GPU, use **Google Colab** (free T4 GPU) or **Kaggle Notebooks** (free P100 GPU).
- Enable mixed precision training for faster computation if GPU memory is limited.

### 1.3 Kaggle API Setup (for downloading data)

1. Go to kaggle.com > Account > Create New API Token. This downloads `kaggle.json`.
2. Place `kaggle.json` in `~/.kaggle/` (Linux/Mac) or `C:\Users\<user>\.kaggle\` (Windows).
3. Run: `kaggle datasets download -d paultimothymooney/chest-xray-pneumonia` or download manually from the Kaggle page.

---

## 2. Dataset Acquisition & Organization

### 2.1 Recommended Datasets

| Dataset | Link | Classes |
|---------|------|---------|
| Chest X-Ray Pneumonia | https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia | Normal, Pneumonia |
| Chest X-Ray COVID-19 Pneumonia | https://www.kaggle.com/datasets/prashant268/chest-xray-covid19-pneumonia | Normal, Pneumonia, COVID-19 |

### 2.2 Expected Folder Structure After Download

```
data/
  chest_xray/
    train/
      NORMAL/
        IM-0001.jpeg
        ...
      PNEUMONIA/
        person1_bacteria_1.jpeg
        ...
    val/
      NORMAL/
      PNEUMONIA/
    test/
      NORMAL/
      PNEUMONIA/
```

### 2.3 Steps

1. Download and extract the dataset into a `data/` folder at the project root.
2. Verify the folder structure matches the above layout.
3. Count images per class per split to check for class imbalance.
4. If the validation set is too small (the Mooney dataset has only 16 val images), consider re-splitting: take ~15-20% of training data as validation. Use `sklearn.model_selection.train_test_split` with `stratify` to keep class proportions.

---

## 3. Exploratory Data Analysis (EDA)

Perform the following **before** any modeling work:

### 3.1 Dataset Statistics

- Print total number of images per class per split (train/val/test).
- Create a **bar chart** showing class distribution across splits.
- Identify and document any class imbalance (e.g., Pneumonia often has ~3x more images than Normal).

### 3.2 Sample Image Visualization

- Display a **grid of 3x3 or 4x4 sample images** from each class.
- Show both Normal and Pneumonia examples side by side.
- Display image dimensions (height, width, channels) for a handful of images to check consistency.

### 3.3 Image Properties

- Plot a histogram of image heights and widths to understand size variation.
- Check if images are grayscale or RGB (some X-ray datasets are grayscale stored as 3-channel).
- Note any corrupted or zero-byte images and remove them.

---

## 4. Data Preprocessing & Augmentation

### 4.1 Data Normalization / Standardization

Try **both** approaches and compare:

| Technique | How | When to Use |
|-----------|-----|-------------|
| **Min-Max Normalization** | Divide pixel values by 255.0 to scale to [0, 1] | General purpose, works well for custom CNNs |
| **Standardization** | Subtract ImageNet mean, divide by ImageNet std (per-channel) | Required for pre-trained models (ResNet, VGG, etc.) |

### 4.2 Image Resizing

- Resize all images to a fixed size: **224x224** (standard for pre-trained models) or **150x150** (lighter for custom CNN).
- Use bilinear or bicubic interpolation.

### 4.3 Data Augmentation (Training Set Only)

Apply augmentations only to the **training** set. Never augment validation/test data.

| Augmentation | Parameter Range | Purpose |
|-------------|-----------------|---------|
| **Rotation** | -20 to +20 degrees | Handle orientation variation |
| **Horizontal Flip** | True/False | Simulate mirrored views |
| **Zoom** | 0.8 to 1.2 | Simulate different distances |
| **Width/Height Shift** | 0.1 to 0.2 | Handle off-center images |
| **Brightness Adjustment** | 0.8 to 1.2 | Handle exposure variation |
| **Shear** | 0.1 to 0.2 | Handle skewed images |

**Implementation Options:**

- **TensorFlow/Keras:** Use `ImageDataGenerator` or `tf.keras.layers` preprocessing layers (`RandomFlip`, `RandomRotation`, etc.)
- **PyTorch:** Use `torchvision.transforms.Compose` with `RandomHorizontalFlip`, `RandomRotation`, etc.

### 4.4 Handling Class Imbalance

- Option A: Use `class_weight` parameter during training (compute weights inversely proportional to class frequency).
- Option B: Oversample the minority class using augmentation.
- Option C: Use focal loss instead of cross-entropy.

---

## 5. Custom CNN Architecture Design

### 5.1 Architecture Guidelines

Design your own CNN from scratch. A good starting architecture:

```
Input (224x224x3)
  -> Conv2D(32, 3x3) -> BatchNorm -> ReLU -> MaxPool(2x2)
  -> Conv2D(64, 3x3) -> BatchNorm -> ReLU -> MaxPool(2x2)
  -> Conv2D(128, 3x3) -> BatchNorm -> ReLU -> MaxPool(2x2)
  -> Conv2D(256, 3x3) -> BatchNorm -> ReLU -> MaxPool(2x2)
  -> GlobalAveragePooling2D
  -> Dense(256) -> ReLU -> Dropout(0.5)
  -> Dense(1) -> Sigmoid   (binary)
  OR Dense(num_classes) -> Softmax   (multi-class)
```

### 5.2 Key Design Decisions

- **Activation:** Use ReLU for hidden layers. Use Sigmoid (binary) or Softmax (multi-class) for the output.
- **Batch Normalization:** Add after each Conv2D layer to stabilize and speed up training.
- **Pooling:** Use MaxPooling to reduce spatial dimensions. Consider GlobalAveragePooling before the dense layers (reduces parameters vs Flatten).
- **Padding:** Use `same` padding to preserve spatial dimensions through convolutions.

### 5.3 Print Model Summary

- Use `model.summary()` to display the architecture, output shapes, and total parameter count.
- Verify the model compiles without errors before training.

---

## 6. Pre-trained Model Setup (Transfer Learning)

### 6.1 Models to Compare

Use **at least 2-3** of the following:

| Model | Parameters | Notes |
|-------|-----------|-------|
| **VGG16** | 138M | Simple architecture, good baseline |
| **ResNet50** | 25M | Skip connections, deeper network |
| **InceptionV3** | 24M | Multi-scale feature extraction |
| **DenseNet121** | 8M | Feature reuse, parameter efficient |
| **EfficientNetB0** | 5M | Best accuracy-efficiency tradeoff |
| **MobileNetV2** | 3.4M | Lightweight, fast inference |

### 6.2 Transfer Learning Steps

1. **Load the pre-trained model** with `weights='imagenet'` and `include_top=False`.
2. **Freeze the base model layers** initially (`layer.trainable = False`).
3. **Add custom classification head:**
   - GlobalAveragePooling2D
   - Dense(256, activation='relu')
   - Dropout(0.5)
   - Dense(1, activation='sigmoid') or Dense(num_classes, activation='softmax')
4. **Train only the classification head** for 5-10 epochs.
5. **Fine-tune:** Unfreeze the last few layers of the base model, reduce learning rate (e.g., 1e-5), and train for more epochs.

### 6.3 Important Notes

- Pre-trained models expect specific input preprocessing (e.g., `tf.keras.applications.resnet50.preprocess_input`). Use the correct one for each model.
- Input size should be **224x224** for most models (299x299 for InceptionV3).

---

## 7. Training Pipeline

### 7.1 Loss Function

- **Binary classification:** `binary_crossentropy` with sigmoid output.
- **Multi-class:** `categorical_crossentropy` with softmax output.

### 7.2 Optimizer

- Start with **Adam** optimizer (adaptive learning rate).
- Also experiment with **SGD with momentum** (0.9) for comparison.

### 7.3 Callbacks to Implement

| Callback | Purpose | Configuration |
|----------|---------|---------------|
| **EarlyStopping** | Stop training when val_loss stops improving | `monitor='val_loss', patience=5-10, restore_best_weights=True` |
| **ModelCheckpoint** | Save the best model weights | `monitor='val_loss', save_best_only=True` |
| **ReduceLROnPlateau** | Reduce learning rate when plateauing | `monitor='val_loss', factor=0.5, patience=3` |
| **TensorBoard** | Visualize training logs (optional) | `log_dir='logs/'` |

### 7.4 Training Code Outline

1. Compile the model with optimizer, loss, and metrics (`accuracy`).
2. Call `model.fit()` with training data, validation data, epochs, batch size, callbacks, and `class_weight` if using.
3. Store the training history object for plotting later.

---

## 8. Hyperparameter Experimentation

This is the **core** of the assignment. You must systematically vary hyperparameters and record the impact.

### 8.1 Experiments to Run

Create a table/log for each experiment. Change **one variable at a time** while keeping others constant.

#### Experiment 1: Batch Size

| Run | Batch Size | Val Accuracy | Val Loss | Notes |
|-----|-----------|-------------|----------|-------|
| 1   | 16        |             |          |       |
| 2   | 32        |             |          |       |
| 3   | 64        |             |          |       |

#### Experiment 2: Learning Rate

| Run | Learning Rate | Val Accuracy | Val Loss | Notes |
|-----|--------------|-------------|----------|-------|
| 1   | 0.0001       |             |          |       |
| 2   | 0.001        |             |          |       |
| 3   | 0.01         |             |          |       |

#### Experiment 3: Dropout Ratio

| Run | Dropout | Val Accuracy | Val Loss | Notes |
|-----|---------|-------------|----------|-------|
| 1   | 0.25    |             |          |       |
| 2   | 0.5     |             |          |       |
| 3   | 0.75    |             |          |       |

#### Experiment 4: Early Stopping Patience

| Run | Patience | Final Epoch | Val Accuracy | Notes |
|-----|----------|-------------|-------------|-------|
| 1   | 3        |             |             |       |
| 2   | 5        |             |             |       |
| 3   | 10       |             |             |       |

#### Experiment 5: L1/L2 Regularization

| Run | Type | Lambda | Val Accuracy | Val Loss | Notes |
|-----|------|--------|-------------|----------|-------|
| 1   | None | 0      |             |          |       |
| 2   | L2   | 0.001  |             |          |       |
| 3   | L2   | 0.01   |             |          |       |
| 4   | L1   | 0.001  |             |          |       |

#### Experiment 6: Data Augmentation

| Run | Augmentation | Val Accuracy | Val Loss | Notes |
|-----|-------------|-------------|----------|-------|
| 1   | None        |             |          |       |
| 2   | Basic (flip + rotation) |  |          |       |
| 3   | Full (flip + rotation + zoom + shift + shear) | | | |

#### Experiment 7: Training Dataset Size

| Run | Train Size (%) | Val Accuracy | Notes |
|-----|---------------|-------------|-------|
| 1   | 25%           |             |       |
| 2   | 50%           |             |       |
| 3   | 75%           |             |       |
| 4   | 100%          |             |       |

### 8.2 How to Implement This Efficiently

- Write a **training function** that accepts hyperparameters as arguments and returns the history + metrics.
- Use a loop or dictionary of configs to run experiments sequentially.
- Save results to a Pandas DataFrame and export as CSV for reference.

---

## 9. Evaluation & Metrics

After training, evaluate **on the test set** (never on train or val).

### 9.1 Generate Predictions

```python
y_pred_proba = model.predict(test_data)         # probabilities
y_pred = (y_pred_proba > 0.5).astype(int)       # binary threshold
```

### 9.2 Required Metrics (with code approach)

#### a. Confusion Matrix

- Use `sklearn.metrics.confusion_matrix` and `ConfusionMatrixDisplay`.
- Plot as a heatmap using `seaborn.heatmap` or the built-in display.
- Label axes clearly: "Predicted" vs "Actual", with class names "Normal" / "Pneumonia".

#### b. Accuracy

- Use `sklearn.metrics.accuracy_score(y_true, y_pred)`.
- Also report it from training history: `history.history['val_accuracy']`.

#### c. Precision & Recall

- Use `sklearn.metrics.precision_score` and `recall_score`.
- For medical imaging, **recall is critical** (missing a pneumonia case is worse than a false alarm).
- Report for both classes using `classification_report`.

#### d. F1-Score

- Use `sklearn.metrics.f1_score`.
- F1 = harmonic mean of precision and recall. Important when classes are imbalanced.

#### e. AUC-ROC

- Use `sklearn.metrics.roc_curve` and `auc` to compute.
- **Plot the ROC curve** with the diagonal baseline.
- Report the AUC value on the plot.

### 9.3 Comparison Table

Create a final comparison table:

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|-------|----------|-----------|--------|----------|---------|
| Custom CNN |     |           |        |          |         |
| VGG16      |     |           |        |          |         |
| ResNet50   |     |           |        |          |         |
| ...        |     |           |        |          |         |

---

## 10. Experimental Analysis & Discussion

### 10.1 Required Visualizations

1. **Training vs Validation Loss curves** - plot for each experiment to show convergence.
2. **Training vs Validation Accuracy curves** - plot for each experiment.
3. **Sample predictions** - show a grid of test images with their true label, predicted label, and confidence score. Highlight misclassifications in red.
4. **Comparison bar charts** - accuracy/F1/AUC across different models and hyperparameter settings.

### 10.2 Discussion Points to Address

#### Overfitting vs Underfitting

- **Overfitting signs:** Training accuracy keeps increasing but validation accuracy plateaus or drops. Large gap between train and val loss.
- **Underfitting signs:** Both training and validation accuracy remain low. Model is too simple.
- Discuss which regularization techniques (dropout, L2, data augmentation, early stopping) helped reduce overfitting and by how much.

#### Generalization Capability

- Compare validation accuracy vs test accuracy. A small gap means good generalization.
- Discuss how data augmentation and regularization improved generalization.
- Mention how training dataset size affected generalization (Experiment 7).

#### Hyperparameter Tuning Observations

For each hyperparameter experiment, write 2-3 sentences explaining:
- What happened when you increased/decreased the value.
- What the optimal value was and why.
- Any unexpected behaviors.

#### Custom CNN vs Pre-trained Models

- Discuss why pre-trained models likely outperform the custom CNN (transfer learning from ImageNet features).
- Discuss the tradeoff between model complexity and performance.
- Mention training time differences.

---

## 11. Project Structure

```
Assignment 1/
  README.md                  # This file
  model.ipynb                # Main notebook with all code, experiments, and analysis
  data/                      # Dataset (not committed to version control)
    chest_xray/
      train/
      val/
      test/
  saved_models/              # Saved model weights (.h5 or .pth)
  results/                   # Exported CSV results, plots (optional)
```

---

## Step-by-Step Execution Checklist

Use this checklist to track your progress:

- [ ] **Step 1:** Set up environment, install packages, verify GPU
- [ ] **Step 2:** Download dataset, organize into train/val/test, verify class counts
- [ ] **Step 3:** EDA - plot class distribution, display sample images, check image properties
- [ ] **Step 4:** Implement data preprocessing (resize, normalize) and augmentation pipeline
- [ ] **Step 5:** Design and build custom CNN architecture, print model summary
- [ ] **Step 6:** Train custom CNN with baseline hyperparameters, plot loss/accuracy curves
- [ ] **Step 7:** Set up 2-3 pre-trained models with transfer learning, train them
- [ ] **Step 8:** Run hyperparameter experiments (batch size, LR, dropout, etc.), log all results
- [ ] **Step 9:** Run dataset size experiment
- [ ] **Step 10:** Evaluate all models on the test set - confusion matrix, accuracy, precision, recall, F1, AUC-ROC
- [ ] **Step 11:** Create comparison tables and visualization plots
- [ ] **Step 12:** Write analysis - overfitting/underfitting, generalization, hyperparameter observations
- [ ] **Step 13:** Display sample predictions with true/predicted labels
- [ ] **Step 14:** Review notebook, clean up code, add markdown explanations between cells
- [ ] **Step 15:** Final run - Restart kernel and run all cells to ensure everything works end-to-end

---

## Tips

- **Always set a random seed** (`tf.random.set_seed(42)`, `np.random.seed(42)`) for reproducibility.
- **Use `verbose=1`** during training to monitor progress.
- **Save model weights** after each experiment so you don't lose progress.
- **Use markdown cells** in the notebook to separate sections and explain your reasoning.
- **Start simple** - get a basic pipeline working first, then add complexity.
- **Time management** - pre-trained models can take a long time to fine-tune. Start them early.
"# image-classification" 
