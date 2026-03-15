# Chest X-Ray Pneumonia Detection (Deep CNNs & Transfer Learning)

Chest X-ray image classification project (Normal vs Pneumonia) using a custom CNN and ImageNet pre-trained models (VGG16, ResNet50, DenseNet121) with extensive hyperparameter analysis.

---

## Overview

- **Goal**: Automatically classify chest X-ray images as **Normal** or **Pneumonia**.
- **Dataset**: Kaggle *Chest X-Ray Pneumonia* dataset by Mooney.
- **Approach**:
  - Custom 4-block CNN implemented in **PyTorch**.
  - Transfer learning with **VGG16**, **ResNet50**, and **DenseNet121**.
  - Systematic ablation study on batch size, learning rate, dropout, L2 regularization, early stopping patience, data fraction, and augmentation.
- **Key Result**: VGG16 achieves **94.88% accuracy** and **0.984 AUC-ROC**, outperforming all custom CNN variants.

---

## Project Structure

```text
Assignment 1/
  README.md          # Project documentation (this file)
  model.ipynb        # Main notebook with code, experiments, and analysis
  data/              # Dataset (NOT tracked by Git)
    chest_xray/
      train/
      val/
      test/
  saved_models/      # Saved model weights/checkpoints
  results/           # CSV logs, plots, and figures
```

---

## Environment Setup

### 1. Create and activate virtual environment (Windows PowerShell)

```bash
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. Install dependencies

This project uses **PyTorch**:

```bash
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn opencv-python kaggle
```

Install a CUDA-enabled PyTorch build from the official website if you have a GPU.

---

## Dataset

- **Source**: Kaggle `Chest X-Ray Images (Pneumonia)` (`paultimothymooney/chest-xray-pneumonia`).
- **Download options**:
  - Direct download from the Kaggle web UI, or
  - Via Kaggle API after placing `kaggle.json` in `C:\Users\<user>\.kaggle\`.

Place the extracted data under `data/chest_xray/` and (optionally) re-split using a stratified 70/15/15 train/val/test split as described in the notebook.

---

## How to Run

1. **Clone the repository**

```bash
git clone <your-repo-url>.git
cd "Assignment 1"
```

2. **Create & activate virtual environment, install dependencies**
- Follow the steps in **Environment Setup** above.

3. **Prepare the dataset**
- Download the Kaggle dataset and put it under `data/chest_xray/`.
- Ensure the directory contains `train/`, `val/`, and `test/` subfolders (see notebook for exact splitting logic).

4. **Open the notebook**
- Launch Jupyter or VS Code:

```bash
jupyter notebook model.ipynb
```

5. **Run the experiments**
- Run all cells in `model.ipynb` to:
  - Perform EDA.
  - Train the custom CNN.
  - Train and fine-tune VGG16, ResNet50, DenseNet121.
  - Execute hyperparameter experiments.
  - Generate evaluation metrics and plots.

---

## Models and Experiments

- **Custom CNN**:
  - Four convolutional blocks with BatchNorm, ReLU, MaxPool.
  - Adaptive global average pooling + fully connected classifier with dropout.
- **Transfer learning models**:
  - VGG16, ResNet50, DenseNet121 loaded with ImageNet weights.
  - Final classifier layers replaced with a 2-class head.
  - Two-phase training: frozen backbone → partial fine-tuning.
- **Hyperparameters studied**:
  - Batch size, learning rate, dropout, L2 weight decay, early stopping patience.
  - Data augmentation intensity.
  - Training dataset fraction (25–100%).

All experiment logs, metrics, and plots are stored in `results/` (if enabled in the notebook).

---

## Results (Summary)

- **Best transfer model**: VGG16
  - Accuracy: **94.88%**
  - AUC-ROC: **0.984**
- **Best custom CNN configuration**:
  - Accuracy: **94.08%**
  - Strong performance but slightly below VGG16.
- Detailed confusion matrices, ROC curves, and metric tables are generated in `model.ipynb`.

---

## Reproducibility

- Random seeds (NumPy, PyTorch) are fixed in the notebook.
- Class weights are used to mitigate class imbalance.
- All training and evaluation steps are documented in `model.ipynb`.

---

## Citation

If you use this work or build upon it, please consider citing the original dataset and mentioning this repository:

- **Dataset**: Mooney, P. *Chest X-Ray Images (Pneumonia)*. Kaggle.
- **Project**: Hammad Zahid, *Chest X-Ray Pneumonia Detection Using Deep CNNs and Transfer Learning*.

---

## License

Specify your preferred license here (e.g., MIT, Apache-2.0) before pushing to GitHub.
"# image-classification" 
