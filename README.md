# 🔢 Handwritten Digit Recognizer — CNN on MNIST

> **Project 3** · Deep Learning · Computer Vision

A Convolutional Neural Network (CNN) trained on the MNIST dataset to recognise handwritten digits (0–9) with **~99% accuracy**.

---

## 📌 Overview

| Property | Details |
|---|---|
| **Task** | Multi-class image classification (10 classes) |
| **Dataset** | MNIST — 70,000 grayscale 28×28 images |
| **Model** | 2-block CNN + Dense head (Keras / TensorFlow) |
| **Test Accuracy** | ≥ 98.5% |
| **Techniques** | Batch Normalization, Dropout, Data Augmentation, EarlyStopping |

---

## 🏗 Model Architecture

```
Input (28×28×1)
  ↓
Conv2D(32) → BN → Conv2D(32) → MaxPool → Dropout(0.25)
  ↓
Conv2D(64) → BN → Conv2D(64) → MaxPool → Dropout(0.25)
  ↓
Flatten → Dense(256) → BN → Dropout(0.5)
  ↓
Dense(10, softmax)   ← output probabilities for digits 0–9
```

---

## 📁 Project Structure

```
digit_recognizer/
├── digit_recognizer.py      # Main training & evaluation script
├── outputs/
│   ├── training_curves.png  # Accuracy & loss over epochs
│   ├── confusion_matrix.png # Per-class performance heatmap
│   └── sample_predictions.png
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install tensorflow scikit-learn matplotlib seaborn numpy

# 2. Train the model (downloads MNIST automatically)
python digit_recognizer.py
```

---

## 📊 Results

| Metric | Score |
|---|---|
| Test Accuracy | **≥ 98.5%** |
| Test Loss | < 0.06 |
| Parameters | ~500K |
| Training Time | ~5 min (CPU) |

---

## 🔑 Key Techniques

- **Data Augmentation** — random rotations, shifts, zooms to reduce overfitting  
- **Batch Normalization** — stabilises and accelerates training  
- **Dropout** — regularisation to prevent overfitting  
- **EarlyStopping + ReduceLROnPlateau** — automatic optimal stopping  

---

## 🧠 Concepts Learned

- Convolutional layers and feature map extraction  
- Pooling for spatial downsampling  
- Softmax for multi-class probability output  
- Effect of data augmentation on generalisation  
- Reading and interpreting confusion matrices  

---

## 📚 References

- [MNIST Database](http://yann.lecun.com/exdb/mnist/)  
- [TensorFlow / Keras Docs](https://www.tensorflow.org)  
- LeCun et al. (1998) — *Gradient-Based Learning Applied to Document Recognition*
