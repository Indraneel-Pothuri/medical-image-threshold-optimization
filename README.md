# Reducing False Positives and False Negatives in Medical Image Classification

## 📌 Project Overview
This project focuses on improving the reliability of medical image classification by reducing
False Positives (FP) and False Negatives (FN) using threshold optimization techniques on CNN models.

The study uses Chest X-ray images to detect pneumonia and evaluates multiple deep learning models.

---

## 🧠 Models Used
- MobileNetV2
- ResNet18 / ResNet34 / ResNet50
- VGG16

All models are trained independently using transfer learning.

---

## 🎯 Key Contribution
- Prediction probability analysis instead of fixed 0.5 threshold
- ROC curve–based threshold optimization
- F1-score maximization
- Cost-based evaluation:  
  **Cost = 2 × FN + FP** (medical risk-aware metric)

---

## 📊 Results
- Significant reduction in False Positives after threshold optimization
- MobileNetV2 achieved the best balance between FP and FN
- Detailed threshold-wise metrics saved as CSV files

---

## 📁 Project Structure
