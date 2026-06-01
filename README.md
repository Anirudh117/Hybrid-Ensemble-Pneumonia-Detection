# Hybrid-Ensemble-Pneumonia-Detection

> Published Research Project | Deep Learning for Medical Image Analysis | Transfer Learning | Ensemble Learning

## Overview

Pneumonia is a potentially life-threatening respiratory disease that requires early and accurate diagnosis. This project presents a Hybrid Ensemble Deep Learning framework for automated pneumonia detection from chest X-ray images.

The proposed approach combines the strengths of multiple deep learning architectures, including fine-tuned transfer learning models, to improve classification performance and diagnostic reliability.

This repository contains the implementation, evaluation pipeline, trained models, and experimental results associated with the published research work.

---

## Research Publication

### A FINE-TUNED RESNET-50 APPROACH FOR ENHANCED PNEUMONIA CLASSIFICATION

This work has been published as a research paper and forms the foundation of the hybrid ensemble framework implemented in this repository.

**Author:** M. Anirudhan

**Research Area:** Medical Imaging, Deep Learning, Machine Learning, Artificial Intelligence, Computer Vision,X-ray imaging ,Convolutional neural networks

**Publisher:** IEEE

📄 Paper: https://ieeexplore.ieee.org/xpl/conhome/11521060/proceeding

DOI: 10.1109/AIMLA67915.2026

---

## Key Features

- Hybrid Ensemble Deep Learning Architecture
- Fine-Tuned ResNet50 Model
- MobileNetV2-Based Feature Learning
- CNN-Based Baseline Models
- Transfer Learning Techniques
- Chest X-Ray Image Classification
- Confusion Matrix Evaluation
- Performance Comparison Across Models
- Medical AI Research Application

---

## Dataset

The project utilizes the widely used Chest X-Ray Pneumonia Dataset.

Dataset Classes:

- Normal
- Pneumonia

Dataset Structure:

```
train/
test/
val/
```

Dataset Source:

https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

---

## Model Architecture

The Hybrid Ensemble Framework integrates predictions from multiple deep learning models:

- Fine-Tuned ResNet50
- MobileNetV2
- Custom CNN Models

The ensemble combines model outputs to improve robustness and classification accuracy.

### Workflow

1. Data Preprocessing
2. Data Augmentation
3. Model Training
4. Fine-Tuning
5. Ensemble Prediction
6. Performance Evaluation

---

## Repository Structure

```
Hybrid-Ensemble-Pneumonia-Detection/
│
├── Results/
│   ├── cm_hybrid_test.png
│   ├── cm_mobilenet_test.png
│   ├── cm_resnet50_test.png
│   └── ...
│
├── compare_models.py
├── evaluation.py
├── train_ensemble_models.py
├── show_results.py
│
├── mobilenet_v2.pth
│
├── README.md
├── LICENSE
└── .gitignore
```

---

## Experimental Results

The proposed Hybrid Ensemble Model demonstrated superior performance compared to individual baseline models.

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

### Sample Results

| Model | Accuracy |
|---------|---------|
| Simple CNN | XX.XX% |
| MobileNetV2 | XX.XX% |
| ResNet50 | XX.XX% |
| Hybrid Ensemble | XX.XX% |

> Replace XX.XX with your actual experimental results.

---

## Confusion Matrices

### Hybrid Ensemble Model

![Hybrid Confusion Matrix](Results/cm_hybrid_test.png)

### ResNet50

![ResNet50 Confusion Matrix](Results/cm_resnet50_test.png)

### MobileNetV2

![MobileNetV2 Confusion Matrix](Results/cm_mobilenet_test.png)

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Anirudh117/Hybrid-Ensemble-Pneumonia-Detection.git
cd Hybrid-Ensemble-Pneumonia-Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Project

Train Models:

```bash
python train_ensemble_models.py
```

Evaluate Models:

```bash
python evaluation.py
```

Compare Model Performance:

```bash
python compare_models.py
```

Display Results:

```bash
python show_results.py
```

---

## Technologies Used

- Python
- PyTorch
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-Learn
- OpenCV

---

## Research Contributions

- Development of a Hybrid Ensemble Framework for Pneumonia Detection
- Fine-Tuning of ResNet50 for Medical Image Classification
- Comparative Evaluation of Multiple Deep Learning Architectures
- Enhanced Diagnostic Performance Through Ensemble Learning
- Application of AI in Healthcare and Medical Imaging

---

## Future Work

- Vision Transformer (ViT) Integration
- Explainable AI (Grad-CAM)
- Multi-Disease Classification
- Clinical Deployment Pipeline
- Web-Based Diagnostic Interface

---

## Author

### M. Anirudhan

Data Science Student | AI & Machine Learning Researcher

- Deep Learning
- Computer Vision
- Medical AI
- Research & Development

LinkedIn:
https://www.linkedin.com/in/anirudhan-m-42a4ab27a/

---

### Citation

```bibtex
@inproceedings{anirudhan2026pneumonia,
  author={M. Anirudhan},
  title={A Fine-Tuned ResNet-50 Approach for Enhanced Pneumonia Classification},
  booktitle={International Conference on Artificial Intelligence and Machine Learning Applications (AIMLA)},
  year={2026},
  publisher={IEEE},
  doi={10.1109/AIMLA67915.2026.11522470}
}
```

---

## License

This project is licensed under the MIT License.
