# Chest X-Ray Pneumonia Classifier 🫁

A deep learning model that classifies chest X-ray images as **NORMAL** or **PNEUMONIA** using **MobileNetV2 transfer learning**, with an interactive **Streamlit web demo** and **Grad-CAM explainability**.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange?logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red?logo=streamlit)

---

## 🚀 Features

- **Transfer Learning** — MobileNetV2 pre-trained on ImageNet for high accuracy with limited data
- **Two-Phase Training** — Feature extraction → Fine-tuning for optimal performance
- **Class Balancing** — Automatic class weight computation to handle dataset imbalance
- **Data Augmentation** — Rotation, shift, zoom, brightness, and flip for training robustness
- **Grad-CAM Visualization** — Heatmap overlay showing which regions influence the prediction
- **Interactive Web Demo** — Upload an X-ray and get instant predictions via Streamlit
- **Comprehensive Metrics** — Accuracy, precision, recall, F1-score, confusion matrix

## 📊 Model Architecture

```
MobileNetV2 (ImageNet weights, partially frozen)
    ↓
GlobalAveragePooling2D
    ↓
Dense(256, ReLU) → BatchNorm → Dropout(0.5)
    ↓
Dense(128, ReLU) → BatchNorm → Dropout(0.3)
    ↓
Dense(1, Sigmoid) → Binary Output
```

## 📁 Project Structure

```
├── pneumonia_classifier.py     # Training & evaluation script
├── app.py                      # Streamlit web demo
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── chest_xray/                 # Dataset (not in repo)
│   ├── train/
│   │   ├── NORMAL/
│   │   └── PNEUMONIA/
│   ├── val/
│   └── test/
├── pneumonia_model.keras       # Trained model (generated)
├── training_history.png        # Training curves (generated)
├── confusion_matrix.png        # Confusion matrix (generated)
├── gradcam_sample.png          # Grad-CAM samples (generated)
└── classification_report.txt   # Detailed metrics (generated)
```

## 🛠️ Setup

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/chest-xray-pneumonia-classifier.git
cd chest-xray-pneumonia-classifier
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia) dataset from Kaggle and extract it into the project directory so the structure matches `chest_xray/train/`, `chest_xray/val/`, `chest_xray/test/`.

## 🏋️ Training

```bash
python pneumonia_classifier.py
```

This will:
1. Load and augment the training data
2. Compute class weights for imbalanced dataset
3. **Phase 1**: Train the classification head (MobileNetV2 frozen)
4. **Phase 2**: Fine-tune the top layers of MobileNetV2
5. Save the best model, training curves, confusion matrix, and Grad-CAM samples

### Evaluate a saved model
```bash
python pneumonia_classifier.py --eval
```

## 🌐 Web Demo

After training, launch the interactive web app:
```bash
streamlit run app.py
```

Upload a chest X-ray image to get:
- ✅ Prediction (NORMAL / PNEUMONIA) with confidence score
- 🔬 Grad-CAM heatmap showing which regions influenced the prediction

## 📊 Dataset

| Split | NORMAL | PNEUMONIA | Total |
|-------|--------|-----------|-------|
| Train | 1,342  | 3,876     | 5,218 |
| Val   | 8      | 8         | 16    |
| Test  | 234    | 390       | 624   |

Source: [Kaggle — Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)

## ⚠️ Disclaimer

This project is for **educational and portfolio purposes only**. It is NOT intended for clinical or medical diagnostic use. Always consult a qualified healthcare professional for medical diagnoses.

## 📜 License

This project is open-source under the MIT License.

## 🙏 Acknowledgments

- Dataset: [Paul Mooney (Kaggle)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)
- Pre-trained model: [MobileNetV2 (Google)](https://arxiv.org/abs/1801.04381)
- Grad-CAM: [Selvaraju et al., 2017](https://arxiv.org/abs/1610.02391)
