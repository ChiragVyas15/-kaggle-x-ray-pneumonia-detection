# 🫁 Chest X-Ray Pneumonia Detection System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.15+](https://img.shields.io/badge/TensorFlow-2.15+-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![DenseNet121](https://img.shields.io/badge/Model-DenseNet121-blue?style=for-the-badge)](https://arxiv.org/abs/1608.06993)

An end-to-end Deep Learning and Explainable AI (XAI) application for detecting **Pneumonia** from Chest X-Ray images using a pre-trained **DenseNet-121** architecture, multi-angle view generation (Frontal & Lateral), and **Grad-CAM** visual attention mapping.

---

## 🌟 Project Highlights

- **3-Stage Architecture**:
  1. **Preprocessing & EDA** (`preprocessing.ipynb`): Dataset cleaning, corrupted image detection, metadata extraction, summary statistics, and distribution plots.
  2. **Model Training** (`training_densent.ipynb`): Transfer learning using DenseNet-121, multi-angle frontal & lateral augmentations, learning rate decay, and checkpoint saving (`densenet_pneumonia_model.keras`).
  3. **Testing & Inference** (`testing.ipynb` & `app.py`): Model testing on unseen test samples, multi-view (Frontal + Lateral) projection transforms, and Grad-CAM explainability heatmaps.
- **Explainable AI (Grad-CAM)**: Highlights exact anatomical regions and lung opacities influencing the diagnostic output.
- **Interactive Web Dashboard**: Beautiful dark-themed Streamlit application for drag-and-drop X-ray diagnosis.

---

## 📊 Model Performance

| Metric | Score |
| :--- | :--- |
| **Validation ROC-AUC** | **98.20%** (`0.9820`) |
| **Test Accuracy** | **87.02%** |
| **Test Precision** | **87.41%** |
| **Test Recall (Sensitivity)** | **92.56%** |
| **Test F1-Score** | **89.91%** |

---

## 📂 Repository Structure

```text
├── app.py                            # Interactive Streamlit Web Application
├── preprocessing.ipynb               # Stage 1: Preprocessing & Exploratory Data Analysis
├── training_densent.ipynb            # Stage 2: DenseNet Model Training & Grad-CAM pipeline
├── testing.ipynb                     # Stage 3: Test evaluation & Multi-view Grad-CAM analysis
├── densenet_pneumonia_model.keras    # Trained DenseNet model weights (Keras format)
├── cleaned_dataset.csv               # Cleaned master dataset manifest
├── train_cleaned.csv                 # Cleaned training dataset split
├── val_cleaned.csv                   # Cleaned validation dataset split
├── test_cleaned.csv                  # Cleaned testing dataset split
├── preprocessing_summary.json        # High-level dataset parameters summary
├── densenet_training_history.json    # Model training history metrics
├── requirements.txt                  # Python dependencies
└── README.md                         # Project documentation
```

---

## 🚀 Quick Start & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/kaggle-x-ray-pneumonia-detection.git
cd kaggle-x-ray-pneumonia-detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🌐 Deploying to Streamlit Community Cloud (Free 1-Click Deployment)

1. Push this repository to your GitHub account:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Pneumonia Detection DenseNet & Grad-CAM Web App"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
   git push -u origin main
   ```
2. Go to [share.streamlit.io](https://share.streamlit.io/).
3. Click **"New App"** $\rightarrow$ select your GitHub repository, set `Main file path` to `app.py`.
4. Click **"Deploy!"** — your app will be live on the web!

---

## 🩺 Diagnostic Decision Threshold

- **Positive (+ve / Pneumonia)**: Probability score $p \ge 0.50$
- **Negative (-ve / Normal)**: Probability score $p < 0.50$

---

## 📜 License
This project is open-source under the MIT License.
