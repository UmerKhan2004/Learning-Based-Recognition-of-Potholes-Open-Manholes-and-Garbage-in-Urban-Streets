# Learning-Based-Recognition-of-Potholes-Open-Manholes-and-Garbage-in-Urban-Streets

An AI-powered computer vision system designed to detect and classify urban road hazards using deep learning. The system uses **MobileNetV2 Transfer Learning** to identify potential hazards from road images and provides a foundation for automated urban infrastructure monitoring.

## 📌 Project Overview

Road hazards such as potholes, open manholes, and garbage accumulation can create serious safety risks for pedestrians and drivers.

This project uses a Convolutional Neural Network (CNN) with a pretrained MobileNetV2 architecture to classify road images into three categories.

### Supported Hazard Categories

| Class | Description |
|---|---|
| Garbage | Detects garbage accumulation in public areas and roads. |
| Open Manhole | Identifies uncovered or open manholes that may pose safety risks. |
| Pothole | Detects potholes and damaged road surfaces. |

## ✨ Key Features

- **Image Classification:** Classifies road images into three hazard categories.
- **Transfer Learning:** Uses pretrained MobileNetV2 weights from ImageNet.
- **Fine-Tuning:** Unfreezes selected MobileNetV2 layers to improve task-specific learning.
- **Model Evaluation:** Evaluates performance using accuracy, precision, recall, and F1-score.
- **Confusion Matrix:** Visualizes classification performance across all categories.
- **Training Visualization:** Generates training and validation accuracy/loss curves.
- **Grad-CAM Explainability:** Generates heatmaps to highlight image regions influencing model predictions.
- **Web Application:** Flask-based interface for interacting with the trained model.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow / Keras | Deep learning and model training |
| MobileNetV2 | Pretrained CNN architecture |
| NumPy | Numerical operations |
| Matplotlib | Training graphs and visualizations |
| Scikit-learn | Model evaluation metrics |
| Pillow | Image processing |
| Flask | Web application backend |
| OpenCV | Computer vision utilities |

## 🧠 Model Architecture

The project uses MobileNetV2 with ImageNet pretrained weights as its feature extraction backbone.

The original classification head is replaced with a custom classification head.

**Architecture:**

1. Input Image: 224 × 224 × 3
2. MobileNetV2 Feature Extractor
3. Global Average Pooling 2D
4. Dropout (0.3)
5. Dense Layer (128 neurons, ReLU)
6. Dropout (0.3)
7. Output Layer (3 neurons, Softmax)

### Training Strategy

The model is trained in two phases:

**Phase 1 – Feature Extraction**
- Load MobileNetV2 with ImageNet weights.
- Freeze the pretrained base model.
- Train the custom classification head.

**Phase 2 – Fine-Tuning**
- Unfreeze the last 30 layers of MobileNetV2.
- Recompile the model with a lower learning rate.
- Continue training to adapt pretrained features to urban hazard images.

The best model is saved based on validation accuracy.

## 📁 Project Structure

```text
hazard_detection/
│
├── dataset/
│   ├── train/
│   │   ├── garbage/
│   │   ├── open_manhole/
│   │   └── pothole/
│   │
│   ├── val/
│   │   ├── garbage/
│   │   ├── open_manhole/
│   │   └── pothole/
│   │
│   └── test/
│       ├── garbage/
│       ├── open_manhole/
│       └── pothole/
│
├── evaluation/
│   ├── evaluation.py
│   ├── confusion_matrix.png
│   ├── classification_report.txt
│   ├── evaluation_results.txt
│   └── gradcam/
│
├── templates/
│   └── index.html
│
├── static/
│
├── train_model.py
├── app.py
├── best_model.h5
├── class_indices.json
├── training_results.png
│
└── README.md
```

*Note: Model files, evaluation outputs, and dataset directories are generated or prepared during project execution. The dataset and trained model may need to be downloaded or generated separately.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/hazard_detection.git
```

Navigate into the project directory:

```bash
cd hazard_detection
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
```

```bash
pip install tensorflow numpy matplotlib scikit-learn pillow opencv-python flask
```

## 📂 Dataset Preparation

Organize your image dataset into three separate directories:

- `train/` – Images used to train the model.
- `val/` – Images used to monitor validation performance.
- `test/` – Independent images used for final evaluation.

Each directory must contain the same three class folders:

```text
garbage/
open_manhole/
pothole/
```

**Important:** The test dataset must contain unseen images that were not used during training or validation. This helps provide a more reliable estimate of model performance.

## 🚀 How to Run

Execute the following scripts in order from the project root directory.

### Step 1: Train the Model

```bash
python train_model.py
```

This script:

- Loads the training and validation datasets.
- Initializes MobileNetV2 with pretrained ImageNet weights.
- Trains the custom classification head.
- Performs fine-tuning.
- Saves the best model as `best_model.h5`.
- Saves class mappings in `class_indices.json`.
- Generates training visualizations in `training_results.png`.

### Step 2: Evaluate the Model

After training, run:

```bash
python evaluation/evaluation.py
```

The evaluation script uses the independent test dataset to calculate:

- Overall accuracy
- Per-class precision
- Per-class recall
- Per-class F1-score
- Confusion matrix
- Grad-CAM heatmaps

Generated evaluation results are saved inside the `evaluation/` directory.

### Step 3: Run the Web Application

```bash
python app.py
```

Open your browser and navigate to:

```text
http://localhost:5000
```

The Flask application provides the interface for using the trained hazard classification model.

## 📊 Model Evaluation

The model is evaluated using the following metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall classification correctness. |
| Precision | Measures how many predicted instances of a class are correct. |
| Recall | Measures how many actual instances of a class are correctly identified. |
| F1-Score | Balances precision and recall. |
| Confusion Matrix | Shows correct and incorrect predictions across classes. |

### Training and Validation Curves

The training script generates accuracy and loss visualizations to monitor the learning process and identify potential overfitting.

### Grad-CAM Visualization

Gradient-weighted Class Activation Mapping (Grad-CAM) is used to visualize the image regions that contribute to the model's prediction.

This helps interpret whether the model is focusing on relevant hazard-related regions.

## 🔮 Future Improvements

- Expand the dataset with more diverse road and environmental conditions.
- Improve performance on challenging images and varying lighting conditions.
- Add real-time hazard detection through camera input.
- Integrate GPS coordinates for hazard location reporting.
- Develop a centralized dashboard for monitoring detected hazards.
- Compare MobileNetV2 against additional CNN architectures.
- Deploy the application to a cloud platform.

## 🎯 Project Objective

The primary objective of this project is to demonstrate how deep learning and computer vision can contribute to smarter urban infrastructure monitoring by automating the identification of common road hazards.

## 👨‍💻 Contributors

**Project:** Urban Hazard Detection System

**Domain:** Artificial Intelligence | Deep Learning | Computer Vision

**Model:** MobileNetV2 Transfer Learning

---

*Developed as an academic machine learning project.*
