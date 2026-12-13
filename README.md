# Agri Vision

**Rice Leaf Disease Detection Web Application** powered by **MobileNetV2** transfer learning, **TensorFlow/Keras**, **Flask**, and **Tailwind CSS** — achieving **95.36% validation accuracy** across four rice leaf conditions while providing organic treatment recommendations aligned with **UN SDG 2 (Zero Hunger)**.

![Python](https://img.shields.io/badge/Python-3.10+-18181B?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19-18181B?style=flat-square&logo=tensorflow&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1-18181B?style=flat-square&logo=flask&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-UI-18181B?style=flat-square&logo=tailwindcss&logoColor=white)
![Validation Accuracy](https://img.shields.io/badge/Val_Accuracy-95.36%25-16A34A?style=flat-square)
![License: MIT](https://img.shields.io/badge/License-MIT-18181B?style=flat-square)

---

## Overview

Early identification of rice plant diseases helps farmers prevent yield loss while reducing reliance on harsh chemical pesticides. **Agri Vision** lets users upload a photo of a rice leaf through a responsive web interface and immediately returns:

- **Predicted Disease Class** (`Healthy`, `Brown_Spot`, `Leaf_Blast`, or `Tungro`)
- **Confidence Score** (%)
- **Organic Treatment Recommendations** tailored to the detected condition (supporting sustainable agriculture under SDG 2)

---

## Inference Pipeline

```mermaid
flowchart LR
    U["Leaf Image Upload"] --> F["Flask POST /predict"]
    F --> P["Pillow Resize (224x224 RGB)"]
    P --> M["MobileNetV2 Model"]
    M --> R["Class · Confidence · Organic Advice"]
```

---

## Model Architecture & Training

Defined in [`train.py`](./train.py):

| Component | Configuration |
| :--- | :--- |
| **Backbone** | `MobileNetV2` (ImageNet weights, `include_top=False`, frozen base) |
| **Input Resolution** | `224 × 224 × 3` RGB |
| **Data Augmentation** | `RandomFlip("horizontal_and_vertical")`, `RandomRotation(0.2)`, `RandomZoom(0.2)`, `RandomContrast(0.1)` |
| **Classification Head** | `GlobalAveragePooling2D` → `Dense(128, ReLU)` → `Dropout(0.5)` → `Dense(4, Softmax)` |
| **Optimizer & Loss** | `Adam (lr=1e-3)` · `CategoricalCrossentropy` |
| **Dataset Split** | 80% Training / 20% Validation (`seed=42`, `batch_size=32`) |
| **Callbacks** | `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)` · `ModelCheckpoint(monitor="val_accuracy")` |
| **Validation Accuracy** | **95.36%** |

### Detectable Classes

| Class | Focus of Organic Recommendation |
| :--- | :--- |
| `Healthy` | Maintain routine organic fertilization and crop rotation. |
| `Brown_Spot` | Botanical fungicide (neem leaf / clove extract), proper field drainage, and compost. |
| `Leaf_Blast` | Reduce excess nitrogen fertilizer; apply *Trichoderma sp.* bio-agent or galangal extract. |
| `Tungro` | Remove infected plants early and control green leafhopper vectors with soursop/garlic botanical pesticide. |

---

## Project Structure

```text
agri_vision/
├── app.py                   # Flask server, preprocessing, lazy model loading & /predict API
├── train.py                 # MobileNetV2 transfer-learning training pipeline
├── agri_vision_model.h5     # Pre-trained Keras model weights
├── class_names.txt          # Class label ordering synced with training output
├── requirements.txt         # Pinned Python dependencies
└── templates/
    └── index.html           # Responsive web UI styled with Tailwind CSS
```

---

## API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the Agri Vision web application (`templates/index.html`). |
| `/predict` | `POST` | Accepts a `multipart/form-data` image field named `file` (`png`, `jpg`, `jpeg`, `webp`, `bmp`, max 16 MB) and returns classification results. Uploaded files are deleted immediately after inference. |

### Sample Response (`POST /predict`)

```json
{
  "predicted_class": "Brown_Spot",
  "confidence_score": "96.42%",
  "recommendation": "Gunakan fungisida nabati (ekstrak daun mimba atau cengkeh). Pastikan drainase air sawah baik dan gunakan pupuk kompos."
}
```

---

## Getting Started

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/sinatriohappy/agri_vision.git
cd agri_vision

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Web Application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

### Or Run with Docker

```bash
docker build -t agri-vision .
docker run -p 5000:5000 agri-vision
```

### Running Tests

```bash
pytest -v tests/test_app.py
```

### 3. Retraining the Model *(Optional)*

Place labeled class folders (`Brown_Spot/`, `Healthy/`, `Leaf_Blast/`, `Tungro/`) inside a `dataset/` directory at the project root, then run:

```bash
python train.py
```

The script automatically saves the best checkpoint to `agri_vision_model.h5` and exports class ordering to `class_names.txt`.

---

## Development Team

Built as an Informatics Capstone Project at **Universitas Kristen Duta Wacana (UKDW)**:

- **Sinatrio Happy Triaji**
- **Stefanus Westin G.M.**
- **Giovanni Albert Harjanto**
