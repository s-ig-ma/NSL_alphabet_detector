# 🤟 Nigerian Sign Language (NSL) Alphabet Detector

A real-time sign language detection system that classifies all **26 NSL alphabet hand signs** using **YOLOv8** object detection, deployed on both Streamlit and Hugging Face Spaces.

> Built as a COEN 435 capstone project at Ahmadu Bello University (ABU) Zaria, reimplementing the paper:
> *"Sign-to-Speech for Sign Language Understanding: A Case Study of Nigerian Sign Language"* — Kolawole et al., IJCAI 2022.

---

## 🌐 Live Demos

| Platform | Interface | Link |
|---|---|---|
| 🎥 **Streamlit** | Real-time webcam + image upload | [nslalphabetdetector.streamlit.app](https://nslalphabetdetector.streamlit.app/) |
| 🤗 **Hugging Face** | Image upload + camera snap | [S-ig-ma/NSL_alphabets_detector](https://huggingface.co/spaces/S-ig-ma/NSL_alphabets_detector) |

---

## 📋 Project Overview

This system detects Nigerian Sign Language hand signs in real time and displays the predicted letter with a confidence score. The model was trained on 1,195 hand-sign images annotated in Pascal VOC XML format, covering all 26 letters of the NSL alphabet (A–Z).

### Key Features
- **Real-time webcam detection** via Streamlit + streamlit-webrtc
- **Bounding box localisation** around the detected hand
- **Confidence score** displayed alongside each prediction
- **Image upload** support on both platforms

---

## 🧠 Model & Training

| Detail | Value |
|---|---|
| Architecture | YOLOv8m (medium) |
| Classes | 26 (A–Z NSL alphabet) |
| Dataset | 1,195 images, 1,462 bounding boxes |
| Train / Test Split | 80% / 20% (956 train, 239 test) |
| Training Epochs | 100 (with early stopping) |
| Optimizer | AdamW |
| Augmentation | Albumentations |
| Annotation Format | Pascal VOC XML → converted to YOLO TXT |
| Hardware | Google Colab T4 GPU |

---

## 🗂️ Repository Structure

```
├── app.py                  # Streamlit app
├── best.pt                 # Trained YOLOv8 weights
├── class_names.json        # List of 26 NSL class labels
├── data.yaml               # YOLO dataset config
├── requirements.txt        # Python dependencies
└── Nigerian_Sign_Language_Detection.ipynb   # Full training notebook
```

---

## 🚀 Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME

pip install -r requirements.txt

streamlit run app.py
```

**Requirements:**
```
ultralytics
streamlit
streamlit-webrtc
opencv-python
gTTS
Pillow
```

---

## 📓 Training Notebook

The full pipeline (EDA → preprocessing → augmentation → training → evaluation → deployment) is documented in the Google Colab notebook:

**`Nigerian_Sign_Language_Detection.ipynb`**

Steps covered:
1. Mount Google Drive & load dataset
2. Parse Pascal VOC XML annotations
3. Convert to YOLO format with 80/20 split
4. Data augmentation with Albumentations
5. Train YOLOv8m on NSL data
6. Evaluate with mAP, precision, recall, confusion matrix
7. Run inference on test images
8. Save model and deploy

---

## 📊 Dataset

- **Source:** Kolawole et al. (IJCAI 2022) — `Lanfrica/Kolawole` on Hugging Face
- **Size:** 1,195 images with Pascal VOC XML annotations
- **Classes:** 26 NSL alphabet signs (A–Z)
- **Total bounding boxes:** 1,462

---

## 📚 References

- Kolawole, S. et al. (2022). *Sign-to-Speech for Sign Language Understanding: A Case Study of Nigerian Sign Language.* IJCAI 2022.
- [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com)
- [Albumentations](https://albumentations.ai)

---

## 👤 Author

**AbdulAhad** — 400L Computer Engineering, Ahmadu Bello University, Zaria.
