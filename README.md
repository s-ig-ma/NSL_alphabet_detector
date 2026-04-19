# Sigma Sign Detector

A Streamlit app for Nigerian Sign Language detection using a trained YOLO model.

## Features
- Live webcam detection
- Image upload detection

## Files
- `streamlit_sign_app_no_voice.py` → main app
- `best.pt` → trained YOLO model
- `requirements.txt` → Python dependencies

## Run locally
```bash
pip install -r requirements.txt
streamlit run streamlit_sign_app_no_voice.py