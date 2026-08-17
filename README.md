# Edge Sound Processing for Biomedical Signals

This project demonstrates an end-to-end pipeline for **edge ML sound processing**, focusing on gastrointestinal acoustic signals.  
It includes preprocessing, model training, and lightweight inference suitable for deployment on wearables or mobile devices.

## Features
- Audio preprocessing (STFT, Mel-spectrograms, noise reduction)
- CNN-based classification model
- Quantization for edge deployment (TensorFlow Lite)
- Example inference script for real-time sound classification

## Requirements
- Python 3.9+
- TensorFlow / PyTorch
- Librosa
- NumPy, Pandas, Matplotlib

Install dependencies:
```bash
pip install -r requirements.txt


## Usage

1. Preprocess audio:
```bash
python src/preprocess.py data/sample_audio.wav

2. Train the model
python src/train.py

3. Run Inference
python src/inference.py data/sample_audio.wav

4. Export to TensorFlow Lite for edge deployment:
python src/model.py --export_tflite

## Run Notebook in VS Code
1. Install Python + Jupyter extensions in VS Code.
2. Install dependencies:
   pip3 install -r requirements.txt
3. Open `demo_pipeline.ipynb` in VS Code.
4. Select Python kernel and run cells.