# Vietnamese Sign Language (VSL) Recognition

This repository implements an end-to-end pipeline for **Vietnamese Sign Language (VSL)** recognition, including:

1. **Data loading & preprocessing** (`LoadFile.ipynb`)
2. **Model training** using LSTM/GRU networks in TensorFlow/Keras (`TrainModel.ipynb`)
3. **Real-time or offline testing** using MediaPipe keypoint extraction (`Test.ipynb`)

_Last updated: 2025-08-09 02:48 UTC_

---

## 1) Project Overview

This project is designed for recognizing Vietnamese Sign Language gestures from video or image sequences. It uses **MediaPipe** to extract hand/pose keypoints, processes them into numerical sequences, and trains recurrent neural networks (LSTM or GRU) to classify signs.

---

## 2) Project Structure

```
.
├── LoadFile.ipynb        
├── TrainModel.ipynb      
├── Test.ipynb            
├── Readme.md                     
├── models/               
├── License             
└── requirements.txt      
```

---

## 3) Requirements

- Python 3.8+
- Jupyter Notebook/Lab
- TensorFlow (tested with TF 2.x)
- MediaPipe
- OpenCV
- NumPy, Pandas
- Scikit-learn
- Unidecode

Install dependencies:

```bash
pip install tensorflow mediapipe opencv-python numpy pandas scikit-learn unidecode
```

---

## 4) Dataset

The dataset used in this project is sourced from the ViSL_Data repository, which contains Vietnamese Sign Language videos organized by sign classes.


## 5) Training

**TrainModel.ipynb**:
- Loads preprocessed data from pickle/NumPy
- Defines a Keras Sequential model:
  - Recurrent layers (LSTM or GRU)
  - Dropout & BatchNormalization
  - Dense output layer with softmax
- Uses `TensorBoard` for monitoring
- Saves best model to `models/`

Example training start:

```python
# Inside TrainModel.ipynb
model.fit(X_train, y_train, epochs=..., batch_size=..., validation_data=(X_val, y_val), callbacks=[tensorboard_cb])
```

---

## 6) Testing & Real-time Inference

**Test.ipynb**:
- Loads trained `.h5` model
- Uses MediaPipe to extract real-time keypoints from webcam/video
- Maintains a sliding window of frames for prediction
- Outputs predicted sign labels in real-time
- Removes Vietnamese accents using `unidecode` for uniform text display

---

## 7) Running the Project

### Step 1 — Preprocess Data
Open and run all cells in `LoadFile.ipynb` to generate processed datasets.

### Step 2 — Train Model
Run `TrainModel.ipynb`. Adjust hyperparameters such as epochs, batch size, and model type (LSTM/GRU).

### Step 3 — Test Model
Run `Test.ipynb` for either:
- Offline evaluation with test dataset
- Live webcam sign recognition

## 8) Notes & Tips

- Ensure MediaPipe is correctly installed for your OS.
- For GPU acceleration, install the correct CUDA/cuDNN versions for TensorFlow.
- Check that your dataset has enough samples per class to avoid overfitting.
- Use `unidecode` to normalize Vietnamese text output for easier comparison.

---

## 9) License

Add your license here (MIT/Apache-2.0 recommended).

---

## 10) Acknowledgements

- **MediaPipe** team for the hand and pose detection pipeline
- **TensorFlow/Keras** for deep learning framework
- Vietnamese Sign Language community and contributors

