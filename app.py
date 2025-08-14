# app.py (Final - Dengan Video Default)

import gradio as gr
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Input, GRU, Dropout, Dense
from tensorflow.keras.models import Model
import numpy as np
import cv2
import os

# --- 1. DEFINISIKAN SEMUA VARIABEL & FUNGSI HELPER DARI NOTEBOOK ---

IMG_SIZE = 224
MAX_SEQ_LENGTH = 20
NUM_FEATURES = 2048

def crop_center_square(frame):
    y, x = frame.shape[0:2]
    min_dim = min(y, x)
    start_x = (x // 2) - (min_dim // 2)
    start_y = (y // 2) - (min_dim // 2)
    return frame[start_y : start_y + min_dim, start_x : start_x + min_dim]

def load_video(path, max_frames=MAX_SEQ_LENGTH, resize=(IMG_SIZE, IMG_SIZE)):
    cap = cv2.VideoCapture(path)
    frames = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = crop_center_square(frame)
            frame = cv2.resize(frame, resize)
            frame = frame[:, :, [2, 1, 0]] # BGR to RGB
            frames.append(frame)

            if len(frames) == max_frames:
                break
    finally:
        cap.release()
    return np.array(frames)

# --- 2. DEFINISIKAN FUNGSI UNTUK MEMBANGUN KEDUA MODEL ---

def build_feature_extractor_from_finetuned():
    FULL_MODEL_PATH = "model/xception_deepfake_image.h5" 
    print(f"Me-load fine-tuned model dari: {FULL_MODEL_PATH}")
    full_image_model = keras.models.load_model(FULL_MODEL_PATH)

    layer_name_before_head = 'global_average_pooling2d'
    
    feature_extractor = keras.Model(
        inputs=full_image_model.input,
        outputs=full_image_model.get_layer(layer_name_before_head).output,
        name="finetuned_feature_extractor"
    )
    print("Feature extractor dari model fine-tuned berhasil dibuat.")
    return feature_extractor

def build_sequence_model():
    frame_features_input = keras.Input((MAX_SEQ_LENGTH, NUM_FEATURES))
    mask_input = keras.Input((MAX_SEQ_LENGTH,), dtype="bool")
    
    x = keras.layers.GRU(16, return_sequences=True, recurrent_dropout=0.1)(
        frame_features_input, mask=mask_input
    )
    x = keras.layers.GRU(8, recurrent_dropout=0.1)(x)
    x = keras.layers.Dropout(0.4)(x)
    x = keras.layers.Dense(8, activation="relu")(x)
    output = keras.layers.Dense(1, activation="sigmoid")(x)
    
    model = keras.Model([frame_features_input, mask_input], output)
    return model

# --- 3. LOAD KEDUA MODEL ---
print("Membangun Feature Extractor dari model fine-tuned (Model 1)...")
feature_extractor = build_feature_extractor_from_finetuned()

print("Membangun Sequence Model (Model 2)...")
sequence_model = build_sequence_model()

SEQUENCE_MODEL_WEIGHTS_PATH = "model/xception_deepfake_image.weights.h5" 
print(f"Me-load bobot dari {SEQUENCE_MODEL_WEIGHTS_PATH}...")
sequence_model.load_weights(SEQUENCE_MODEL_WEIGHTS_PATH)
print("Semua model siap!")

# --- 4. FUNGSI PREDIKSI UTAMA ---

def predict_deepfake(video_path):
    frames = load_video(video_path)
    
    frame_features = np.zeros(shape=(1, MAX_SEQ_LENGTH, NUM_FEATURES), dtype="float32")
    frame_mask = np.zeros(shape=(1, MAX_SEQ_LENGTH), dtype="bool")

    for i, frame in enumerate(frames):
        frame_batch = np.expand_dims(frame, axis=0)
        features = feature_extractor.predict(frame_batch, verbose=0)
        frame_features[0, i, :] = features
        frame_mask[0, i] = 1

    prediction = sequence_model.predict([frame_features, frame_mask], verbose=0)[0][0]

    fake_prob = prediction
    real_prob = 1 - fake_prob
    
    prediction_dict = {'DEEPFAKE': float(fake_prob), 'REAL': float(real_prob)}

    return prediction_dict, video_path

# --- 5. BUAT ANTARMUKA GRADIO ---
title = "Detektor Deepfake Video (Fine-Tuned Xception + GRU)"
description = """
Unggah sebuah video untuk dideteksi. Aplikasi ini menggunakan model Xception yang sudah di-fine-tune untuk mengekstrak fitur, 
kemudian model GRU (RNN) menganalisis urutan fitur tersebut untuk menentukan keaslian video.
"""

demo = gr.Interface(
    fn=predict_deepfake,
    # ### PERUBAHAN DI SINI ###
    inputs=gr.Video(label="Upload Video"),
    outputs=[
        gr.Label(num_top_classes=2, label="Hasil Deteksi"),
        gr.Video(label="Video yang Diproses")
    ],
    title=title,
    description=description,
    examples=[
        ["examples/ajqslcypsw.mp4"],
        ["examples/aktnlyqpah.mp4"],
        ["examples/bwdmzwhdnw.mp4"],
        ["examples/caifxvsozs.mp4"],
        ["examples/chviwxsfhg.mp4"],
        ["examples/testreal.mp4"]

        
    ]
)

if __name__ == "__main__":
    demo.launch()