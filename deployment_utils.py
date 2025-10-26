# Save as: deployment_utils.py

import librosa
import numpy as np
import os
import json
from tensorflow.keras.models import load_model

# --- Configuration paths ---
BASE_DIR = "E:/AI_PROJ/KONE_Project/mimii_baseline/"
MODEL_PATH = os.path.join(BASE_DIR, 'fan_autoencoder.h5')
CONFIG_PATH = os.path.join(BASE_DIR, 'fan_config.json')

def score_live_audio(live_audio_path, anomaly_threshold):
    """
    Processes a new WAV file, runs it through the trained Autoencoder,
    and compares the reconstruction error to the preset anomaly threshold.
    """
    
    # 1. Load Config (Normalization and Spectrogram Parameters)
    try:
        with open(CONFIG_PATH, 'r') as f:
            config = json.load(f)
    except FileNotFoundError:
        print("Error: Configuration file not found. Run preprocessing and training first.")
        return 0, "Error"

    GLOBAL_MIN = config['GLOBAL_MIN']
    GLOBAL_MAX = config['GLOBAL_MAX']
    SR = config['SR']
    N_MELS = config['N_MELS']
    N_FFT = config['N_FFT']
    HOP_LENGTH = config['HOP_LENGTH']
    FRAME_SIZE = config['FRAME_SIZE'] # Note: Assumes input audio is 3s long!

    # 2. Load Model
    try:
        model = load_model(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        return 0, "Error"
        
    # --- Data Processing (Must match training preprocessing exactly) ---
    
    # 3. Load Audio
    y, sr = librosa.load(live_audio_path, sr=SR)
    
    # 4. Generate Mel Spectrogram
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    S_dB = librosa.power_to_db(S, ref=np.max)
    spectrogram = S_dB.T.astype(np.float32) 
    
    # Check segment size (Must be exactly FRAME_SIZE wide)
    if spectrogram.shape[0] < FRAME_SIZE:
        print("Error: Audio segment too short.")
        return 0, "Error"
        
    # Take the first segment (or average multiple segments if audio is longer)
    spectrogram = spectrogram[:FRAME_SIZE, :]
    
    # Reshape and Normalize
    normalized_spec = (spectrogram.reshape(1, N_MELS, FRAME_SIZE, 1) - GLOBAL_MIN) / (GLOBAL_MAX - GLOBAL_MIN)
    
    # 5. Predict (Reconstruct the sound)
    reconstruction = model.predict(normalized_spec, verbose=0)
    
    # 6. Calculate Reconstruction Error (MSE)
    mse = np.mean(np.power(normalized_spec[0] - reconstruction[0], 2))
    
    # 7. Compare to Threshold
    if mse > anomaly_threshold:
        status = "ANOMALY DETECTED! (High MSE)"
    else:
        status = "Normal Operation"
        
    return mse, status

# --- Example Usage (Run this AFTER evaluation sets the threshold) ---
# FINAL_THRESHOLD = 0.00123 # (Placeholder: Use the actual value from evaluate_model.py)
# 
# score, status = score_live_audio("E:/path/to/new/audio.wav", FINAL_THRESHOLD)
# print(f"Anomaly Score (MSE): {score:.6f} | Status: {status}")