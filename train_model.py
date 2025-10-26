# Save as: train_model.py

import numpy as np
import os
import json
import glob
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# 1. IMPORT NECESSARY COMPONENTS
# We assume the model definition is in 'model.py'
from model import build_convolutional_autoencoder 

# --- IMPORTANT: PASTE YOUR SpectrogramDataGenerator CLASS HERE ---
# You need the SpectrogramDataGenerator class defined here or in its own file
# I will use a placeholder here for clarity, but ensure the full class definition is present.

class SpectrogramDataGenerator(tf.keras.utils.Sequence):
    # This class must be fully defined based on previous steps
    # It handles loading, normalization, and batching of .npy files
    def __init__(self, file_paths, batch_size, input_shape, max_val, min_val, shuffle=True):
        self.file_paths = file_paths
        self.batch_size = batch_size
        self.input_shape = input_shape
        self.shuffle = shuffle
        self.MAX_VAL = max_val
        self.MIN_VAL = min_val
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.file_paths) / self.batch_size))

    def __getitem__(self, index):
        indices = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        list_paths_temp = [self.file_paths[k] for k in indices]
        X = self.__data_generation(list_paths_temp)
        return X, X # Input == Output for Autoencoder

    def on_epoch_end(self):
        self.indexes = np.arange(len(self.file_paths))
        if self.shuffle == True:
            np.random.shuffle(self.indexes)

    def __data_generation(self, list_paths_temp):
        X = np.empty((self.batch_size, *self.input_shape))
        diff = self.MAX_VAL - self.MIN_VAL
        
        for i, path in enumerate(list_paths_temp):
            spectrogram = np.load(path)
            # Apply Normalization using global constants
            if diff != 0:
                normalized_spectrogram = (spectrogram - self.MIN_VAL) / diff
            else:
                normalized_spectrogram = spectrogram * 0 # Handle division by zero
            X[i,] = normalized_spectrogram
        return X

# --------------------------------------------------------------------------------------


# --- Configuration Paths (MUST MATCH preprocess.py) ---
BASE_DIR = "E:/AI_PROJ/KONE_Project/mimii_baseline/"
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'fan_autoencoder.h5')
CONFIG_PATH = os.path.join(BASE_DIR, 'fan_config.json')
PROCESSED_TRAIN_DIR = os.path.join(BASE_DIR, "processed/fan/train/")


def train_model_pipeline(epochs=50, batch_size=64):
    """Executes the training process for the Convolutional Autoencoder."""
    print("--- 🧠 Starting Model Training Pipeline ---")
    
    # 1. Load Configuration (Calculated by preprocess.py)
    try:
        with open(CONFIG_PATH, 'r') as f:
            config = json.load(f)
    except FileNotFoundError:
        print(f"❌ ERROR: Config file not found at {CONFIG_PATH}. Run preprocess.py first!")
        return
        
    GLOBAL_MIN = config['GLOBAL_MIN']
    GLOBAL_MAX = config['GLOBAL_MAX']
    INPUT_SHAPE = (config['N_MELS'], config['FRAME_SIZE'], 1)

    # 2. Collect Training Data Paths (The input NPY files)
    all_normal_file_paths = glob.glob(os.path.join(PROCESSED_TRAIN_DIR, "*.npy"))
    if len(all_normal_file_paths) < batch_size:
        print("❌ ERROR: Insufficient data found. Check preprocessing results.")
        return
        
    print(f"✅ Loaded {len(all_normal_file_paths)} spectrogram segments for training.")

    # 3. Instantiate the Data Generator
    train_generator = SpectrogramDataGenerator(
        file_paths=all_normal_file_paths,
        batch_size=batch_size,
        input_shape=INPUT_SHAPE,
        max_val=GLOBAL_MAX,
        min_val=GLOBAL_MIN,
        shuffle=True
    )

    # 4. Build and Compile the Autoencoder
    fan_autoencoder = build_convolutional_autoencoder(INPUT_SHAPE)
    print("\n--- Model Summary ---")
    fan_autoencoder.summary()
    
    # 5. Define Callbacks for Robust Training
    # Saves the best version based on loss and stops early if no improvement is seen
    checkpoint = ModelCheckpoint(
        MODEL_SAVE_PATH, monitor='loss', save_best_only=True, mode='min', verbose=1
    )
    early_stopping = EarlyStopping(
        monitor='loss', patience=10, restore_best_weights=True, verbose=1
    )
    callbacks_list = [checkpoint, early_stopping]
    
    # 6. Train the Model (Unsupervised: Input data is target data)
    print("\n--- Starting Training (Learning the Normal Fingerprint) ---")
    history = fan_autoencoder.fit(
        train_generator,
        epochs=epochs, 
        callbacks=callbacks_list,
        workers=8,  
        use_multiprocessing=True # Use multiple cores to load data efficiently
    )

    print("\n🎉 Training completed. Best model saved to:", MODEL_SAVE_PATH)


# --- EXECUTION ---
if __name__ == "__main__":
    # You can change epochs/batch_size here if needed
    train_model_pipeline(epochs=50, batch_size=64)