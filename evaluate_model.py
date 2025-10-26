# Save this as 'evaluate_model.py'
import numpy as np
import pandas as pd
import json
import os
import glob
from tensorflow.keras.models import load_model 
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# NOTE: The helper functions (normalize_spectrogram and calculate_reconstruction_errors) 
# must be included in this file or imported from another file.

# --- Configuration Paths ---
BASE_DIR = "E:/AI_PROJ/KONE_Project/mimii_baseline/"
MODEL_PATH = os.path.join(BASE_DIR, 'fan_autoencoder.h5')
CONFIG_PATH = os.path.join(BASE_DIR, 'fan_config.json')
TEST_NPY_DIR = os.path.join(BASE_DIR, "processed/fan/test/")


def normalize_spectrogram(spectrogram, min_val, max_val):
    """Applies the same global normalization used during training."""
    # Ensure min/max difference is not zero to prevent division errors
    diff = max_val - min_val
    if diff == 0:
        return spectrogram * 0 # Return zeros if data is flat
    return (spectrogram - min_val) / diff

def calculate_reconstruction_errors(model, test_file_paths, config):
    """Feeds test data to the model and computes the MSE for each sample."""
    
    errors = []
    labels = []
    
    MIN_VAL = config['GLOBAL_MIN']
    MAX_VAL = config['GLOBAL_MAX']
    
    for path in test_file_paths:
        # Determine the true label (0 for normal, 1 for anomaly) from the file name
        label = 1 if 'anomaly' in os.path.basename(path) else 0
        labels.append(label)
        
        # Load, Preprocess, and Predict
        spectrogram = np.load(path)
        normalized_spec = normalize_spectrogram(spectrogram, MIN_VAL, MAX_VAL)
        
        # Predict: Model expects batch dimension (1, H, W, C)
        reconstruction = model.predict(np.expand_dims(normalized_spec, axis=0), verbose=0)
        
        # Calculate MSE (Error)
        mse = np.mean(np.power(normalized_spec - reconstruction[0], 2))
        errors.append(mse)

    return pd.DataFrame({'Reconstruction_Error': errors, 'True_Label': labels})


def run_evaluation_pipeline():
    """Loads the trained model, calculates error thresholds, and visualizes results."""
    
    # 1. Load Model and Config
    try:
        fan_autoencoder = load_model(MODEL_PATH)
        with open(CONFIG_PATH, 'r') as f:
            config = json.load(f)
    except Exception as e:
        print(f"❌ Error loading model or config. Ensure training completed. Error: {e}")
        return

    # 2. Collect Test Data Paths
    test_paths = glob.glob(os.path.join(TEST_NPY_DIR, "*.npy"))
    if not test_paths:
        print("❌ ERROR: No processed test data found. Check your processed/fan/test folder.")
        return
        
    print(f"✅ Evaluating {len(test_paths)} test segments...")

    # 3. Calculate Errors
    results_df = calculate_reconstruction_errors(fan_autoencoder, test_paths, config)

    # 4. Set Anomaly Threshold (99th percentile of NORMAL errors)
    normal_errors = results_df[results_df['True_Label'] == 0]['Reconstruction_Error']
    threshold = np.percentile(normal_errors, 99)
    
    print(f"\n--- 📈 Evaluation Results ---")
    print(f"Threshold (99th Percentile of Normal MSE): {threshold:.6f}")

    # 5. Evaluate and Visualize
    results_df['Predicted_Anomaly'] = (results_df['Reconstruction_Error'] > threshold).astype(int)
    auc_score = roc_auc_score(results_df['True_Label'], results_df['Reconstruction_Error'])
    
    print(f"Area Under the Curve (AUC) Score: {auc_score:.4f} (Goal: High discrimination, close to 1.0)")
    
    # Visualization: Histogram to show separation
    plt.figure(figsize=(10, 6))
    plt.hist(results_df[results_df['True_Label'] == 0]['Reconstruction_Error'], bins=50, label='Normal', alpha=0.6, color='blue')
    plt.hist(results_df[results_df['True_Label'] == 1]['Reconstruction_Error'], bins=50, label='Anomaly', alpha=0.6, color='red')
    plt.axvline(threshold, color='black', linestyle='--', label='Threshold')
    plt.title('Reconstruction Error Distribution (Normal vs. Anomaly)')
    plt.xlabel('Mean Squared Error (MSE)')
    plt.ylabel('Count')
    plt.yscale('log')
    plt.legend()
    plt.show()

# run_evaluation_pipeline()