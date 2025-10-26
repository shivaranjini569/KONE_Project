import librosa
import numpy as np
import os 
import glob 
import json 
import sys 
import shutil # For robust folder deletion (rmtree)
from pathlib import Path # For robust path manipulation

# ====================================================================
# 1. CONFIGURATION & FILE PATH SETUP 
# ====================================================================

# 🚨 CRITICAL: Windows Mount Point (READING WAV FILES from E: Drive)
# This path must use forward slashes and the correct mount point for WSL.
BASE_DIR_WINDOWS_MOUNT = "/mnt/e/AI_PROJ/KONE_Project/mimii_baseline/" 
#source venv_wsl/bin/activate


# --- Global Audio Parameters ---
SR = 16000           
N_FFT = 1024         
HOP_LENGTH = 512     
N_MELS = 128         
FRAME_SIZE = 94      # ~3 seconds of audio

#MACHINE_TYPE = "valve"  # or "pump", "slider", "valve"
if len(sys.argv) > 1:
    MACHINE_TYPE = sys.argv[1].lower()
else:
    MACHINE_TYPE = "fan"  # default

VALID_TYPES = ["fan", "pump", "slider", "valve"]
if MACHINE_TYPE not in VALID_TYPES:
    print(f"❌ Invalid machine type: {MACHINE_TYPE}")
    print(f"Valid options: {VALID_TYPES}")
    sys.exit(1)

print(f"🔧 MACHINE TYPE SELECTED: {MACHINE_TYPE}")

# FIX: Output is redirected to the FAST native Linux file system (~/home/shivaranjini)
# This prevents the slow read/write synchronization errors.
PROCESSED_NPY_DIR = f"/home/shivaranjini/mimii_processing_temp/processed/{MACHINE_TYPE}/"
os.makedirs(PROCESSED_NPY_DIR, exist_ok=True)

# --- Source Paths (READING WAV FILES - Uses WSL Mount Point) ---
# We use the correct structure: /id_XX/normal/ and /id_XX/abnormal/
#FAN_TRAIN_WAV_ROOT_DIR = os.path.join(BASE_DIR_WINDOWS_MOUNT, "dataset/fan/id_*/normal/") 
#FAN_ABNORMAL_WAV_ROOT_DIR = os.path.join(BASE_DIR_WINDOWS_MOUNT, "dataset/fan/id_*/abnormal/") 
FAN_TRAIN_WAV_ROOT_DIR = os.path.join(BASE_DIR_WINDOWS_MOUNT, f"dataset/{MACHINE_TYPE}/id_*/normal/")
FAN_ABNORMAL_WAV_ROOT_DIR = os.path.join(BASE_DIR_WINDOWS_MOUNT, f"dataset/{MACHINE_TYPE}/id_*/abnormal/")

# --- Destination Paths (Metadata) ---
# We save the config file back to the Windows drive (E:) for easy access.
#CONFIG_SAVE_PATH = os.path.join(BASE_DIR_WINDOWS_MOUNT, 'fan_config.json')
CONFIG_SAVE_PATH = os.path.join(BASE_DIR_WINDOWS_MOUNT, f'{MACHINE_TYPE}_config.json')
# ====================================================================
# 2. CORE PROCESSING LOGIC (WAV -> Spectrogram -> Segment)
# ====================================================================

def process_audio_file(audio_path, output_dir):
    """Loads a single WAV file, converts it to Mel-Spectrogram segments, and saves them."""
    
    try:
        y, sr = librosa.load(audio_path, sr=SR)
    except Exception:
        return []

    # Generate Spectrogram
    mel_spectrogram = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    S_dB = librosa.power_to_db(mel_spectrogram, ref=np.max)
    S_dB = S_dB.T.astype(np.float32) 

    saved_file_paths = []
    num_frames = S_dB.shape[0]
    filename_base = os.path.basename(audio_path).replace(".wav", "")
    
    # Segment and Save
    for i in range(0, num_frames - FRAME_SIZE, FRAME_SIZE):
        segment = S_dB[i:i + FRAME_SIZE, :]
        
        if segment.shape[0] == FRAME_SIZE:
             segment = segment.reshape(N_MELS, FRAME_SIZE, 1)
             
             # Use pathlib for robust cross-OS path joining and saving
             #save_path = Path(output_dir) / f"{filename_base}_{i}.npy"
             save_path = Path(output_dir) / f"{MACHINE_TYPE}_{filename_base}_{i}.npy"
             np.save(save_path, segment)
             saved_file_paths.append(str(save_path))

    return saved_file_paths

# ====================================================================
# 3. MAIN PIPELINE EXECUTION FUNCTION
# ====================================================================

def run_preprocessing_pipeline():
    """Runs the full data pipeline and calculates the global normalization parameters."""
    print("--- ⚙️ Starting Preprocessing Pipeline ---")
    
    # Setup Output Folders
    train_output_dir = os.path.join(PROCESSED_NPY_DIR, "train")
    test_output_dir = os.path.join(PROCESSED_NPY_DIR, "test")
    os.makedirs(train_output_dir, exist_ok=True)
    os.makedirs(test_output_dir, exist_ok=True)

    # --- 3.2 Process TRAINING Data (Normal Files ONLY) ---
    search_pattern_train = os.path.join(FAN_TRAIN_WAV_ROOT_DIR, "**/*.wav")
    train_wav_files = glob.glob(search_pattern_train, recursive=True)
    
    if not train_wav_files:
         print(f"❌ FATAL ERROR: Found 0 training WAV files. Check path: {FAN_TRAIN_WAV_ROOT_DIR}")
         sys.exit(1)
         
    print(f"Found {len(train_wav_files)} total normal training WAV files to process.")
    
    # Generate and save NPY files for training
    for i, wav_file in enumerate(train_wav_files):
        process_audio_file(wav_file, train_output_dir)
        
        if (i + 1) % 100 == 0:
            sys.stdout.write(f"\r  Processed {i + 1}/{len(train_wav_files)} training files...")
            sys.stdout.flush()

    print("\n--- Training Data Segmentation Complete. ---")
    
    # --- 3.3 Process TESTING Data (Abnormal Files ONLY) ---
    search_pattern_abnormal = os.path.join(FAN_ABNORMAL_WAV_ROOT_DIR, "**/*.wav")
    abnormal_wav_files = glob.glob(search_pattern_abnormal, recursive=True)
    print(f"Processing {len(abnormal_wav_files)} abnormal test WAV files...")
    
    for i, wav_file in enumerate(abnormal_wav_files):
        process_audio_file(wav_file, test_output_dir)
        
    print("--- Test Data Segmentation Complete. ---")
    
    # --- 3.4 GLOBAL NORMALIZATION VALUE CALCULATION (CRITICAL FIX!) ---
    print("\n--- 📊 Calculating Global Normalization Parameters ---")
    
    # FIX: Use Pathlib for reliable recursive reading of the newly written NPY files
    train_path_root = Path(train_output_dir)
    all_train_paths = list(train_path_root.rglob("*.npy")) # Finds files saved to fast Linux disk
    
    if all_train_paths:
        print(f"Loading {len(all_train_paths)} training segments to calculate min/max...")
        
        # Load all NPY files (convert path object to string for np.load)
        all_data = np.concatenate([np.load(str(p)).flatten() for p in all_train_paths])
        GLOBAL_MIN = float(np.min(all_data))
        GLOBAL_MAX = float(np.max(all_data))
        
        print(f"✅ GLOBAL_MIN (dB): {GLOBAL_MIN:.4f}")
        print(f"✅ GLOBAL_MAX (dB): {GLOBAL_MAX:.4f}")
    else:
        print("❌ FATAL ERROR: No NPY files found for normalization. I/O failed to save or read data.")
        sys.exit(1)

    # 3.5 Save Configuration File
    config = {
        'SR': SR, 'N_FFT': N_FFT, 'HOP_LENGTH': HOP_LENGTH, 
        'N_MELS': N_MELS, 'FRAME_SIZE': FRAME_SIZE,
        'GLOBAL_MIN': GLOBAL_MIN, 'GLOBAL_MAX': GLOBAL_MAX
    }
    
    with open(CONFIG_SAVE_PATH, 'w') as f:
        json.dump(config, f, indent=4)

    print(f"\n🎉 Preprocessing Complete. Config saved to: {CONFIG_SAVE_PATH}")

# ====================================================================
# 4. EXECUTION
# ====================================================================
if __name__ == "__main__":
    # Remove old processed data before starting (using Linux rm command)
    PROCESSED_DIR_PATH = Path(PROCESSED_NPY_DIR)
    if PROCESSED_DIR_PATH.exists():
        print("Cleaning previous processed data (using shutil.rmtree)...")
        shutil.rmtree(PROCESSED_DIR_PATH)
    
    run_preprocessing_pipeline()