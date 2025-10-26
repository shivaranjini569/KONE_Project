import librosa         # For audio analysis
import librosa.display # For visualizing the Spectrogram (Matplotlib)
import matplotlib.pyplot as plt # For plotting the image
import numpy as np             # For numerical operations
import os                      # For file system navigation
# Set the path to the single WAV file you want to test
audio_path = 'path/to/your/MIMII_SUBSET/test_file.wav'
# Define parameters (based on standard audio processing)
SR = 16000     # Sample Rate (MIMII uses 16 kHz)
N_FFT = 1024   # Window size for the Fourier Transform
HOP_LENGTH = 512 # Step size between windows
N_MELS = 128   # Number of Mel filter banks (higher resolution for AI)

# Load the audio signal
y, sr = librosa.load(audio_path, sr=SR)

# 1. Create the Mel Spectrogram (the core audio image)
S = librosa.feature.melspectrogram(
    y=y,
    sr=sr,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS
)

# 2. Convert to Decibels (logarithmic scale)
S_dB = librosa.power_to_db(S, ref=np.max)

# 3. Plot and save the Mel Spectrogram 
plt.figure(figsize=(10, 4))
librosa.display.specshow(S_dB, sr=sr, hop_length=HOP_LENGTH, x_axis='time', y_axis='mel')
plt.colorbar(format='%+2.0f dB')
plt.title('Mel Spectrogram')
plt.tight_layout()
# Save the figure
plt.savefig('mel_spectrogram.png')
plt.close()

# 4. Optionally, display the image
plt.imshow(S_dB, aspect='auto', origin='lower')
plt.title('Mel Spectrogram (dB)')
plt.colorbar(format='%+2.0f dB')
plt.show()# This script generates a Mel Spectrogram from a single WAV file and saves it as an image.

