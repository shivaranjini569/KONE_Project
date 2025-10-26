import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, Cropping2D
from tensorflow.keras.models import Model

# Global variables loaded from fan_config.json after preprocessing
N_MELS = 128     
FRAME_SIZE = 313
INPUT_SHAPE = (N_MELS, FRAME_SIZE, 1) # (128, 313, 1)

def build_convolutional_autoencoder(input_shape):
    input_layer = Input(shape=input_shape)

    # ------------------ ENCODER (Compression) ------------------
    # Layer 1
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(input_layer)
    x = MaxPooling2D((2, 2), padding='same')(x) # Output size: (64, 157)
    
    # Layer 2 (Bottleneck entrance)
    x = Conv2D(16, (3, 3), activation='relu', padding='same')(x)
    encoded = MaxPooling2D((2, 2), padding='same')(x) # Output size: (32, 79)

    # ------------------ DECODER (Reconstruction) ------------------
    # Layer 3
    x = Conv2D(16, (3, 3), activation='relu', padding='same')(encoded)
    x = UpSampling2D((2, 2))(x) # Output size: (64, 158)
    
    # Layer 4
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = UpSampling2D((2, 2))(x) # Output size: (128, 316) - needs cropping

    # Final Layer: Output must match INPUT_SHAPE (128, 313, 1)
    # We must crop the output back to the original FRAME_SIZE of 313
    decoded = Conv2D(1, (3, 3), activation='linear', padding='same')(x)
    
    # Ensure dimensions match exactly: crop the last few columns
    decoded = Cropping2D(cropping=((0, 0), (0, decoded.shape[2] - FRAME_SIZE)))(decoded)


    autoencoder = Model(input_layer, decoded)
    
    # Mean Squared Error (MSE) measures the reconstruction loss, central to anomaly detection
    autoencoder.compile(optimizer='adam', loss='mse')
    
    return autoencoder