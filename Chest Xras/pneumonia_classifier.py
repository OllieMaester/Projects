import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# --- 1. Define File Paths ---
# CHANGE THIS PATH to the location where you unzipped your data
train_dir = 'chest_xray/train'
val_dir = 'chest_xray/val'
test_dir = 'chest_xray/test'

# --- 2. Hyperparameters ---
IMAGE_SIZE = 150 # All images will be resized to 150x150
BATCH_SIZE = 32  # How many images to process at once

# --- 3. Setup Data Generators ---

# **A. Training Data Generator (Includes Augmentation & Rescaling)**
# Rescale: Normalizes pixel values from 0-255 to 0-1 (Crucial for NN training)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,     # Rotate images randomly by up to 20 degrees
    width_shift_range=0.1, # Shift images horizontally
    height_shift_range=0.1, # Shift images vertically
    horizontal_flip=True,  # Flip images randomly
    zoom_range=0.2,        # Zoom in randomly
)

# **B. Validation/Test Data Generators (Only Rescaling)**
# NOTE: You must NOT use augmentation on test/validation data.
test_val_datagen = ImageDataGenerator(rescale=1./255)

# --- 4. Flow the Data from Directories ---
# This step automatically infers labels from the folder names (NORMAL, PNEUMONIA)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary' # Because we have only two classes (Normal/Pneumonia)
)

validation_generator = test_val_datagen.flow_from_directory(
    val_dir,
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# You can optionally run this part now to see the class indices:
print(train_generator.class_indices)