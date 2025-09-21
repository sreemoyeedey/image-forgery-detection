import os
import cv2
import numpy as np

# Paths to training and validation folders
# Corrected paths to match your folder structure
TRAIN_DIR = r"C:\Users\SREEMOYEE\Downloads\image-forgery-detection\TRAINING_CG-1050\TRAINING"
VAL_DIR   = r"C:\Users\SREEMOYEE\Downloads\image-forgery-detection\VALIDATION_CG-1050\VALIDATION"


# Image size
IMG_SIZE = 128

# Function to load images from a folder
def load_images(folder_path):
    images = []
    labels = []
    for label_name in os.listdir(folder_path):
        label_path = os.path.join(folder_path, label_name)
        if not os.path.isdir(label_path):
            continue
        label = 0 if label_name.lower() == "original" else 1
        for img_file in os.listdir(label_path):
            img_path = os.path.join(label_path, img_file)
            try:
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                images.append(img)
                labels.append(label)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
    return np.array(images, dtype="float32") / 255.0, np.array(labels)

# Load training data
X_train, y_train = load_images(TRAIN_DIR)
print(f"Training data: {X_train.shape}, {y_train.shape}")

# Load validation data
X_val, y_val = load_images(VAL_DIR)
print(f"Validation data: {X_val.shape}, {y_val.shape}")
