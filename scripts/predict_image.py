import os
import random
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Paths to dataset folders
ORIGINAL_DIR = r"C:\Users\SREEMOYEE\Downloads\image-forgery-detection\TRAINING_CG-1050\TRAINING\ORIGINAL"
TAMPERED_DIR = r"C:\Users\SREEMOYEE\Downloads\image-forgery-detection\TRAINING_CG-1050\TRAINING\TAMPERED"

# Pick a random folder (Original or Tampered)
folder = random.choice([ORIGINAL_DIR, TAMPERED_DIR])
img_file = random.choice(os.listdir(folder))
img_path = os.path.join(folder, img_file)
print(f"Selected image: {img_path}")

# Load the trained model
model = load_model(r"C:\Users\SREEMOYEE\Downloads\image-forgery-detection\model\model.h5")

# Load and preprocess the image
img = cv2.imread(img_path)
if img is None:
    raise FileNotFoundError(f"Image not found or corrupt: {img_path}")

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (128, 128))
img = img.astype('float32') / 255.0
img = np.expand_dims(img, axis=0)  # Add batch dimension

# Predict
pred = model.predict(img)[0][0]
if pred > 0.5:
    print("Predicted: Tampered")
else:
    print("Predicted: Original")
