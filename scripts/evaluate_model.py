# evaluate_model.py
from load_data import X_val, y_val  # Import validation data
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model(r"C:\Users\SREEMOYEE\Downloads\image-forgery-detection\model\model.h5")

# Evaluate on validation set
loss, acc = model.evaluate(X_val, y_val, verbose=0)
print(f"Validation Accuracy: {acc*100:.2f}%")
