import os
import numpy as np
import cv2
from datetime import datetime
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from flask_sqlalchemy import SQLAlchemy

# Config
MODEL_PATH = os.path.join("model", "model.h5")
UPLOAD_FOLDER = os.path.join("static", "uploads")

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///predictions.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

# Database model
class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(200))
    result = db.Column(db.String(50))
    confidence = db.Column(db.Float)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

# Create DB tables
with app.app_context():
    db.create_all()

# Load model
model = load_model(MODEL_PATH)

def prepare_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (128, 128))
    img = img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "image" not in request.files:
            return "No file uploaded", 400

        file = request.files["image"]
        if file.filename == "":
            return "No selected file", 400

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
        file.save(filepath)

        # Predict
        img = prepare_image(filepath)
        prediction = model.predict(img)[0][0]
        confidence = float(prediction) * 100
        label = "Tampered" if prediction > 0.5 else "Original"

        # Save to DB
        record = Prediction(filename=file.filename, result=label, confidence=confidence)
        db.session.add(record)
        db.session.commit()

        return render_template("result.html",
                               filename=file.filename,
                               label=label,
                               confidence=confidence)

    return render_template("index.html")

@app.route("/history")
def history():
    records = Prediction.query.order_by(Prediction.timestamp.desc()).all()
    return render_template("history.html", records=records)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
