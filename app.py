from flask import Flask, render_template, request
import cv2
import joblib
import numpy as np
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)

# 📁 Upload folder setup
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

IMG_SIZE = 64

# 🔥 Load model + scaler
try:
    model, scaler = joblib.load("models/svm_model.pkl")
    print("Model loaded successfully ✅")
except:
    print("Error loading model ❌")
    model, scaler = None, None


# 🔍 Prediction function
def predict_image(path):
    try:
        if model is None or scaler is None:
            return "Model not loaded ❌"

        # Read image
        img = cv2.imread(path)

        if img is None:
            return "Invalid Image ❌"

        # Convert to grayscale
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Resize
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # Normalize
        img = img / 255.0

        # Flatten
        img = img.flatten().reshape(1, -1)

        # Scale
        img = scaler.transform(img)

        # Predict
        prediction = model.predict(img)

        return "Cat 🐱" if prediction[0] == 0 else "Dog 🐶"

    except Exception as e:
        return f"Error: {str(e)}"


# 🌐 Route
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    filename = None

    if request.method == "POST":
        file = request.files.get("image")

        if file:
            # Safe filename
            filename = secure_filename(file.filename)

            # Save file
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Predict
            result = predict_image(filepath)

    return render_template("index.html", result=result, filename=filename)


# ▶️ Run app
if __name__ == "__main__":
    app.run(debug=True)