# Import Libraries
import os
import cv2
import numpy as np
import warnings
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

# Flask App Instance
application = Flask(__name__)

# Load Trained Model
model = load_model("models/model.h5")

# Class Labels
labels = ["Organic", "Recyclable"]

# Prediction Function
def prediction_engine(image_path):

    # Read Image
    img = cv2.imread(image_path)

    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize Image
    img = cv2.resize(img, (64, 64))

    # Normalize
    img = img.astype("float32") / 255.0

    # Expand Dimensions
    img = np.expand_dims(img, axis=0)

    # Prediction
    prediction = model.predict(img, verbose=0)

    prob = float(prediction[0][0])

    if prob > 0.5:
        label = labels[1]
        confidence = prob * 100
    else:
        label = labels[0]
        confidence = (1 - prob) * 100

    return label, round(confidence, 2)
    
# Routes
@application.route('/')
def home():
    return render_template('home.html')

@application.route('/classify')
def classify():
    return render_template('classify.html')

@application.route('/guide')
def guide():
    return render_template('guide.html')

@application.route('/about')
def about():
    return render_template('about.html')

@application.route('/predict', methods=['POST'])
def predict():

    if 'file' not in request.files:
        return render_template(
            'result.html',
            label="No File Uploaded",
            probability=0,
            image_path=""
        )

    file = request.files['file']

    if file.filename == '':
        return render_template(
            'result.html',
            label="No File Selected",
            probability=0,
            image_path=""
        )

    # Create Upload Folder
    upload_folder = os.path.join('static', 'uploads')

    if not os.path.exists(upload_folder):
        os.makedirs(upload_folder)

    # Save Uploaded File
    filepath = os.path.join(upload_folder, file.filename)

    file.save(filepath)

    # Predict
    label, probability = prediction_engine(filepath)

    return render_template(
        'result.html',
        label=label,
        probability=probability,
        image_path=filepath
    )

# Main Function
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    application.run(host="0.0.0.0", port=port)
