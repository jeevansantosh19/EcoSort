# Imports
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import numpy as np
import warnings
from flask import Flask
from flask import request
from flask import render_template

from tensorflow.keras.models import load_model

warnings.filterwarnings("ignore")

# Flask App
application = Flask(__name__)

# Global Variables
model = None

labels = [
    "Organic",
    "Recyclable"
]

# Prediction Function
def prediction_engine(image_path):

    global model

    if model is None:

        print("Loading Model...")

        model = load_model(
            "models/model.h5"
        )

        print("Model Loaded Successfully")

    print("Reading Image")

    img = cv2.imread(image_path)

    img = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    img = cv2.resize(
        img,
        (64, 64)
    )

    img = img.astype("float32") / 255.0

    img = np.expand_dims(
        img,
        axis=0
    )

    print("Starting Prediction")

    prediction = model.predict(
        img,
        verbose=0
    )

    print("Prediction Complete")

    prob = float(
        prediction[0][0]
    )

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

    return render_template(
        'home.html'
    )

@application.route('/classify')
def classify():

    return render_template(
        'classify.html'
    )

@application.route('/guide')
def guide():

    return render_template(
        'guide.html'
    )

@application.route('/about')
def about():

    return render_template(
        'about.html'
    )

# Predict Route
@application.route(
    '/predict',
    methods=['POST']
)
def predict():

    print("Predict Route Called")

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

    upload_folder = os.path.join(
        'static',
        'uploads'
    )

    os.makedirs(
        upload_folder,
        exist_ok=True
    )

    filepath = os.path.join(
        upload_folder,
        file.filename
    )

    file.save(
        filepath
    )

    print(
        "File Saved:",
        filepath
    )

    label, probability = prediction_engine(
        filepath
    )

    print(
        "Prediction Result:",
        label
    )

    return render_template(
        'result.html',
        label=label,
        probability=probability,
        image_path=filepath
    )

# Local Run
if __name__ == "__main__":

    port = int(
        os.environ.get(
            "PORT",
            5000
        )
    )

    application.run(
        host="0.0.0.0",
        port=port
    )
app = application
