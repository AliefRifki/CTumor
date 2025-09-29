# Justin, Alief, Amadeo

from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import io

app = Flask(__name__)
socketio = SocketIO(app)

model = load_model("tumor_otak.h5")

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes))
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    return np.expand_dims(img_array, axis=0)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"result": "No image file uploaded!"})

    file = request.files["image"]
    img_bytes = file.read()

    input_data = preprocess_image(img_bytes)
    prediction = model.predict(input_data)

    result = "Tumor Detected" if prediction[0][0] > 0.5 else "No Tumor Detected"
    return jsonify({"result": result})

if __name__ == "__main__":
    socketio.run(app, debug=True)
