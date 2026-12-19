"""Flask backend for browser-based ISL gesture recognition on Render."""

# Limit numerical-library thread usage on small CPU instances. These must be
# set before importing TensorFlow/NumPy.
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import base64
import binascii
import json
import threading
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # browser sends small JPEG frames

BASE_DIR = Path(__file__).resolve().parent
CLASSES_FILE = BASE_DIR / "models" / "class_names.json"
MODEL_FILE = BASE_DIR / "models" / "gesture_landmark_model_v2.keras"
CONFIDENCE_THRESHOLD = 0.35

# Keep TensorFlow from creating many CPU threads on a small Render instance.
try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    # Threading settings can only be changed before the runtime is initialized.
    app.logger.warning("TensorFlow threading settings were already initialized")

if not CLASSES_FILE.is_file():
    raise FileNotFoundError(f"Missing class names file: {CLASSES_FILE}")
if not MODEL_FILE.is_file():
    raise FileNotFoundError(f"Missing trained model file: {MODEL_FILE}")

with CLASSES_FILE.open("r", encoding="utf-8") as file:
    class_names = json.load(file)

# Support the usual JSON list and a dictionary containing a class list.
if isinstance(class_names, dict):
    if "class_names" in class_names:
        class_names = class_names["class_names"]
    else:
        try:
            class_names = [name for name, _ in sorted(class_names.items(), key=lambda item: int(item[0]))]
        except (TypeError, ValueError):
            class_names = list(class_names.values())
if not isinstance(class_names, list) or not class_names:
    raise ValueError("class_names.json must contain a non-empty list of gesture names")

app.logger.info("Loading gesture model from %s", MODEL_FILE)
model = tf.keras.models.load_model(MODEL_FILE, compile=False)
app.logger.info("Gesture model loaded; input shape=%s output shape=%s", model.input_shape, model.output_shape)

mp_hands = mp.solutions.hands
# MediaPipe Hands is stateful; serialize access to it and the model.
prediction_lock = threading.Lock()
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.5,
)

latest_prediction = {"gesture": "Waiting for hand input...", "confidence": 0.0}


def normalize_landmarks(hand_landmarks, handedness_label):
    """Preserve the 65-feature normalization used by the trained v2 model."""
    points = np.asarray(
        [[landmark.x, landmark.y, landmark.z] for landmark in hand_landmarks.landmark],
        dtype=np.float32,
    )
    wrist_raw = points[0, :2].copy()
    points -= points[0].copy()
    scale = float(np.linalg.norm(points[9]))
    if scale == 0.0:
        scale = 1e-6
    points /= scale

    if handedness_label == "Left":
        points[:, 0] *= -1
        wrist_raw[0] = 1.0 - wrist_raw[0]

    vector = np.concatenate((points.flatten(), wrist_raw)).astype(np.float32)
    if vector.shape != (65,):
        raise ValueError(f"Expected 65 landmark features, received {vector.shape}")
    return vector


def predict_gesture(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb_frame.flags.writeable = False
    results = hands.process(rgb_frame)

    if not results.multi_hand_landmarks:
        return None, 0.0

    handedness = "Right"
    if results.multi_handedness:
        handedness = results.multi_handedness[0].classification[0].label

    vector = normalize_landmarks(results.multi_hand_landmarks[0], handedness)
    model_input = tf.convert_to_tensor(vector[np.newaxis, :], dtype=tf.float32)

    # Direct model invocation avoids the extra tf.data machinery used by predict().
    prediction = model(model_input, training=False)
    probabilities = np.asarray(prediction).reshape(-1)
    if probabilities.size == 0:
        raise ValueError("The gesture model returned an empty prediction")
    if probabilities.size != len(class_names):
        raise ValueError(
            f"Model returned {probabilities.size} classes but class_names.json has {len(class_names)}"
        )

    predicted_index = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_index])
    if confidence < CONFIDENCE_THRESHOLD:
        return "Unknown", confidence
    return str(class_names[predicted_index]), confidence


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/translator")
def translator():
    return render_template("translator.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None, "classes": len(class_names)})


@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    global latest_prediction
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("image"), str):
        return jsonify({"error": "No valid camera frame was received"}), 400

    image_data = data["image"]
    if "," in image_data:
        image_data = image_data.split(",", 1)[1]

    try:
        image_bytes = base64.b64decode(image_data, validate=True)
        if not image_bytes:
            return jsonify({"error": "The camera frame was empty"}), 400
        encoded = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"error": "The camera frame could not be decoded"}), 400

        # Mirror to match the mirrored preview and the previous deployment code.
        frame = cv2.flip(frame, 1)

        with prediction_lock:
            gesture, confidence = predict_gesture(frame)

        latest_prediction = {
            "gesture": gesture if gesture is not None else "Waiting for hand input...",
            "confidence": round(float(confidence), 4),
        }
        return jsonify(latest_prediction)

    except (binascii.Error, ValueError) as error:
        app.logger.warning("Invalid prediction frame: %s", error)
        return jsonify({"error": str(error)}), 400
    except Exception:
        app.logger.exception("Frame prediction failed")
        return jsonify({"error": "Prediction processing failed. Check the Render logs."}), 500


@app.route("/prediction")
def prediction():
    return jsonify(latest_prediction)


@app.route("/guide")
def guide():
    return render_template("guide.html")


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
