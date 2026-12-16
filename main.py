from flask import Flask, render_template, Response, jsonify, request
import cv2
import mediapipe as mp
import numpy as np
import json
import tensorflow as tf
import base64
from pathlib import Path

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# --------------------------------------------------
# MODEL FILES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
CLASSES_FILE = BASE_DIR / "models" / "class_names.json"
MODEL_FILE = BASE_DIR / "models" / "gesture_landmark_model_v2.keras"

CONFIDENCE_THRESHOLD = 0.35

# Load class names
with open(CLASSES_FILE, "r", encoding="utf-8") as f:
    class_names = json.load(f)

# Load trained landmark model
model = tf.keras.models.load_model(MODEL_FILE)

# --------------------------------------------------
# MEDIAPIPE
# --------------------------------------------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Latest result (kept for the existing /prediction route)
latest_prediction = {
    "gesture": "Waiting for hand input...",
    "confidence": 0
}


# --------------------------------------------------
# LANDMARK NORMALIZATION
# Same method used in the trained v2 model
# --------------------------------------------------

def normalize_landmarks(hand_landmarks, handedness_label):
    pts = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
        dtype=np.float32
    )

    # Raw wrist position
    wrist_raw = pts[0, :2].copy()

    # Make wrist the origin
    pts -= pts[0].copy()

    # Scale normalization
    scale = np.linalg.norm(pts[9])

    if scale == 0:
        scale = 1e-6

    pts /= scale

    # Correct left hand orientation
    if handedness_label == "Left":
        pts[:, 0] *= -1
        wrist_raw[0] = 1.0 - wrist_raw[0]

    # 63 landmark values + 2 wrist position values
    return np.concatenate([pts.flatten(), wrist_raw])


# --------------------------------------------------
# PREDICT GESTURE
# --------------------------------------------------

def predict_gesture(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if not results.multi_hand_landmarks:
        return None, 0, results

    # Get left/right hand label
    handedness_label = results.multi_handedness[0].classification[0].label

    # Get 65-feature landmark vector
    vector = normalize_landmarks(
        results.multi_hand_landmarks[0],
        handedness_label
    )

    # Model prediction
    prediction = model.predict(
        vector[np.newaxis, :],
        verbose=0
    )[0]

    pred_index = int(np.argmax(prediction))
    gesture = class_names[pred_index]
    confidence = float(prediction[pred_index])

    # Check confidence
    if confidence < CONFIDENCE_THRESHOLD:
        return "Unknown", confidence, results

    return gesture, confidence, results


# --------------------------------------------------
# HOME
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------------------------
# TRANSLATOR PAGE
# --------------------------------------------------

@app.route("/translator")
def translator():
    return render_template("translator.html")


# --------------------------------------------------
# RECEIVE A FRAME FROM THE VISITOR'S BROWSER
# The browser accesses the webcam; Render does not.
# --------------------------------------------------

@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    global latest_prediction

    data = request.get_json(silent=True)

    if not data or "image" not in data:
        return jsonify({"error": "No camera frame received"}), 400

    image_data = data["image"]

    try:
        # Accept a data URL such as data:image/jpeg;base64,...
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]

        image_bytes = base64.b64decode(image_data, validate=True)
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Could not read camera frame"}), 400

        # Match the horizontal mirroring used by the original webcam code
        frame = cv2.flip(frame, 1)

        gesture, confidence, results = predict_gesture(frame)

        if gesture is None:
            latest_prediction = {
                "gesture": "Waiting for hand input...",
                "confidence": 0
            }
        else:
            latest_prediction = {
                "gesture": gesture,
                "confidence": confidence
            }

        return jsonify(latest_prediction)

    except Exception as error:
        app.logger.exception("Frame prediction failed")
        return jsonify({"error": "Frame prediction failed"}), 500


# --------------------------------------------------
# EXISTING PREDICTION ROUTE
# --------------------------------------------------

@app.route("/prediction")
def prediction():
    return jsonify(latest_prediction)


# --------------------------------------------------
# GUIDE
# --------------------------------------------------

@app.route("/guide")
def guide():
    return render_template("guide.html")


# --------------------------------------------------
# ABOUT
# --------------------------------------------------

@app.route("/about")
def about():
    return render_template("about.html")


# --------------------------------------------------
# RUN APPLICATION LOCALLY
# --------------------------------------------------

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )
