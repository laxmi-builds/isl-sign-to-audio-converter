from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
import numpy as np
import json
import tensorflow as tf

app = Flask(__name__)

# --------------------------------------------------
# MODEL FILES
# --------------------------------------------------

CLASSES_FILE = "models/class_names.json"
MODEL_FILE = "models/gesture_landmark_model_v2.keras"

CONFIDENCE_THRESHOLD = 0.35

# Load class names
with open(CLASSES_FILE, "r") as f:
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

# --------------------------------------------------
# CAMERA
# --------------------------------------------------

camera = cv2.VideoCapture(0)

# Store latest prediction
latest_prediction = {
    "gesture": "Waiting for hand input...",
    "confidence": 0
}


# --------------------------------------------------
# LANDMARK NORMALIZATION
# Same method used in v2 model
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

    pred_index = np.argmax(prediction)

    gesture = class_names[pred_index]

    confidence = float(prediction[pred_index])

    # Check confidence
    if confidence < CONFIDENCE_THRESHOLD:
        return "Unknown", confidence, results

    return gesture, confidence, results


# --------------------------------------------------
# VIDEO STREAM
# --------------------------------------------------

def generate_frames():

    global latest_prediction

    while True:

        success, frame = camera.read()

        if not success:
            break

        # Mirror camera
        frame = cv2.flip(frame, 1)

        # Predict gesture
        gesture, confidence, results = predict_gesture(frame)

        if gesture is not None:

            latest_prediction["gesture"] = gesture
            latest_prediction["confidence"] = confidence

            # Draw hand landmarks
            if results.multi_hand_landmarks:

                mp_draw.draw_landmarks(
                    frame,
                    results.multi_hand_landmarks[0],
                    mp_hands.HAND_CONNECTIONS
                )

            # Display prediction
            cv2.putText(
                frame,
                f"Gesture: {gesture}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Confidence: {confidence * 100:.1f}%",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

        else:

            latest_prediction["gesture"] = "Waiting for hand input..."
            latest_prediction["confidence"] = 0

            cv2.putText(
                frame,
                "Show your hand",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

        # Convert frame to JPEG
        ret, buffer = cv2.imencode(".jpg", frame)

        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )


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
# CAMERA STREAM
# --------------------------------------------------

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# --------------------------------------------------
# SEND PREDICTION TO WEBSITE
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
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )