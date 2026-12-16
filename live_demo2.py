import cv2
import mediapipe as mp
import numpy as np
import json
import tensorflow as tf
from text_to_audio import speak_output
 
CLASSES_FILE = "models/class_names.json"
MODEL_FILE = "models/gesture_landmark_model_v2.keras"
CONFIDENCE_THRESHOLD = 0.35  # calibrated for v2 (augmentation makes confidence naturally lower)
 
with open(CLASSES_FILE) as f:
    class_names = json.load(f)
 
model = tf.keras.models.load_model(MODEL_FILE)
 
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
 
 

 
 
def normalize_landmarks(hand_landmarks, handedness_label):
    """Same 65-feature normalization as extract_landmarks_v2.py / test_model_landmarks_v2.py:
    63 values of wrist-centered, scale-normalized, handedness-corrected hand shape,
    plus 2 values of raw wrist position in the frame."""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark], dtype=np.float32)
    wrist_raw = pts[0, :2].copy()
    pts -= pts[0].copy()
    scale = np.linalg.norm(pts[9]) or 1e-6
    pts /= scale
    if handedness_label == "Left":
        pts[:, 0] *= -1
        wrist_raw[0] = 1.0 - wrist_raw[0]
    return np.concatenate([pts.flatten(), wrist_raw])  # 65 values
 
 
def get_landmark_vector(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    if not results.multi_hand_landmarks:
        return None, results
    label = results.multi_handedness[0].classification[0].label
    return normalize_landmarks(results.multi_hand_landmarks[0], label), results
 
 
def main():
    cap = cv2.VideoCapture(0)
    print("Press SPACE to capture and predict a gesture, ESC to quit.")
 
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        cv2.putText(frame, "Press SPACE to sign", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Live Demo", frame)
        key = cv2.waitKey(1) & 0xFF
 
        if key == 32:  # SPACE
            for i in (3, 2, 1):
                ret, cframe = cap.read()
                cframe = cv2.flip(cframe, 1)
                cv2.putText(cframe, str(i), (300, 240), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 4)
                cv2.imshow("Live Demo", cframe)
                cv2.waitKey(500)
 
            ret, capture_frame = cap.read()
            capture_frame = cv2.flip(capture_frame, 1)
            vec, results = get_landmark_vector(capture_frame)
 
            if results.multi_hand_landmarks:
                mp_draw.draw_landmarks(capture_frame, results.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)
            cv2.imshow("Live Demo", capture_frame)
            cv2.waitKey(300)
 
            if vec is None:
                print("No hand detected -- try again, closer to the camera with good lighting.")
                continue
 
            pred = model.predict(vec[np.newaxis, :], verbose=0)[0]
            pred_idx = np.argmax(pred)
            pred_label = class_names[pred_idx]
            conf = pred[pred_idx]
 
            if conf < CONFIDENCE_THRESHOLD:
                print(f"Not confident enough ({conf*100:.1f}%) -- try again.")
                continue
 
            print(f"Predicted: {pred_label} ({conf*100:.1f}%)")
            speak_output(pred_label)
 
        elif key == 27:  # ESC
            break
 
    cap.release()
    cv2.destroyAllWindows()
 
 
if __name__ == "__main__":
    main()
 






























