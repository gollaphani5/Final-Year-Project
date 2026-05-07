import os
import cv2
import mediapipe as mp
import json
import numpy as np
import time
import pyttsx3
import firebase_admin
from firebase_admin import credentials, db

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ================= FIREBASE SETUP =================

FIREBASE_CRED_PATH = "key.json"
DATABASE_URL = "https://ai-based-drone-detection-default-rtdb.firebaseio.com/"  
if not firebase_admin._apps:
    cred = credentials.Certificate(FIREBASE_CRED_PATH)
    firebase_admin.initialize_app(cred, {
        'databaseURL': DATABASE_URL
    })

robot_ref = db.reference("HANDROBO/ROBO1")

# ==================================================

# Initialize Mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Initialize speech engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)

DATA_FILE = "gesture_templates.json"
DELAY_SECONDS = 2
BUFFER_SIZE = 5

last_command_sent = None


# ================= HELPER FUNCTIONS =================

def speak_and_update(text):
    global last_command_sent

    try:
        print("Detected:", text)

        # Only send if different from previous command
        if text != last_command_sent:
            robot_ref.set(text)  # 🔥 Directly send detected value
            last_command_sent = text

            print("Updated Firebase → HANDROBO/ROBO1 =", text)

            engine.say(text)
            engine.runAndWait()

    except Exception as e:
        print("Error:", e)


def normalize_keypoints(keypoints):
    keypoints = np.array(keypoints)
    min_vals = np.min(keypoints, axis=0)
    max_vals = np.max(keypoints, axis=0)
    denom = (max_vals - min_vals)
    denom[denom == 0] = 1e-6
    return ((keypoints - min_vals) / denom).flatten().tolist()


def load_templates():
    try:
        with open(DATA_FILE, "r") as f:
            data = json.load(f)
        print("Loaded gestures:", list(data.keys()))
        return data
    except FileNotFoundError:
        print("gesture_templates.json not found!")
        exit(1)


# ================= MAIN DETECTION =================

def detect_gesture():
    templates = load_templates()
    cap = cv2.VideoCapture(0)
    last_detect_time = time.time()
    gesture_buffer = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        recognized_word = None
        best_distance = float("inf")

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                keypoints = [(lm.x, lm.y, lm.z)
                             for lm in hand_landmarks.landmark]
                norm_keypoints = normalize_keypoints(keypoints)

                for word, template in templates.items():
                    distance = np.linalg.norm(
                        np.array(norm_keypoints) - np.array(template))

                    if distance < best_distance:
                        best_distance = distance
                        recognized_word = word

                break

        gesture_buffer.append(recognized_word if recognized_word else None)

        if len(gesture_buffer) > BUFFER_SIZE:
            gesture_buffer.pop(0)

        # Stable detection check
        if (len(gesture_buffer) == BUFFER_SIZE and
            all(g == gesture_buffer[0] and g is not None
                for g in gesture_buffer)):

            current_time = time.time()

            if current_time - last_detect_time > DELAY_SECONDS:
                speak_and_update(gesture_buffer[0])
                last_detect_time = current_time
                gesture_buffer = []

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()


# ================= RUN =================

if __name__ == "__main__":
    detect_gesture()
