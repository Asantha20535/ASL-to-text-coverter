import os
import string
import time
import threading
from collections import deque, Counter

import cv2
import numpy as np
import joblib
from flask import Flask, render_template, Response, jsonify

import mediapipe as mp

MODEL_PATH = os.path.join('models', 'asl_knn.joblib')
ASL_IMAGE = os.path.join('static', 'asl-alphabet.jpg')

app = Flask(__name__)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Shared state
latest_text = []       # list of characters composing the sentence
text_lock = threading.Lock()

# Prediction smoother
pred_window = deque(maxlen=20)  # Much larger window for very stable detection
last_char = None
last_emit_time = 0.0
EMIT_COOLDOWN = 4.0  # Much longer cooldown - 4 seconds between detections
last_hand_position = None
HAND_MOVEMENT_THRESHOLD = 0.05  # Very sensitive movement detection
gesture_stability_counter = 0  # Counter for stable gesture detection
MIN_STABILITY_COUNT = 10  # Much higher stability requirement - 10 frames
last_prediction_time = 0.0
PREDICTION_INTERVAL = 1.0  # Much slower - 1 second between predictions
GESTURE_CHANGE_BUFFER = 3.0  # Additional buffer time after gesture changes
last_gesture_change_time = 0.0  # Track when gesture last changed

# Load model (if present)
clf = None
if os.path.exists(MODEL_PATH):
    clf = joblib.load(MODEL_PATH)
    print('Loaded model.')
else:
    print('WARNING: No model found. Run train.py to create models/asl_knn.joblib')


def normalize_landmarks(landmarks):
    base = np.array(landmarks[0][:2])
    pts = np.array([lm[:2] for lm in landmarks])
    rel = pts - base
    scale = np.max(np.linalg.norm(rel, axis=1)) + 1e-6
    return (rel / scale).flatten()


def get_hand_landmarks(image, hands):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)
    if not res.multi_hand_landmarks:
        return None, None
    h, w, _ = image.shape
    lms = []
    for lm in res.multi_hand_landmarks[0].landmark:
        lms.append([lm.x, lm.y, lm.z])
    return lms, res


def annotate_and_predict(frame, hands):
    global last_char, last_emit_time, last_hand_position, gesture_stability_counter, last_prediction_time, last_gesture_change_time

    lms, res = get_hand_landmarks(frame, hands)
    char = None

    if res and res.multi_hand_landmarks:
        mp_drawing.draw_landmarks(frame, res.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)

    if clf is not None and lms is not None:
        # Calculate hand center position for movement detection
        hand_center = np.mean([lm[:2] for lm in lms], axis=0)
        
        # Check if hand has moved enough
        hand_moved = False
        if last_hand_position is not None:
            movement = np.linalg.norm(hand_center - last_hand_position)
            hand_moved = movement > HAND_MOVEMENT_THRESHOLD
        
        feat = normalize_landmarks(lms).reshape(1, -1)
        pred = clf.predict(feat)[0]
        pred_window.append(pred)
        
        # Majority vote over window
        common = Counter(pred_window).most_common(1)
        if common:
            char = common[0][0]
            # Check if this prediction appears enough times in the window
            char_count = Counter(pred_window)[char]
            if char_count >= MIN_STABILITY_COUNT:
                # Gesture is stable enough to consider
                if char == last_char:
                    gesture_stability_counter += 1
                else:
                    # New gesture detected, reset counter
                    gesture_stability_counter = 1
            else:
                # Gesture not stable enough, don't process
                char = None

        now = time.time()
        if char is not None:
            # Check if enough time has passed since last gesture change
            time_since_gesture_change = now - last_gesture_change_time
            if time_since_gesture_change < GESTURE_CHANGE_BUFFER:
                # Still in buffer period, don't process new gestures
                char = None
            else:
                # Check if gesture is stable enough OR if it's been a very long time since last detection
                if (gesture_stability_counter >= MIN_STABILITY_COUNT or 
                    (now - last_prediction_time) >= PREDICTION_INTERVAL * 4):  # Much longer timeout
                    
                    # Only process if enough time has passed since last prediction
                    if (now - last_prediction_time) >= PREDICTION_INTERVAL:
                        # Only add character if it's different or enough time has passed
                        if (char != last_char or (now - last_emit_time) > EMIT_COOLDOWN):
                            # Additional check: ensure the new gesture is detected consistently
                            if char != last_char:
                                # For new gestures, require even more stability
                                if gesture_stability_counter >= MIN_STABILITY_COUNT + 5:
                                    with text_lock:
                                        # Handle SPACE class - add actual space character
                                        if char == 'SPACE':
                                            latest_text.append(' ')
                                        else:
                                            latest_text.append(char)
                                    last_char = char
                                    last_emit_time = now
                                    last_prediction_time = now
                                    last_gesture_change_time = now  # Update gesture change time
                                    # Reset stability counter after successful detection
                                    gesture_stability_counter = 0
                            else:
                                # Same gesture, normal processing
                                with text_lock:
                                    # Handle SPACE class - add actual space character
                                    if char == 'SPACE':
                                        latest_text.append(' ')
                                    else:
                                        latest_text.append(char)
                                last_char = char
                                last_emit_time = now
                                last_prediction_time = now
                                # Reset stability counter after successful detection
                                gesture_stability_counter = 0
        
        # Update hand position
        last_hand_position = hand_center
    else:
        # No hand detected, clear prediction window and reset counters for stability
        pred_window.clear()
        last_hand_position = None
        gesture_stability_counter = 0

    # Debug info only (removed text HUD)
    debug_info = f"Stability: {gesture_stability_counter}/{MIN_STABILITY_COUNT}"
    cv2.putText(frame, debug_info, (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    
    # Add cooldown indicator
    if last_emit_time > 0:
        cooldown_remaining = max(0, EMIT_COOLDOWN - (time.time() - last_emit_time))
        if cooldown_remaining > 0:
            cooldown_text = f"Cooldown: {cooldown_remaining:.1f}s"
            cv2.putText(frame, cooldown_text, (10, frame.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
    
    # Add gesture change buffer indicator
    if last_gesture_change_time > 0:
        buffer_remaining = max(0, GESTURE_CHANGE_BUFFER - (time.time() - last_gesture_change_time))
        if buffer_remaining > 0:
            buffer_text = f"Buffer: {buffer_remaining:.1f}s"
            cv2.putText(frame, buffer_text, (10, frame.shape[0] - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,255), 2)
    
    # Add current prediction info
    if char is not None:
        pred_text = f"Detected: {char}"
        cv2.putText(frame, pred_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
    
    # Add system status
    status_text = f"System: {'READY' if char is None else 'PROCESSING'}"
    cv2.putText(frame, status_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    return frame


def video_generator():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError('Could not open webcam')

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
        model_complexity=1,
    ) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            frame = annotate_and_predict(frame, hands)

            # Encode as JPEG
            ret, jpeg = cv2.imencode('.jpg', frame)
            if not ret:
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')

    cap.release()


@app.route('/')
def index():
    has_model = os.path.exists(MODEL_PATH)
    has_image = os.path.exists(ASL_IMAGE)
    return render_template('index.html', has_model=has_model, has_image=has_image)


@app.route('/video')
def video():
    return Response(video_generator(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/text')
def text_api():
    with text_lock:
        return jsonify({'text': ''.join(latest_text)})


@app.route('/clear', methods=['POST'])
def clear_text():
    with text_lock:
        latest_text.clear()
    return jsonify({'ok': True})


@app.route('/backspace', methods=['POST'])
def backspace_text():
    with text_lock:
        if latest_text:
            latest_text.pop()
    return jsonify({'ok': True})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860, debug=True)
