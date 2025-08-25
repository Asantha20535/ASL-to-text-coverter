import os
import string
import time
import numpy as np
import cv2
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

SAVE_DIR = 'models'
MODEL_PATH = os.path.join(SAVE_DIR, 'asl_knn.joblib')

os.makedirs(SAVE_DIR, exist_ok=True)

# Simple landmark normalize: wrist-relative, scale by max distance (xy only)
def normalize_landmarks(landmarks):
    # landmarks: list of 21 (x,y,z) in image-relative [0,1]
    base = np.array(landmarks[0][:2])  # wrist
    pts = np.array([lm[:2] for lm in landmarks])
    rel = pts - base
    scale = np.max(np.linalg.norm(rel, axis=1)) + 1e-6
    norm = (rel / scale).flatten()
    return norm


def get_hand_landmarks(image, hands):
    # image: BGR
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)
    if not res.multi_hand_landmarks:
        return None
    # Take the first detected hand only (single-hand A–Z)
    hand_lms = res.multi_hand_landmarks[0]
    h, w, _ = image.shape
    landmarks = []
    for lm in hand_lms.landmark:
        landmarks.append([lm.x, lm.y, lm.z])
    return landmarks


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print('ERROR: Could not open webcam.')
        return

    classes = list(string.ascii_uppercase) + ['SPACE']  # Add SPACE as a class
    current_label = 'A'
    X, y = [], []
    
    # Capture timing controls
    last_capture_time = 0
    capture_cooldown = 1.0  # 3 seconds between captures - ADJUST THIS VALUE TO MAKE IT SLOWER/FASTER
    capture_countdown = 0  # Visual countdown for capture
    
    print('Controls: A–Z to choose label | ` to capture | SPACE to train space gesture | - to train | / to quit')
    print(f'Capture cooldown: {capture_cooldown} seconds between captures')
    print('TIP: Change capture_cooldown value in the code to make it slower (e.g., 5.0 for 5 seconds)')

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            landmarks = get_hand_landmarks(frame, hands)

            # Draw landmarks for feedback
            if landmarks is not None:
                # Rebuild landmark proto for drawing
                h, w, _ = frame.shape
                hand_landmarks = mp_hands.HandLandmark
                # Using results again to draw is simpler; run mediapipe again:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)
                if res.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, res.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)

            # HUD
            # Show current label with different color for SPACE
            if current_label == 'SPACE':
                cv2.putText(frame, f'Label: SPACE', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)  # Cyan for SPACE
            else:
                cv2.putText(frame, f'Label: {current_label}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
            
            cv2.putText(frame, f'Samples: {len(y)}', (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,255,200), 2)
            cv2.putText(frame, '`=capture  SPACE=space  -=train  /=quit', (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,255), 2)
            
            # Show capture cooldown status
            current_time = time.time()
            if current_time - last_capture_time < capture_cooldown:
                remaining = capture_cooldown - (current_time - last_capture_time)
                cv2.putText(frame, f'Capture cooldown: {remaining:.1f}s', (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            else:
                cv2.putText(frame, 'Ready to capture!', (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            cv2.imshow('ASL Capture/Train', frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('/'):
                break
            elif key == ord('-'):
                if len(y) < 10:
                    print('Collect more samples first!')
                    continue
                X_arr = np.array(X)
                y_arr = np.array(y)
                X_tr, X_te, y_tr, y_te = train_test_split(X_arr, y_arr, test_size=0.15, stratify=y_arr, random_state=42)
                clf = KNeighborsClassifier(n_neighbors=5, weights='distance')
                clf.fit(X_tr, y_tr)
                pred = clf.predict(X_te)
                acc = accuracy_score(y_te, pred)
                print(f'Validation accuracy: {acc:.3f}')
                joblib.dump(clf, MODEL_PATH)
                print(f'Saved model to {MODEL_PATH}')
            elif key == 96:  # ` key (backtick)
                current_time = time.time()
                if landmarks is not None:
                    # Check if enough time has passed since last capture
                    if current_time - last_capture_time >= capture_cooldown:
                        feat = normalize_landmarks(landmarks)
                        X.append(feat)
                        y.append(current_label)
                        last_capture_time = current_time
                        print(f'Captured sample for {current_label}')
                    else:
                        remaining_time = capture_cooldown - (current_time - last_capture_time)
                        print(f'Wait {remaining_time:.1f}s before next capture')
                else:
                    print('No hand detected. Position your hand in view.')
            elif key == 32:  # SPACE key
                current_label = 'SPACE'
                print('Selected SPACE gesture for training')
            elif chr(key).upper() in classes:
                current_label = chr(key).upper()
                print(f'Selected letter: {current_label}')

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()