import cv2
import mediapipe as mp
import pyautogui
import os
import time
import threading
import mss
import numpy as np

# Launch BlueStacks
bluestacks_path = r"C:\Program Files\BlueStacks_nxt\HD-Player.exe"
os.startfile(bluestacks_path)
print("Launching BlueStacks...")
time.sleep(15)  # Adjust depending on BlueStacks speed

# Screen recording variables
recording = True

def record_screen(filename="game_record.avi", fps=20.0, duration=300):
    with mss.mss() as sct:
        monitor = sct.monitors[1]  # Full screen
        width, height = monitor["width"], monitor["height"]
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        out = cv2.VideoWriter(filename, fourcc, fps, (width, height))

        start_time = time.time()
        while recording and (time.time() - start_time) < duration:
            img = np.array(sct.grab(monitor))
            frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            out.write(frame)

        out.release()
        print("✅ Screen recording saved as", filename)

# Start recording thread
recording_thread = threading.Thread(target=record_screen, args=("game_record.avi", 20, 300), daemon=True)
recording_thread.start()

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Webcam setup
cap = cv2.VideoCapture(0)

prev_gesture = None
gesture_delay = 1.5
last_gesture_time = 0

def count_fingers(hand_landmarks):
    fingers = []
    tip_ids = [4, 8, 12, 16, 20]

    # Thumb
    if hand_landmarks.landmark[tip_ids[0]].x < hand_landmarks.landmark[tip_ids[0] - 1].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    for id in range(1, 5):
        if hand_landmarks.landmark[tip_ids[id]].y < hand_landmarks.landmark[tip_ids[id] - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers

def recognize_gesture(fingers):
    total = fingers.count(1)
    if total == 1 and fingers[1] == 1:
        return 'accelerate'  # 1 finger (index)
    elif total == 4 and fingers[1] == 1 and fingers[2] == 1:
        return 'brake'       # 2 fingers
    elif total == 3 and fingers[1:4] == [1, 1, 1]:
        return 'restart'     # 3 fingers
    elif total == 2 and fingers[1:5] == [1, 1, 1, 1]:
        return 'pause'       # 4 fingers
    else:
        return 'none'

def trigger_action(gesture):
    if gesture == 'accelerate':
        pyautogui.keyDown('right')
        pyautogui.keyUp('left')
        print("Accelerating")
    elif gesture == 'brake':
        pyautogui.keyDown('left')
        pyautogui.keyUp('right')
        print("Braking")
    elif gesture == 'pause':
        pyautogui.press('esc')
        print("Pause")
    elif gesture == 'restart':
        pyautogui.press('r')
        print("Restart")
    else:
        pyautogui.keyUp('right')
        pyautogui.keyUp('left')

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            fingers = count_fingers(hand_landmarks)
            gesture = recognize_gesture(fingers)
            current_time = time.time()

            if gesture != prev_gesture and current_time - last_gesture_time > gesture_delay:
                trigger_action(gesture)
                prev_gesture = gesture
                last_gesture_time = current_time

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    else:
        pyautogui.keyUp('right')
        pyautogui.keyUp('left')

    cv2.imshow("Hand Gesture Control", frame)
    if cv2.waitKey(1) == 27:  # ESC to exit
        break

# Cleanup
recording = False
recording_thread.join()
cap.release()
cv2.destroyAllWindows()
