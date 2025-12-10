import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time

# ฟังก์ชันแปลงระยะนิ้วเป็นระดับเสียง 0-100
def distance_to_volume(dist, min_dist=15, max_dist=150):
    dist = max(min_dist, min(max_dist, dist))
    vol = (dist - min_dist) / (max_dist - min_dist)
    return vol * 100  # เปลี่ยนเป็น % (0-100)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

prev_vol = 0
vol_threshold = 5  # ปรับได้เพื่อไม่ให้สั่น

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]

        x1, y1 = int(hand_landmarks.landmark[8].x * w), int(hand_landmarks.landmark[8].y * h)
        x2, y2 = int(hand_landmarks.landmark[4].x * w), int(hand_landmarks.landmark[4].y * h)

        cv2.circle(frame, (x1, y1), 10, (255, 0, 0), cv2.FILLED)
        cv2.circle(frame, (x2, y2), 10, (255, 0, 0), cv2.FILLED)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

        length = np.hypot(x2 - x1, y2 - y1)
        vol_percent = distance_to_volume(length)

        # กดปุ่มเพิ่ม/ลดเสียง ถ้าระดับเสียงต่างจากก่อนหน้าเยอะพอ
        if abs(vol_percent - prev_vol) > vol_threshold:
            if vol_percent > prev_vol:
                pyautogui.press('volumeup')  # กดปุ่มเพิ่มเสียง
            else:
                pyautogui.press('volumedown')  # กดปุ่มลดเสียง
            prev_vol = vol_percent

        cv2.putText(frame, f'Volume: {int(vol_percent)}%', (30, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Volume Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
























