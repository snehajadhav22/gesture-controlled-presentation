import cv2
import mediapipe as mp
import pyautogui
import time

# ---------------- INITIAL SETUP ----------------
cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

prev_action_time = 0
delay = 1.2   # seconds between actions

# ---------------- FINGER STATE FUNCTION ----------------
def fingers_up(hand_landmarks):
    tips = [8, 12, 16, 20]  # index, middle, ring, pinky
    fingers = []

    for tip in tips:
        fingers.append(
            hand_landmarks.landmark[tip].y <
            hand_landmarks.landmark[tip - 2].y
        )

    return fingers  # [index, middle, ring, pinky]

# ---------------- MAIN LOOP ----------------
while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

            finger_state = fingers_up(hand_landmarks)
            current_time = time.time()

            # ✌️ Two fingers up → NEXT SLIDE
            if finger_state == [True, True, False, False]:
                if current_time - prev_action_time > delay:
                    pyautogui.press("right")
                    prev_action_time = current_time
                    cv2.putText(frame, "Next Slide",
                                (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0, 255, 0), 2)

            # ✊ Fist → PREVIOUS SLIDE
            if finger_state == [False, False, False, False]:
                if current_time - prev_action_time > delay:
                    pyautogui.press("left")
                    prev_action_time = current_time
                    cv2.putText(frame, "Previous Slide",
                                (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0, 0, 255), 2)

    cv2.imshow("Gesture Controlled Slides", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

# ---------------- CLEANUP ----------------
cap.release()
cv2.destroyAllWindows()
