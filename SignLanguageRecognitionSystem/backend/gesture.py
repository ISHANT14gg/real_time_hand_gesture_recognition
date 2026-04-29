import cv2
import mediapipe as mp
import pyautogui
import math
import platform
import time
import screen_brightness_control as sbc
from pynput import mouse, keyboard
from pynput.mouse import Button
from pynput.keyboard import Key
from pycaw.pycaw import AudioUtilities

mouse_controller = mouse.Controller()
keyboard_controller = keyboard.Controller()
screen_w, screen_h = pyautogui.size()
pyautogui.FAILSAFE = False

devices = AudioUtilities.GetSpeakers()
volume = devices.EndpointVolume

CAM_MARGIN = 80
MIN_D, MAX_D = 0.02, 0.30

VOL_MIN_Y = 1.0
VOL_MAX_Y = 0.0

last_gesture_time = 0
GESTURE_COOLDOWN = 1.0
task_view_active = False
start_menu_active = False

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.8, min_tracking_confidence=0.8)
draw_utils = mp.solutions.drawing_utils


def dist(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])


def fingers(lm, handed):
    thumb = lm[4][0] < lm[3][0] if handed == "Right" else lm[4][0] > lm[3][0]
    res = [thumb]
    for t, p in [(8,6),(12,10),(16,14),(20,18)]:
        res.append(lm[t][1] < lm[p][1])
    return res


def move(ix, iy, w, h):
    sx = (ix-CAM_MARGIN)*screen_w/(w-2*CAM_MARGIN)
    sy = (iy-CAM_MARGIN)*screen_h/(h-2*CAM_MARGIN)
    pyautogui.moveTo(int(max(0,min(screen_w,sx))), int(max(0,min(screen_h,sy))), _pause=False)


def click(lm, th):
    d1 = dist(lm[8], lm[5])
    d2 = dist(lm[12], lm[9])
    if d1 < th and d2 < th:
        pyautogui.doubleClick(); cv2.waitKey(250); return "DOUBLE"
    if d1 < th:
        mouse_controller.click(Button.left); cv2.waitKey(150); return "LEFT"
    if d2 < th:
        mouse_controller.click(Button.right); cv2.waitKey(150); return "RIGHT"
    return "READY"


def scroll(norm):
    pyautogui.scroll(80 if norm[4][1] < norm[3][1] else -80)


def shortcut(task=False):
    global last_gesture_time
    if time.time() - last_gesture_time < GESTURE_COOLDOWN:
        return
    last_gesture_time = time.time()

    if platform.system() != "Windows":
        return

    keyboard_controller.press(Key.cmd_l)
    if task:
        keyboard_controller.press(Key.tab)
        keyboard_controller.release(Key.tab)
    keyboard_controller.release(Key.cmd_l)


def draw_bar(frame, x, val, label, color):
    h, y = 220, 120
    fill = int(h * val / 100)
    cv2.rectangle(frame, (x, y), (x+30, y+h), (200,200,200), 2)
    cv2.rectangle(frame, (x, y+h-fill), (x+30, y+h), color, -1)
    cv2.putText(frame, f"{val}%", (x-10, y+h+30), 0, 0.7, color, 2)
    cv2.putText(frame, label, (x-10, y-10), 0, 0.6, color, 2)


def brightness(frame, lm, norm):
    d = dist(norm[4], norm[8])
    val = int(min(max((d-MIN_D)/(MAX_D-MIN_D)*100,0),100))
    try: sbc.set_brightness(val)
    except: pass

    cv2.line(frame,(int(lm[4][0]),int(lm[4][1])),(int(lm[8][0]),int(lm[8][1])),(255,0,255),2)
    draw_bar(frame, 30, val, "BRIGHT", (0,255,0))


def volume_ctrl(frame, norm, w):
    global VOL_MIN_Y, VOL_MAX_Y
    y = norm[8][1]

    VOL_MIN_Y = min(VOL_MIN_Y, y)
    VOL_MAX_Y = max(VOL_MAX_Y, y)

    if abs(VOL_MAX_Y - VOL_MIN_Y) < 0.05:
        return

    val = int((VOL_MAX_Y - y)/(VOL_MAX_Y - VOL_MIN_Y)*100)
    val = max(0, min(100, val))

    try: volume.SetMasterVolumeLevelScalar(val/100, None)
    except: pass

    draw_bar(frame, w-60, val, "VOL", (255,120,0))


def draw_header(frame, mode, act):
    cv2.rectangle(frame, (0,0), (frame.shape[1], 60), (20,20,20), -1)
    cv2.putText(frame, f"MODE: {mode}", (20,40), 0, 1, (0,255,255), 2)
    cv2.putText(frame, f"ACTION: {act}", (frame.shape[1]-250,40), 0, 1, (0,200,255), 2)


def main():
    global task_view_active, start_menu_active

    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame,1)
        h,w,_ = frame.shape
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        mode, act = "NONE", "NONE"
        task_gesture = False
        start_gesture = False

        if res.multi_hand_landmarks:
            for i, hand in enumerate(res.multi_hand_landmarks):
                label = res.multi_handedness[i].classification[0].label
                lm = [(l.x*w,l.y*h) for l in hand.landmark]
                norm = [(l.x,l.y) for l in hand.landmark]

                draw_utils.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                f = fingers(norm, label)

                palm = dist(lm[0], lm[5])
                th = palm * 0.5

                if not any(f):
                    mode = "STOP"

                elif f[0] and f[1] and f[2] and not f[3]:
                    move(lm[8][0], lm[8][1], w, h)
                    mode, act = "CURSOR", "MOVE"

                elif f[0] and not any(f[1:]):
                    scroll(norm)
                    mode = "SCROLL"

                elif f[0] and f[1] and not f[2] and not f[3] and f[4]:
                    task_gesture = True
                    if not task_view_active:
                        shortcut(task=True)
                        task_view_active = True
                    mode = "TASK"

                elif f[1] and f[2] and f[3] and not f[0] and not f[4]:
                    volume_ctrl(frame, norm, w)
                    mode = "VOLUME"

                elif f[0] and f[1] and not any(f[2:]):
                    brightness(frame, lm, norm)
                    mode = "BRIGHT"

                elif f[2] and f[3] and f[4] and not f[1] and dist(norm[4],norm[8])<0.05:
                    start_gesture = True
                    if not start_menu_active:
                        shortcut(task=False)
                        start_menu_active = True
                    mode = "START"

                elif not f[0] and f[1] and f[2] and not f[3]:
                    act = click(lm, th)
                    mode = "CLICK"

        if not task_gesture:
            task_view_active = False

        if not start_gesture:
            start_menu_active = False

        draw_header(frame, mode, act)
        cv2.rectangle(frame,(CAM_MARGIN,CAM_MARGIN),(w-CAM_MARGIN,h-CAM_MARGIN),(0,255,255),1)

        if mode == "STOP":
            cv2.putText(frame, "PAUSED", (w//2-80, h//2), 0, 1.5, (0,0,255), 3)

        cv2.imshow("Gesture Controller", frame)
        if cv2.waitKey(1) & 0xFF == ord('x'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()