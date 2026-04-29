import os, math, time, platform, threading, base64, pickle
import cv2, numpy as np, pyautogui
import screen_brightness_control as sbc
from pynput import mouse, keyboard
from pynput.mouse import Button
from pynput.keyboard import Key
from pycaw.pycaw import AudioUtilities
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from tensorflow.keras.models import load_model

app = Flask(__name__)
CORS(app)

_BASE = os.path.dirname(os.path.abspath(__file__))
_HAND_MODEL = os.path.join(_BASE, 'model', 'hand_landmarker.task')

# ── Sign Language Model ───────────────────────────────────────────────────────
lstm_model = load_model(os.path.join(_BASE, 'model', 'modellstm.h5'))
with open(os.path.join(_BASE, 'model', 'label_encoder.pkl'), 'rb') as f:
    label_encoder = pickle.load(f)

labels_dict = {i: c for i, c in enumerate('ABCDEFGHIJKLMNOPQRSTUVWXYZ')}
sentence = []

# ── MediaPipe — Sign Language (IMAGE mode) ────────────────────────────────────
sl_detector = mp_vision.HandLandmarker.create_from_options(
    mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=_HAND_MODEL),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2, min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3))

# ── MediaPipe — Gesture (VIDEO mode) ─────────────────────────────────────────
gc_detector = mp_vision.HandLandmarker.create_from_options(
    mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=_HAND_MODEL),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1, min_hand_detection_confidence=0.8,
        min_hand_presence_confidence=0.8, min_tracking_confidence=0.8))

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)]

# ── Mode State ────────────────────────────────────────────────────────────────
current_mode = "SIGN"
mode_lock = threading.Lock()
_gc_lock = threading.Lock()   # serialise gc_detector VIDEO mode calls

# ── Gesture Globals ───────────────────────────────────────────────────────────
mouse_controller = mouse.Controller()
keyboard_controller = keyboard.Controller()
screen_w, screen_h = pyautogui.size()
pyautogui.FAILSAFE = False
devices = AudioUtilities.GetSpeakers()
g_volume = devices.EndpointVolume

CAM_MARGIN = 80
MIN_D, MAX_D = 0.02, 0.30
VOL_MIN_Y, VOL_MAX_Y = 1.0, 0.0
last_gesture_time = 0
GESTURE_COOLDOWN = 1.0
task_view_active = False
start_menu_active = False

_gc_frame_ts = 0


# ── Gesture Helpers (unchanged logic) ─────────────────────────────────────────
def dist(p1, p2): return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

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
    d1, d2 = dist(lm[8],lm[5]), dist(lm[12],lm[9])
    if d1<th and d2<th: pyautogui.doubleClick(); cv2.waitKey(250); return "DOUBLE"
    if d1<th: mouse_controller.click(Button.left); cv2.waitKey(150); return "LEFT"
    if d2<th: mouse_controller.click(Button.right); cv2.waitKey(150); return "RIGHT"
    return "READY"

def scroll(norm): pyautogui.scroll(80 if norm[4][1]<norm[3][1] else -80)

def shortcut(task=False):
    global last_gesture_time
    if time.time()-last_gesture_time < GESTURE_COOLDOWN: return
    last_gesture_time = time.time()
    if platform.system() != "Windows": return
    keyboard_controller.press(Key.cmd_l)
    if task:
        keyboard_controller.press(Key.tab); keyboard_controller.release(Key.tab)
    keyboard_controller.release(Key.cmd_l)

def draw_bar(frame, x, val, label, color):
    h, y = 220, 120; fill = int(h*val/100)
    cv2.rectangle(frame,(x,y),(x+30,y+h),(200,200,200),2)
    cv2.rectangle(frame,(x,y+h-fill),(x+30,y+h),color,-1)
    cv2.putText(frame,f"{val}%",(x-10,y+h+30),0,0.7,color,2)
    cv2.putText(frame,label,(x-10,y-10),0,0.6,color,2)

def brightness(frame, lm, norm):
    d = dist(norm[4],norm[8])
    val = int(min(max((d-MIN_D)/(MAX_D-MIN_D)*100,0),100))
    try: sbc.set_brightness(val)
    except: pass
    cv2.line(frame,(int(lm[4][0]),int(lm[4][1])),(int(lm[8][0]),int(lm[8][1])),(255,0,255),2)
    draw_bar(frame,30,val,"BRIGHT",(0,255,0))

def volume_ctrl(frame, norm, w):
    global VOL_MIN_Y, VOL_MAX_Y
    y = norm[8][1]; VOL_MIN_Y=min(VOL_MIN_Y,y); VOL_MAX_Y=max(VOL_MAX_Y,y)
    if abs(VOL_MAX_Y-VOL_MIN_Y)<0.05: return
    val = max(0,min(100,int((VOL_MAX_Y-y)/(VOL_MAX_Y-VOL_MIN_Y)*100)))
    try: g_volume.SetMasterVolumeLevelScalar(val/100, None)
    except: pass
    draw_bar(frame,w-60,val,"VOL",(255,120,0))

def draw_header(frame, mode, act):
    cv2.rectangle(frame,(0,0),(frame.shape[1],60),(20,20,20),-1)
    cv2.putText(frame,f"MODE: {mode}",(20,40),0,1,(0,255,255),2)
    cv2.putText(frame,f"ACTION: {act}",(frame.shape[1]-250,40),0,1,(0,200,255),2)

def draw_hand(frame, hand_lm, w, h):
    pts = [(int(lm.x*w),int(lm.y*h)) for lm in hand_lm]
    for a,b in HAND_CONNECTIONS: cv2.line(frame,pts[a],pts[b],(0,200,0),2)
    for pt in pts: cv2.circle(frame,pt,4,(255,50,50),-1)


# ── Sign Language Helpers ─────────────────────────────────────────────────────
def extract_landmarks(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = sl_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.hand_landmarks: return None
    data_aux = []
    for hand_lm in result.hand_landmarks:
        x_=[lm.x for lm in hand_lm]; y_=[lm.y for lm in hand_lm]; z_=[lm.z for lm in hand_lm]
        for lm in hand_lm:
            data_aux += [lm.x-min(x_), lm.y-min(y_), lm.z-min(z_)]
    return data_aux

def padding_data(item, length):
    item = list(item)
    return item[:length] if len(item)>length else item+[0]*(length-len(item))


# ── /gesture_frame — browser sends frame, backend processes & returns JPEG ────
@app.route('/gesture_frame', methods=['POST'])
def gesture_frame_endpoint():
    global current_mode, task_view_active, start_menu_active
    global _all_fingers_start, _last_toggle_time, _gc_frame_ts

    data = request.get_json()
    decoded = base64.b64decode(data['image'].split(',')[1])
    nparr = np.frombuffer(decoded, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        return Response(b'', mimetype='image/jpeg')

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    now = time.time()

    with _gc_lock:
        with mode_lock: active_mode = current_mode
        _gc_frame_ts = max(_gc_frame_ts+1, int(now*1000))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = gc_detector.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), _gc_frame_ts)

        # Mode only switches via button (/set_mode) — no gesture toggle

        # ── Gesture control (GESTURE mode) ───────────────────────────────
        if active_mode == "GESTURE":
            mode, act = "NONE", "NONE"
            task_gesture = False; start_gesture = False

            if result.hand_landmarks:
                for i, hand_lm in enumerate(result.hand_landmarks):
                    label = result.handedness[i][0].category_name
                    lm_px = [(l.x*w, l.y*h) for l in hand_lm]
                    norm  = [(l.x, l.y)      for l in hand_lm]
                    draw_hand(frame, hand_lm, w, h)
                    f = fingers(norm, label)
                    palm = dist(lm_px[0],lm_px[5]); th = palm*0.5

                    if not any(f): mode = "STOP"
                    elif f[0] and f[1] and f[2] and not f[3]:
                        move(lm_px[8][0],lm_px[8][1],w,h); mode,act="CURSOR","MOVE"
                    elif f[0] and not any(f[1:]):
                        scroll(norm); mode="SCROLL"
                    elif f[0] and f[1] and not f[2] and not f[3] and f[4]:
                        task_gesture=True
                        if not task_view_active: shortcut(task=True); task_view_active=True
                        mode="TASK"
                    elif f[1] and f[2] and f[3] and not f[0] and not f[4]:
                        volume_ctrl(frame,norm,w); mode="VOLUME"
                    elif f[0] and f[1] and not any(f[2:]):
                        brightness(frame,lm_px,norm); mode="BRIGHT"
                    elif f[2] and f[3] and f[4] and not f[1] and dist(norm[4],norm[8])<0.05:
                        start_gesture=True
                        if not start_menu_active: shortcut(task=False); start_menu_active=True
                        mode="START"
                    elif not f[0] and f[1] and f[2] and not f[3]:
                        act=click(lm_px,th); mode="CLICK"

            if not task_gesture: task_view_active=False
            if not start_gesture: start_menu_active=False
            draw_header(frame, mode, act)
            cv2.rectangle(frame,(CAM_MARGIN,CAM_MARGIN),(w-CAM_MARGIN,h-CAM_MARGIN),(0,255,255),1)
            if mode=="STOP": cv2.putText(frame,"PAUSED",(w//2-80,h//2),0,1.5,(0,0,255),3)

        else:  # SIGN mode overlay
            cv2.rectangle(frame,(0,0),(w,60),(20,20,20),-1)
            cv2.putText(frame,"SIGN MODE  |  Gesture Controller Idle",
                        (20,40),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,200,255),2)
            cv2.putText(frame,"Use the button in the browser to switch to GESTURE mode",
                        (20,h-20),cv2.FONT_HERSHEY_SIMPLEX,0.5,(200,200,200),1)

    # Encode and return annotated frame
    _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    resp = Response(buf.tobytes(), mimetype='image/jpeg')
    with mode_lock: resp.headers['X-Mode'] = current_mode
    return resp


# ── Existing Endpoints (unchanged) ────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.80   # only accept predictions above 80%

@app.route('/predict', methods=['POST'])
def predict():
    with mode_lock:
        if current_mode != "SIGN":
            return jsonify({'character': '', 'confidence': 0.0})
    data = request.get_json()
    # Try flipped frame first (matches webcam mirror view), then original
    decoded = base64.b64decode(data['image'].split(',')[1])
    img = cv2.imdecode(np.frombuffer(decoded, np.uint8), cv2.IMREAD_COLOR)
    if img is None: return jsonify({'character': '', 'confidence': 0.0})
    img_flip = cv2.flip(img, 1)
    landmarks = extract_landmarks(img_flip) or extract_landmarks(img)
    if landmarks is None: return jsonify({'character': '', 'confidence': 0.0})
    padded = padding_data(landmarks, 63)
    input_data = np.asarray(padded).reshape(1,1,63).astype(np.float32)
    y_pred = lstm_model.predict(input_data)
    confidence = float(np.max(y_pred))
    if confidence < CONFIDENCE_THRESHOLD:
        return jsonify({'character': '', 'confidence': round(confidence,2)})
    predicted_class = np.argmax(y_pred, axis=1)[0]
    predicted_label = label_encoder.inverse_transform([predicted_class])[0]
    char = labels_dict[int(predicted_label)]
    return jsonify({'character': char, 'confidence': round(confidence,2)})

@app.route('/clear', methods=['POST'])
def clear():
    global sentence; sentence = []
    return jsonify({'status': 'cleared'})

@app.route('/set_mode', methods=['POST'])
def set_mode():
    global current_mode
    new_mode = request.get_json().get('mode','').upper()
    if new_mode not in ('SIGN','GESTURE'):
        return jsonify({'error': 'Use SIGN or GESTURE'}), 400
    with mode_lock: current_mode = new_mode
    return jsonify({'mode': current_mode})

@app.route('/get_mode', methods=['GET'])
def get_mode():
    with mode_lock: return jsonify({'mode': current_mode})

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)
