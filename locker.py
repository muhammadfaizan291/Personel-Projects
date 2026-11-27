import cv2
import ctypes
import time
import threading
from PIL import Image, ImageDraw
import pystray
import sys
import os

# Import the new YOLO engine
from ultralytics import YOLO

def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# Initialize YOLOv8 Nano (the fastest version)
# On the very first run, it will automatically download the ~6MB yolov8n.pt model file.
model_path = resource_path('yolov8n.pt')
model = YOLO(model_path)

running = True
is_paused = False

def create_icon_image():
    # Let's make the tray icon RED so you know you are running the new YOLO version!
    image = Image.new('RGB', (64, 64), color='black')
    dc = ImageDraw.Draw(image)
    dc.rectangle([16, 16, 48, 48], fill='red')
    return image

def main_loop():
    global running, is_paused
    cap = cv2.VideoCapture(0)
    time.sleep(1)
    last_seen = time.time()
    
    timeout_seconds = 5 

    while running:
        if is_paused:
            if cap is not None and cap.isOpened():
                cap.release()
            time.sleep(1)
            last_seen = time.time()
            continue
        else:
            if cap is None or not cap.isOpened():
                cap = cv2.VideoCapture(0)
                time.sleep(1)
                last_seen = time.time()

        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            continue

        results = model.predict(frame, classes=[0], verbose=False)

        person_is_close = False
        frame_height, frame_width = frame.shape[:2]

        for box in results[0].boxes:
            _, _, box_w, box_h = box.xywh[0].tolist()

            if box_h > (frame_height * 0.40):
                person_is_close = True
                break

        if person_is_close:
            last_seen = time.time()

        if time.time() - last_seen > timeout_seconds:
            ctypes.windll.user32.LockWorkStation()
            last_seen = time.time()
            time.sleep(5)

        time.sleep(0.1)

    if cap is not None and cap.isOpened():
        cap.release()

def toggle_pause(icon, item):
    global is_paused
    is_paused = not is_paused
    icon.update_menu()

def on_exit(icon, item):
    global running
    running = False
    icon.stop()

def run_tray():
    icon = pystray.Icon(
        "AutoLock_YOLO",
        create_icon_image(),
        "AutoLock (YOLOv8) Running",
        menu=pystray.Menu(
            pystray.MenuItem("Pause / Resume", toggle_pause, checked=lambda item: is_paused),
            pystray.MenuItem("Exit", on_exit)
        )
    )
    
    detector_thread = threading.Thread(target=main_loop, daemon=True)
    detector_thread.start()
    icon.run()

if __name__ == "__main__":
    run_tray()