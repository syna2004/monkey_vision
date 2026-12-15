import cv2, time
from ultralytics import YOLO

model = YOLO("runs/detect/runs/detect/train-11/weights/best.pt") 
cap = cv2.VideoCapture("rtsp://user:pass@192.168.1.10:554/stream1") # PLACEHOLDER

last_alert = 0
COOLDOWN = 60        # seconds between alerts
CONF = 0.6           # confidence threshold
CONSEC = 3           # frames in a row before alerting

streak = 0
while True:
    ok, frame = cap.read()
    if not ok:
        cap.release(); time.sleep(5)
        cap = cv2.VideoCapture("rtsp://...")   # reconnect
        continue

    results = model(frame, conf=CONF, verbose=False)[0]
    found = len(results.boxes) > 0
    streak = streak + 1 if found else 0

    if streak >= CONSEC and time.time() - last_alert > COOLDOWN:
        cv2.imwrite("alert.jpg", results.plot())
        send_alert("alert.jpg")             # TODO -- need to configure some type of alert, preferably the same hooter
        last_alert = time.time()