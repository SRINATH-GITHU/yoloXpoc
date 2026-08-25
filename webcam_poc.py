import cv2
import numpy as np
import onnxruntime as ort
from plyer import notification
import time
import threading

# --- Configuration ---
MODEL_PATH = "yolox_s.onnx"
INPUT_SIZE = 640              # single side length (square input)
CONF_THRESHOLD = 0.5
NMS_THRESHOLD = 0.45
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "pottedplant", "bed", "diningtable", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]

PROHIBITED_OBJECTS = ["cell phone", "knife"]
alert_cooldown = 5
last_alert_time = 0


def preprocess(img, input_size=INPUT_SIZE):
    """Letterbox resize + normalize for YOLOX input."""
    h, w, _ = img.shape
    scale = min(input_size / h, input_size / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    padded = np.ones((input_size, input_size, 3), dtype=np.uint8) * 114
    padded[:nh, :nw, :] = resized

    # HWC->CHW, BGR->RGB
    padded = padded[:, :, ::-1].transpose(2, 0, 1)
    padded = np.ascontiguousarray(padded, dtype=np.float32)
    return padded, scale


def decode_outputs(preds, img_size, strides=(8, 16, 32)):
    """
    Raw YOLOX regression outputs are NOT pixel coordinates. Each of the 8400
    anchors corresponds to a grid cell at one of three strides (8/16/32 for
    a 640x640 input -> 80x80 + 40x40 + 20x20 = 8400 cells). cx,cy are offsets
    from the grid cell (needs + grid, * stride) and w,h are log-scaled
    (needs exp(), * stride). Mirrors YOLOX's official demo_postprocess().
    """
    grids, expanded_strides = [], []
    hsizes = [img_size // s for s in strides]
    wsizes = [img_size // s for s in strides]

    for hsize, wsize, stride in zip(hsizes, wsizes, strides):
        xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
        grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(grid)
        shape = grid.shape[:2]
        expanded_strides.append(np.full((*shape, 1), stride))

    grids = np.concatenate(grids, 1)[0]                          # (8400, 2)
    expanded_strides = np.concatenate(expanded_strides, 1)[0]    # (8400, 1)

    preds[:, :2] = (preds[:, :2] + grids) * expanded_strides
    preds[:, 2:4] = np.exp(preds[:, 2:4]) * expanded_strides
    return preds


def postprocess(output, scale, conf_thres=CONF_THRESHOLD, nms_thres=NMS_THRESHOLD):
    """
    Parses raw YOLOX output (shape [1, N, 85] or [1, 85, N]):
    columns: cx, cy, w, h, obj_conf, class_scores(80)
    Returns list of (class_name, score, x1, y1, x2, y2)
    """
    preds = np.squeeze(output[0])

    # Some YOLOX ONNX exports use [85, N] instead of [N, 85].  Convert both
    # variants to [N, 85] before selecting columns.
    if preds.ndim != 2:
        raise ValueError(f"Unexpected YOLOX output shape: {output[0].shape}")
    if preds.shape[0] == 85:
        preds = preds.T
    elif preds.shape[1] != 85:
        raise ValueError(f"Unexpected YOLOX prediction shape: {preds.shape}")

    # Decode grid-relative regression outputs into real pixel-space cx,cy,w,h
    preds = decode_outputs(preds, INPUT_SIZE)

    boxes = preds[:, :4]
    obj_conf = preds[:, 4]
    class_scores = preds[:, 5:]
    class_ids = np.argmax(class_scores, axis=1)
    class_conf = class_scores[np.arange(len(class_scores)), class_ids]
    scores = obj_conf * class_conf

    mask = scores > conf_thres
    boxes, scores, class_ids = boxes[mask], scores[mask], class_ids[mask]
    if len(boxes) == 0:
        return []

    # cx,cy,w,h -> x1,y1,x2,y2 (undo letterbox scale)
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = (cx - w / 2) / scale
    y1 = (cy - h / 2) / scale
    x2 = (cx + w / 2) / scale
    y2 = (cy + h / 2) / scale
    nms_boxes = np.stack([x1, y1, (x2 - x1), (y2 - y1)], axis=1)  # x,y,w,h for NMSBoxes

    indices = cv2.dnn.NMSBoxes(nms_boxes.tolist(), scores.tolist(), conf_thres, nms_thres)
    results = []
    if len(indices) > 0:
        for i in np.array(indices).flatten():
            results.append((COCO_CLASSES[class_ids[i]], float(scores[i]),
                             int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i])))
    return results


print("Initializing ONNX Runtime with YOLOX-S...")
session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
input_name = session.get_inputs()[0].name


def fire_notification(class_name):
    """Runs in its own thread so it doesn't compete with cv2's message loop."""
    try:
        notification.notify(
            title="Compliance Violation Detected!",
            message=f"A prohibited device ({class_name}) has been detected in your workspace.",
            app_name="WebcamMonitor",
            timeout=5
        )
        print("[DEBUG] notify() called successfully (thread)")
    except Exception as e:
        print(f"[DEBUG] notify() FAILED (thread): {e}")


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not access the webcam.")
    exit()

print("Webcam monitoring active. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    input_data, scale = preprocess(frame)
    input_data = np.expand_dims(input_data, axis=0)

    outputs = session.run(None, {input_name: input_data})
    detections = postprocess(outputs, scale)

    for class_name, score, x1, y1, x2, y2 in detections:
        if class_name in PROHIBITED_OBJECTS:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f"ALERT: {class_name} ({score:.2f})", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            current_time = time.time()
            print(f"[DEBUG] Prohibited object seen: {class_name} score={score:.2f} "
                  f"cooldown_remaining={alert_cooldown - (current_time - last_alert_time):.1f}s")
            if current_time - last_alert_time > alert_cooldown:
                threading.Thread(target=fire_notification, args=(class_name,), daemon=True).start()
                last_alert_time = current_time
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{class_name} ({score:.2f})", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imshow("On-Premise Workstation PoC Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Webcam monitor stopped safely.")