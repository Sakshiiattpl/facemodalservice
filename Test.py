# import cv2
# import sys
# sys.path.insert(0, 'src')

# from detector import FaceDetector

# detector = FaceDetector()
# cap = cv2.VideoCapture(0)

# print("Camera open. Press Q to quit.")

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("Failed to read frame")
#         break

#     # Run face detection
#     dets = detector.detect(frame)

#     # Draw boxes around detected faces
#     for det in dets:
#         x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
#         score = det["score"]
#         cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
#         cv2.putText(frame, f"{score:.2f}", (x1, y1 - 8),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

#     # Show face count
#     label = f"Faces: {len(dets)}"
#     cv2.putText(frame, label, (10, 30),
#                 cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

#     cv2.imshow("Camera Preview - Press Q to quit", frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cap.release()
# cv2.destroyAllWindows()


import cv2
import sys
import numpy as np
sys.path.insert(0, 'src')

import onnxruntime as ort

# Load model directly and test with different thresholds
MODEL_PATH = "models/scrfd.onnx"

sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = sess.get_inputs()[0].name
print(f"Model input: {input_name}  shape: {sess.get_inputs()[0].shape}")
print(f"Model outputs: {[o.name for o in sess.get_outputs()]}")

cap = cv2.VideoCapture(0)

# Warm up
for _ in range(10):
    cap.grab()

ret, frame = cap.read()
cap.release()

if not ret:
    print("ERROR: Cannot read frame")
    sys.exit(1)

cv2.imwrite("debug_raw.jpg", frame)
print(f"Raw frame saved → debug_raw.jpg  shape={frame.shape}")

# Preprocess exactly as detector.py does
def preprocess(bgr, size=(640, 640)):
    ih, iw = bgr.shape[:2]
    scale = min(size[0]/iw, size[1]/ih)
    nw, nh = int(iw*scale), int(ih*scale)
    resized = cv2.resize(bgr, (nw, nh))
    canvas = np.zeros((size[1], size[0], 3), dtype=np.float32)
    canvas[:nh, :nw] = resized
    canvas = (canvas - 127.5) / 128.0
    blob = canvas.transpose(2,0,1)[None].astype(np.float32)
    return blob, scale

blob, scale = preprocess(frame)
print(f"Blob shape: {blob.shape}  min={blob.min():.2f}  max={blob.max():.2f}")

outputs = sess.run(None, {input_name: blob})
print(f"Number of outputs: {len(outputs)}")
for i, o in enumerate(outputs):
    print(f"  output[{i}] shape={o.shape}  max_score={o.max():.4f}")

# Check raw scores at different thresholds
print("\n--- Raw score analysis ---")
for i in range(min(3, len(outputs))):
    scores = outputs[i].ravel()
    print(f"output[{i}]: max={scores.max():.4f}  >0.1: {(scores>0.1).sum()}  >0.3: {(scores>0.3).sum()}  >0.5: {(scores>0.5).sum()}")

print("\nOpen debug_raw.jpg to see what the camera captured.")
print("If your face is clearly visible in that image but no detections above 0.3,")
print("the model may need a different input format.")