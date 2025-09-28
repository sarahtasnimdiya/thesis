# debug_face_detection.py
import torch
from PIL import Image
import torchvision.transforms as T
from facenet_pytorch import MTCNN
import base64
import io

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize MTCNN with same parameters as in app.py
mtcnn = MTCNN(image_size=224, margin=20, keep_all=False, device=DEVICE)

print(f"✅ MTCNN loaded on {DEVICE}")

# Test with the existing test image
print("\n=== Testing with test.JPG ===")
img = Image.open("test.JPG").convert("RGB")
print(f"Original image size: {img.size}")

boxes, probs = mtcnn.detect(img)
print(f"Detected boxes: {boxes}")
print(f"Detection probabilities: {probs}")

if boxes is not None:
    print(f"✅ Face detected! Number of faces: {len(boxes)}")
    for i, (box, prob) in enumerate(zip(boxes, probs)):
        x1, y1, x2, y2 = [int(v) for v in box]
        print(f"Face {i+1}: Box({x1}, {y1}, {x2}, {y2}), Confidence: {prob:.3f}")
else:
    print("❌ No face detected in test image!")

# Test with different MTCNN parameters to see if detection improves
print("\n=== Testing with relaxed MTCNN parameters ===")
mtcnn_relaxed = MTCNN(
    image_size=224, 
    margin=20, 
    min_face_size=20,  # Lower minimum face size
    thresholds=[0.6, 0.7, 0.7],  # Lower thresholds
    factor=0.709,
    keep_all=False, 
    device=DEVICE
)

boxes2, probs2 = mtcnn_relaxed.detect(img)
print(f"Relaxed detection - Boxes: {boxes2}")
print(f"Relaxed detection - Probabilities: {probs2}")

if boxes2 is not None:
    print(f"✅ Relaxed MTCNN detected {len(boxes2)} faces")
else:
    print("❌ Relaxed MTCNN also found no faces")

# Simulate webcam image processing (base64 encoding/decoding)
print("\n=== Testing base64 image processing (simulating webcam) ===")
from io import BytesIO
import base64

# Convert image to base64 like the webcam would do
buffer = BytesIO()
img.save(buffer, format='JPEG', quality=70)  # Same quality as in app.js
img_data = buffer.getvalue()
b64_string = base64.b64encode(img_data).decode()

# Decode it back like in the WebSocket handler
decoded_img = Image.open(io.BytesIO(base64.b64decode(b64_string))).convert("RGB")
print(f"Decoded image size: {decoded_img.size}")

boxes3, probs3 = mtcnn.detect(decoded_img)
print(f"Base64 processed image - Boxes: {boxes3}")
print(f"Base64 processed image - Probabilities: {probs3}")

if boxes3 is not None:
    print(f"✅ Base64 processed image detected {len(boxes3)} faces")
else:
    print("❌ Base64 processing may be causing the issue!")