# simple_face_test.py
import torch
from PIL import Image
import torchvision.transforms as T
from model import MultiTaskEffNetB0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMOTION_LABELS = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

# Test basic functionality first
print(f"Device: {DEVICE}")
print("Testing model loading...")

model = MultiTaskEffNetB0(num_emotions=len(EMOTION_LABELS))
state = torch.load("weights/final_multitask_model90.pth", map_location=DEVICE)

# Filter out unexpected keys (like log_var_e, log_var_a)
filtered_state = {k: v for k, v in state.items() if k in model.state_dict()}
model.load_state_dict(filtered_state, strict=False)
model.to(DEVICE)
model.eval()

print("✅ Model loaded successfully")

# Test image loading and processing
img = Image.open("test.JPG").convert("RGB")
print(f"Original image size: {img.size}")

# Test the transform pipeline
transform = T.Compose([
    T.Resize((224,224)),
    T.ToTensor(),
    T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

x = transform(img).unsqueeze(0).to(DEVICE)
print(f"Transformed tensor shape: {x.shape}")

# Test model inference
with torch.no_grad():
    emo_logits, auth_logits = model(x)
    print("✅ Model inference successful")
    print("Emotion:", EMOTION_LABELS[emo_logits.argmax(1).item()])
    print("Auth prob:", torch.sigmoid(auth_logits).item())

# The issue is likely with MTCNN installation, let's check what the webcam processing is doing
print("\n=== Testing webcam simulation ===")
import base64
import io

# Simulate what happens in the WebSocket handler
buffer = io.BytesIO()
img.save(buffer, format='JPEG', quality=70)  # Same quality as frontend
img_data = buffer.getvalue()
b64_string = base64.b64encode(img_data).decode()

# Add data URL prefix like the frontend does
data_url = f"data:image/jpeg;base64,{b64_string}"

# Decode like the backend does
if data_url.startswith("data:image"):
    b64 = data_url.split(",", 1)[1]

decoded_img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
print(f"Decoded image size: {decoded_img.size}")

# Test inference on decoded image
x2 = transform(decoded_img).unsqueeze(0).to(DEVICE)
with torch.no_grad():
    emo_logits2, auth_logits2 = model(x2)
    print("✅ Base64 decoded image inference successful")
    print("Emotion:", EMOTION_LABELS[emo_logits2.argmax(1).item()])
    print("Auth prob:", torch.sigmoid(auth_logits2).item())

print("\n=== CONCLUSION ===")
print("The model itself works fine. The issue is likely with MTCNN face detection.")
print("Possible causes:")
print("1. MTCNN parameters too strict for webcam images")
print("2. Lighting conditions in webcam vs test image")  
print("3. Image quality/compression from webcam")
print("4. Face size/position in webcam feed")