# app.py
import base64, io, json, os
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import uvicorn
from PIL import Image
import torch
import torchvision.transforms as T
from facenet_pytorch import MTCNN
from model import MultiTaskEffNetB0

# ------------------ CONFIG ------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMOTION_LABELS = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

transform = T.Compose([
    T.Resize((224,224)),
    T.ToTensor(),
    T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ------------------ FASTAPI ------------------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
mtcnn = None


@app.get("/")
def read_root():
    return {"message": "Service is running"}


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse("emotion.png")


@app.on_event("startup")
async def load_model():
    """Load model and MTCNN on startup."""
    global model, mtcnn
    model = MultiTaskEffNetB0(num_emotions=len(EMOTION_LABELS))

    weights_path = "./weights/final_multitask_model90.pth"
    state = torch.load(weights_path, map_location=DEVICE)

    # Filter out unexpected keys (like log_var_e, log_var_a)
    filtered_state = {k: v for k, v in state.items() if k in model.state_dict()}
    model.load_state_dict(filtered_state, strict=False)
    model.to(DEVICE).eval()

    # Init MTCNN face detector with more lenient parameters for webcam
    mtcnn = MTCNN(
        image_size=224, 
        margin=20, 
        min_face_size=20,           # Allow smaller faces
        thresholds=[0.6, 0.7, 0.7], # More lenient thresholds
        factor=0.709,               # Default scaling factor
        keep_all=False, 
        device=DEVICE
    )

    print("✅ Model + MTCNN loaded on", DEVICE)


@app.websocket("/ws/predict")
async def predict_ws(websocket: WebSocket):
    """Handle real-time predictions over WebSocket."""
    await websocket.accept()
    try:
        while True:
            msg = await websocket.receive_text()
            payload = json.loads(msg)
            b64 = payload.get("image", "")
            if not b64:
                continue
            if b64.startswith("data:image"):
                b64 = b64.split(",", 1)[1]

            # Decode base64 to PIL
            img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")

            # Improve image quality for face detection
            # Resize if image is too large (webcam images can be very large)
            max_size = 1024
            if img.width > max_size or img.height > max_size:
                img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            
            # Enhance contrast for better face detection
            from PIL import ImageEnhance
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(1.2)  # Slightly increase contrast

            # ------------------ FACE DETECTION ------------------
            boxes, probs = mtcnn.detect(img)
            if boxes is None:
                # Try with even more relaxed parameters as fallback
                mtcnn_relaxed = MTCNN(
                    image_size=224, 
                    margin=10,              # Smaller margin
                    min_face_size=15,       # Even smaller minimum face size
                    thresholds=[0.5, 0.6, 0.6],  # Very lenient thresholds
                    factor=0.8,             # Larger scaling steps
                    keep_all=False, 
                    device=DEVICE
                )
                boxes, probs = mtcnn_relaxed.detect(img)
                
            if boxes is None:
                await websocket.send_text(json.dumps({"error": "No face detected. Please ensure your face is well-lit and clearly visible."}))
                continue

            # Crop face for model input (use first box only)
            x1, y1, x2, y2 = [int(v) for v in boxes[0]]
            face_width = x2 - x1
            face_height = y2 - y1
            
            # Log face detection info for debugging
            print(f"🔍 Face detected: ({x1},{y1},{x2},{y2}) size={face_width}x{face_height}, confidence={probs[0]:.3f}")
            
            face_pil = img.crop((x1, y1, x2, y2)).resize((224,224))
            x = transform(face_pil).unsqueeze(0).to(DEVICE)

            # ------------------ INFERENCE ------------------
            with torch.no_grad():
                emo_logits, auth_logits = model(x)
                emo_probs = torch.softmax(emo_logits, 1).cpu().numpy()[0]
                auth_prob = torch.sigmoid(auth_logits.squeeze()).cpu().item()

            top_idx = int(torch.argmax(emo_logits, 1).cpu().item())
            emotion_label = EMOTION_LABELS[top_idx]
            auth_label = "Genuine" if auth_prob >= 0.5 else "Fake"

            resp = {
                "emotion": {
                    "label": emotion_label,
                    "score": float(emo_probs[top_idx]),
                    "probs": {l: float(p) for l, p in zip(EMOTION_LABELS, emo_probs)}
                },
                "authenticity": {
                    "label": auth_label,
                    "genuine_prob": float(auth_prob)
                },
                "face_box": {
                    "x": int(x1),
                    "y": int(y1),
                    "w": int(x2 - x1),
                    "h": int(y2 - y1)
                }
            }

            # Debug log
            print(f"🧠 Prediction → Emotion: {emotion_label} ({emo_probs[top_idx]:.2f}), "
                  f"Authenticity: {auth_label} ({auth_prob:.2f})")

            await websocket.send_text(json.dumps(resp))

    except WebSocketDisconnect:
        print("❌ Client disconnected")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port)
