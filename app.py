# app.py - Complete MediaPipe + Emotion/Authenticity Detection Service
import base64, io, json, os
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import uvicorn
from PIL import Image
import cv2
import numpy as np
import mediapipe as mp

# Import your model (we'll handle the torch import issue)
try:
    import torch
    import torchvision.transforms as T
    from model import MultiTaskEffNetB0
    TORCH_AVAILABLE = True
    print("✅ PyTorch imported successfully")
except ImportError as e:
    print(f"⚠️ PyTorch import failed: {e}")
    print("🔄 Running in MediaPipe-only mode")
    TORCH_AVAILABLE = False

# ------------------ CONFIG ------------------
if TORCH_AVAILABLE:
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
mp_face_detection = None
mp_drawing = None


@app.get("/")
def read_root():
    return FileResponse("index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    if os.path.exists("emotion.png"):
        return FileResponse("emotion.png")
    return {"status": "no favicon"}


@app.on_event("startup")
async def load_model():
    """Load MediaPipe face detector and your trained model on startup."""
    global model, mp_face_detection, mp_drawing
    
    # Load MediaPipe Face Detection
    mp_face_detection = mp.solutions.face_detection.FaceDetection(
        model_selection=0,  # 0 for close-range (webcam), 1 for full-range
        min_detection_confidence=0.7  # Higher confidence = fewer false positives
    )
    mp_drawing = mp.solutions.drawing_utils
    print("✅ MediaPipe face detector loaded successfully")

    # Load your trained model if PyTorch is available
    if TORCH_AVAILABLE:
        try:
            model = MultiTaskEffNetB0(num_emotions=len(EMOTION_LABELS))
            weights_path = "./weights/final_multitask_model90.pth"
            
            if os.path.exists(weights_path):
                state = torch.load(weights_path, map_location=DEVICE)
                # Filter out unexpected keys (like log_var_e, log_var_a)
                filtered_state = {k: v for k, v in state.items() if k in model.state_dict()}
                model.load_state_dict(filtered_state, strict=False)
                model.to(DEVICE).eval()
                print(f"✅ Emotion/Authenticity model loaded successfully on {DEVICE}")
            else:
                print(f"⚠️ Model weights not found at {weights_path}")
                model = None
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            model = None
    else:
        print("⚠️ PyTorch not available, using mock predictions")


def predict_emotion_authenticity(face_image):
    """Predict emotion and authenticity from face image."""
    if not TORCH_AVAILABLE or model is None:
        # Return mock predictions
        return {
            "emotion": {"label": "Happy", "score": 0.85, "probs": {"Happy": 0.85, "Neutral": 0.15}},
            "authenticity": {"label": "Genuine", "genuine_prob": 0.92}
        }
    
    try:
        # Preprocess the face image
        face_pil = face_image.resize((224, 224))
        x_tensor = transform(face_pil).unsqueeze(0).to(DEVICE)
        
        # Run inference
        with torch.no_grad():
            emo_logits, auth_logits = model(x_tensor)
            emo_probs = torch.softmax(emo_logits, 1).cpu().numpy()[0]
            auth_prob = torch.sigmoid(auth_logits.squeeze()).cpu().item()

        top_idx = int(torch.argmax(emo_logits, 1).cpu().item())
        emotion_label = EMOTION_LABELS[top_idx]
        auth_label = "Genuine" if auth_prob >= 0.5 else "Fake"

        return {
            "emotion": {
                "label": emotion_label,
                "score": float(emo_probs[top_idx]),
                "probs": {l: float(p) for l, p in zip(EMOTION_LABELS, emo_probs)}
            },
            "authenticity": {
                "label": auth_label,
                "genuine_prob": float(auth_prob)
            }
        }
        
    except Exception as e:
        print(f"❌ Model prediction error: {e}")
        # Return mock predictions on error
        return {
            "emotion": {"label": "Neutral", "score": 0.5, "probs": {"Neutral": 0.5}},
            "authenticity": {"label": "Unknown", "genuine_prob": 0.5}
        }


@app.websocket("/ws/predict")
async def predict_ws(websocket: WebSocket):
    """Handle real-time predictions over WebSocket."""
    await websocket.accept()
    print("🔗 WebSocket connection accepted")
    
    try:
        while True:
            msg = await websocket.receive_text()
            payload = json.loads(msg)
            b64 = payload.get("image", "")
            if not b64:
                continue
                
            if b64.startswith("data:image"):
                b64 = b64.split(",", 1)[1]

            try:
                # Decode base64 to PIL
                img_data = base64.b64decode(b64)
                img = Image.open(io.BytesIO(img_data)).convert("RGB")
                
                # Convert PIL to OpenCV format for MediaPipe
                img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)

                # ------------------ MEDIAPIPE FACE DETECTION ------------------
                results = mp_face_detection.process(img_rgb)
                
                if not results.detections:
                    await websocket.send_text(json.dumps({
                        "error": "No face detected. Please ensure your face is clearly visible and well-lit."
                    }))
                    continue

                # Get the first (most confident) detection
                detection = results.detections[0]
                
                # Extract bounding box
                h, w = img_rgb.shape[:2]
                bbox = detection.location_data.relative_bounding_box
                
                # Convert relative coordinates to absolute pixels
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)
                
                # Ensure coordinates are within image bounds
                x = max(0, x)
                y = max(0, y)
                width = min(width, w - x)
                height = min(height, h - y)
                
                # Get confidence score
                confidence = detection.score[0]
                
                print(f"✅ MediaPipe face detected: ({x},{y},{width},{height}) confidence={confidence:.3f}")
                
                # Crop face for emotion/authenticity prediction
                face_image = img.crop((x, y, x+width, y+height))
                
                # ------------------ EMOTION/AUTHENTICITY PREDICTION ------------------
                predictions = predict_emotion_authenticity(face_image)
                
                # Prepare response
                resp = {
                    "emotion": predictions["emotion"],
                    "authenticity": predictions["authenticity"],
                    "face_box": {
                        "x": x,
                        "y": y,
                        "w": width,
                        "h": height
                    },
                    "detection_confidence": float(confidence),
                    "detection_method": "MediaPipe",
                    "model_status": "PyTorch Model" if TORCH_AVAILABLE and model else "Mock Predictions"
                }

                print(f"🧠 Prediction → Emotion: {predictions['emotion']['label']} "
                      f"({predictions['emotion']['score']:.2f}), "
                      f"Authenticity: {predictions['authenticity']['label']} "
                      f"({predictions['authenticity']['genuine_prob']:.2f})")

                await websocket.send_text(json.dumps(resp))
                
            except Exception as e:
                print(f"❌ Error processing image: {str(e)}")
                await websocket.send_text(json.dumps({
                    "error": f"Image processing error: {str(e)}"
                }))

    except WebSocketDisconnect:
        print("❌ Client disconnected")
    except Exception as e:
        print(f"❌ WebSocket error: {str(e)}")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)
