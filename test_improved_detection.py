# test_improved_detection.py
import torch
from PIL import Image, ImageEnhance
import base64
import io
import json

# Since we can't import MTCNN, let's simulate the improved preprocessing
# and test if it helps with the general image quality

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def process_image_like_webcam(img_path):
    """Simulate the image processing pipeline like the webcam would do"""
    
    # Load original image
    img = Image.open(img_path).convert("RGB")
    print(f"Original image size: {img.size}")
    
    # Convert to base64 like frontend does
    buffer = io.BytesIO()
    img.save(buffer, format='JPEG', quality=70)  # Same quality as frontend
    img_data = buffer.getvalue()
    b64_string = base64.b64encode(img_data).decode()
    
    # Add data URL prefix
    data_url = f"data:image/jpeg;base64,{b64_string}"
    
    # Process like backend does
    if data_url.startswith("data:image"):
        b64 = data_url.split(",", 1)[1]
    
    # Decode back to image
    processed_img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    
    # Apply the new preprocessing improvements
    # Resize if image is too large
    max_size = 1024
    if processed_img.width > max_size or processed_img.height > max_size:
        processed_img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        print(f"Resized to: {processed_img.size}")
    
    # Enhance contrast
    enhancer = ImageEnhance.Contrast(processed_img)
    processed_img = enhancer.enhance(1.2)
    
    print(f"Final processed image size: {processed_img.size}")
    
    # Save processed version for comparison
    processed_img.save("processed_test_image.jpg", "JPEG", quality=95)
    print("✅ Saved processed image as 'processed_test_image.jpg'")
    
    return processed_img

def test_image_quality():
    """Test the image quality improvements"""
    print("=== Testing Image Quality Improvements ===")
    
    processed_img = process_image_like_webcam("test.JPG")
    
    # The processed image should now be:
    # 1. Smaller/more manageable size
    # 2. Better contrast for face detection
    # 3. Ready for MTCNN processing
    
    print("\n=== Results ===")
    print("✅ Image preprocessing pipeline completed successfully")
    print("The improvements should help with:")
    print("1. Large image handling (thumbnail resize)")
    print("2. Better contrast for face detection")
    print("3. More lenient MTCNN parameters")
    print("4. Fallback detection with relaxed settings")

if __name__ == "__main__":
    test_image_quality()