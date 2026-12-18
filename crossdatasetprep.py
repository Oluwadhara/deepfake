import os
import cv2
import numpy as np
from tqdm import tqdm

# =========================
# CONFIG
# =========================
IMG_SIZE = 224
FRAME_SKIP = 10   # take 1 frame every 10 frames (adjust if needed)

# Paths (CHANGE THESE)
REAL_PATH = "/content/celebdf/real"
FAKE_PATH = "/content/celebdf/fake"

# =========================
# LOAD FACE DETECTOR
# =========================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# =========================
# FFT FUNCTION
# =========================
def apply_fft(image):
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Apply FFT
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    
    # Magnitude spectrum
    magnitude = np.log(np.abs(fshift) + 1)
    
    # Normalize to 0–1
    magnitude = cv2.normalize(magnitude, None, 0, 1, cv2.NORM_MINMAX)
    
    # Convert to 3 channels (CNN expects RGB)
    magnitude = np.stack([magnitude]*3, axis=-1)
    
    return magnitude

# =========================
# PROCESS VIDEO FUNCTION
# =========================
def process_video(video_path, label):
    data = []
    labels = []
    
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Skip frames
        if frame_count % FRAME_SKIP != 0:
            frame_count += 1
            continue
        
        frame_count += 1
        
        # Face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            
            # Resize
            face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
            
            # Normalize
            face = face / 255.0
            
            # FFT
            fft_image = apply_fft(face.astype(np.float32))
            
            data.append(fft_image)
            labels.append(label)
            
            break  # take only first face
        
    cap.release()
    return data, labels

# =========================
# LOAD DATASET
# =========================
def load_dataset(real_path, fake_path):
    X = []
    y = []
    
    # Process REAL videos
    print("Processing REAL videos...")
    for video in tqdm(os.listdir(real_path)):
        video_path = os.path.join(real_path, video)
        data, labels = process_video(video_path, 0)
        X.extend(data)
        y.extend(labels)
    
    # Process FAKE videos
    print("Processing FAKE videos...")
    for video in tqdm(os.listdir(fake_path)):
        video_path = os.path.join(fake_path, video)
        data, labels = process_video(video_path, 1)
        X.extend(data)
        y.extend(labels)
    
    return np.array(X), np.array(y)

# =========================
# RUN PIPELINE
# =========================
X_test, y_test = load_dataset(REAL_PATH, FAKE_PATH)

print("Dataset shape:", X_test.shape)
print("Labels shape:", y_test.shape)