import os
import cv2
from mtcnn import MTCNN
from tqdm import tqdm

# =====================
# PATHS
# =====================

INPUT_REAL = "dataset/frames/real"
INPUT_FAKE = "dataset/frames/fake"

OUTPUT_REAL = "dataset/faces/real"
OUTPUT_FAKE = "dataset/faces/fake"

os.makedirs(OUTPUT_REAL, exist_ok=True)
os.makedirs(OUTPUT_FAKE, exist_ok=True)

detector = MTCNN()

# =====================
# FACE EXTRACTION
# =====================

def extract_faces(input_folder, output_folder):

    files = os.listdir(input_folder)

    for file in tqdm(files):

        path = os.path.join(input_folder, file)

        image = cv2.imread(path)

        if image is None:
            continue

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        faces = detector.detect_faces(image_rgb)

        if len(faces) == 0:
            continue

        x, y, w, h = faces[0]['box']

        x = max(0, x)
        y = max(0, y)

        face = image[y:y+h, x:x+w]

        face = cv2.resize(face, (128,128))

        save_path = os.path.join(output_folder, file)

        cv2.imwrite(save_path, face)


print("Extracting REAL faces...")
extract_faces(INPUT_REAL, OUTPUT_REAL)

print("Extracting FAKE faces...")
extract_faces(INPUT_FAKE, OUTPUT_FAKE)

print("DONE.")