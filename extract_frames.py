import cv2
import os
from tqdm import tqdm

# Input folders
real_video_path = "dataset/real_videos"
fake_video_path = "dataset/fake_videos"

# Output folders
real_frame_path = "dataset/frames/real"
fake_frame_path = "dataset/frames/fake"

os.makedirs(real_frame_path, exist_ok=True)
os.makedirs(fake_frame_path, exist_ok=True)


def extract_frames(video_folder, output_folder, frame_skip=10):
    for video in tqdm(os.listdir(video_folder)):
        video_path = os.path.join(video_folder, video)
        cap = cv2.VideoCapture(video_path)

        frame_count = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_skip == 0:
                filename = f"{video.split('.')[0]}_{saved_count}.jpg"
                cv2.imwrite(os.path.join(output_folder, filename), frame)
                saved_count += 1

            frame_count += 1

        cap.release()


print("Extracting REAL frames...")
extract_frames(real_video_path, real_frame_path)

print("Extracting FAKE frames...")
extract_frames(fake_video_path, fake_frame_path)

print("Frame extraction complete!")