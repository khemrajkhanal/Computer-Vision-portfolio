import cv2
from pathlib import Path

video = cv2.VideoCapture("news.mp4")

if not video.isOpened():
    raise RuntimeError("Could not open news.mp4")

output = Path("frames")
output.mkdir(exist_ok=True)

fps = video.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    raise RuntimeError("Could not read video frame rate")

frame_number = 0

while True:
    success, frame = video.read()

    if not success:
        break

    # Save approximately one image per second
    if frame_number % max(1, round(fps)) == 0:
        cv2.imwrite(str(output / f"frame_{frame_number:06d}.jpg"), frame)

    frame_number += 1

video.release()
print("Frames extracted!")