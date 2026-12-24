import cv2
import mediapipe as mp
import json

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
Options = mp.tasks.vision.HandLandmarkerOptions

options = Options(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    num_hands=2
)

video = cv2.VideoCapture("news.mp4")

if not video.isOpened():
    raise RuntimeError("Cannot open news.mp4")

fps = video.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    raise RuntimeError("Cannot read video FPS")

frame_number = 0

with HandLandmarker.create_from_options(options) as detector:
    with open("landmarks.jsonl", "w", encoding="utf-8") as file:

        while True:
            success, frame = video.read()
            if not success:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            result = detector.detect(image)
            # print(len(result.hand_landmarks)) // number of hands detected

            hands = []
            for hand in result.hand_landmarks:
                points = [[p.x, p.y, p.z] for p in hand]
                hands.append(points)

            data = {
                "frame": frame_number,
                "time_sec": frame_number / fps,
                "hands": hands
            }

            file.write(json.dumps(data) + "\n")
            frame_number += 1

video.release()
print("Saved landmarks.jsonl")