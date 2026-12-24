import cv2
import mediapipe as mp
import json
import time

BaseOptions = mp.tasks.BaseOptions

Hand = mp.tasks.vision.HandLandmarker
Pose = mp.tasks.vision.PoseLandmarker
Face = mp.tasks.vision.FaceLandmarker

hand_options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    num_hands=2
)

pose_options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="pose_landmarker_lite.task"
    ),
    num_poses=1
)

face_options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="face_landmarker.task"
    ),
    num_faces=1
)


def get_points(landmarks):
    return [
        [round(p.x, 4), round(p.y, 4), round(p.z, 4)]
        for p in landmarks
    ]


camera = cv2.VideoCapture(1)

filename = f"sequence_{time.time_ns()}.jsonl"
frame_number = 0

with Hand.create_from_options(hand_options) as hands, \
     Pose.create_from_options(pose_options) as pose, \
     Face.create_from_options(face_options) as face, \
     open(filename, "w", encoding="utf-8") as file:

    start_time = time.monotonic()

    while camera.isOpened():
        success, frame = camera.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        hand_result = hands.detect(image)
        pose_result = pose.detect(image)
        face_result = face.detect(image)

        frame_number += 1

        record = {
            "frame": frame_number,
            "time_ms": int(
                (time.monotonic() - start_time) * 1000
            ),
            "hands": [
                get_points(hand)
                for hand in hand_result.hand_landmarks
            ],
            "body": [],
            "face": []
        }

        if pose_result.pose_landmarks:
            record["body"] = get_points(
                pose_result.pose_landmarks[0]
            )

        if face_result.face_landmarks:
            record["face"] = get_points(
                face_result.face_landmarks[0]
            )

        file.write(json.dumps(record) + "\n")

        cv2.putText(
            frame,
            f"Recording frame: {frame_number}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("Sequence Recording", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()

print("Saved:", filename)