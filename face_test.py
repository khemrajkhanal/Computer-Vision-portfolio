import cv2
import mediapipe as mp
import math

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
Options = mp.tasks.vision.FaceLandmarkerOptions

options = Options(
    base_options=BaseOptions(
        model_asset_path="face_landmarker.task"
    ),
    num_faces=1
)

camera = cv2.VideoCapture(1)

with FaceLandmarker.create_from_options(options) as detector:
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

        result = detector.detect(image)
        height, width = frame.shape[:2]

        if result.face_landmarks:
            face = result.face_landmarks[0]


            eyebrow = face[105]
            eyelid = face[159]

            eye_corner1 = face[33]
            eye_corner2 = face[133]

            brow_gap = math.hypot(
                (eyebrow.x - eyelid.x) * width,
                (eyebrow.y - eyelid.y) * height
            )

            eye_width = math.hypot(
                (eye_corner1.x - eye_corner2.x) * width,
                (eye_corner1.y - eye_corner2.y) * height
            )

            brow_ratio = 0

            if eye_width > 1:
                brow_ratio = brow_gap / eye_width


            upper = face[13]
            lower = face[14]
            left = face[61]
            right = face[291]

            lip_gap = math.hypot(
                (upper.x - lower.x) * width,
                (upper.y - lower.y) * height
            )

            mouth_width = math.hypot(
                (left.x - right.x) * width,
                (left.y - right.y) * height
            )

            mouth_ratio = 0

            if mouth_width > 1:
                mouth_ratio = lip_gap / mouth_width


            for i in [1, 70, 300, 13, 14]:
                point = face[i]

                x = int(point.x * width)
                y = int(point.y * height)

                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

                cv2.putText(
                    frame, str(i), (x + 8, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2
                )
                cv2.putText(
                    frame, f"Mouth ratio: {mouth_ratio:.2f}", 
                    (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, 
                    (0, 255, 0),
                    2
                )
                cv2.putText(
                    frame,
                    f"Brow ratio: {brow_ratio:.2f}",
                    (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

        cv2.imshow("Face Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()