import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
Options = mp.tasks.vision.PoseLandmarkerOptions

options = Options(
    base_options=BaseOptions(
        model_asset_path="pose_landmarker_lite.task"
    ),
    num_poses=1
)

camera = cv2.VideoCapture(1)

with PoseLandmarker.create_from_options(options) as detector:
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

        if result.pose_landmarks:
            body = result.pose_landmarks[0]

            for i in [11, 12, 13, 14, 15, 16]:
                point = body[i]

                x = int(point.x * width)
                y = int(point.y * height)

                cv2.circle(
                    frame, (x, y), 6, (0, 255, 0), -1
                )

                cv2.putText(
                    frame, str(i), (x + 8, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2
                )

        cv2.imshow("Body Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()