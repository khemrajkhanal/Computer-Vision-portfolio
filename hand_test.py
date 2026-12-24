import cv2
import mediapipe as mp
import math
from collections import deque


def joint_angle(a, b, c, width, height):
    first = math.atan2(
        (a.y - b.y) * height,
        (a.x - b.x) * width
    )

    second = math.atan2(
        (c.y - b.y) * height,
        (c.x - b.x) * width
    )

    angle = abs(math.degrees(first - second))
    return min(angle, 360 - angle)


BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
Options = mp.tasks.vision.HandLandmarkerOptions

options = Options(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    num_hands=2
)

camera = cv2.VideoCapture(1)

trail = deque(maxlen=30)

with HandLandmarker.create_from_options(options) as detector:
    while camera.isOpened():
        success, frame = camera.read()

        if not success:
            break

        # Mirror camera
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(image)
        hand_count = len(result.hand_landmarks)

        height, width = frame.shape[:2]
        finger = "No hand"
        gesture = "No hand"
        direction = "No hand"
        shape = "No hand"
        normalized = 0
        straight = 0
        if result.hand_landmarks:

            hand = result.hand_landmarks[0]


            wrist = hand[0]
            joint = hand[6]
            tip = hand[8]

            tip_distance = math.hypot(
                tip.x - wrist.x,
                tip.y - wrist.y
            )

            joint_distance = math.hypot(
                joint.x - wrist.x,
                joint.y - wrist.y
            )

            if tip_distance > joint_distance:
                finger = "Extended"
            else:
                finger = "Bent"
            

            hand = result.hand_landmarks[0]
            # detect all hands 
            thumb_angle = joint_angle(hand[2], hand[3], hand[4], width, height)
            index_angle = joint_angle(hand[5], hand[6], hand[8], width, height)
            middle_angle = joint_angle(hand[9], hand[10], hand[12], width, height)
            ring_angle = joint_angle(hand[13], hand[14], hand[16], width, height)
            pinky_angle = joint_angle(hand[17], hand[18], hand[20], width, height)
            
            angles = [
                thumb_angle,
                index_angle,
                middle_angle,
                ring_angle,
                pinky_angle
            ]

            fingers = [
                thumb_angle > 160,
                index_angle > 160,  
                middle_angle > 160,
                ring_angle > 160,
                pinky_angle > 160
            ]

            if all(fingers):
                shape = "Open Hand"
            elif not any(fingers):
                shape = "Fist"
            elif fingers[1] and not any(fingers[2:]):
                shape = "Pointing"
            else:
                shape = "Other"


            straight = sum(angle > 160 for angle in angles)

            thumb = hand[4]
            index = hand[8]
            wrist = hand[0]
            middle_base = hand[9]

            # Calculate finger distance in pixels
            finger_distance = math.hypot(
                (thumb.x - index.x) * width,
                (thumb.y - index.y) * height
            )

            # Calculate hand size in pixels
            hand_size = math.hypot(
                (wrist.x - middle_base.x) * width,
                (wrist.y - middle_base.y) * height
            )

            # Normalize distance
            if hand_size > 1:
                normalized = finger_distance / hand_size

                if normalized < 0.25:
                    gesture = "Pinch"
                else:
                    gesture = "Open"
            else:
                gesture = "Unknown"

            # Save fingertip position
            x = int(index.x * width)
            y = int(index.y * height)

            trail.append((x, y))

            # Draw hand landmarks
            for point in hand:
                px = int(point.x * width)
                py = int(point.y * height)

                cv2.circle(frame, (px, py), 4, (0, 255, 0), -1)

            # Detect movement direction
            direction = "Starting"

            if len(trail) >= 6:
                old_x, old_y = trail[-6]
                new_x, new_y = trail[-1]

                dx = new_x - old_x
                dy = new_y - old_y

                if abs(dx) < 15 and abs(dy) < 15:
                    direction = "Still"

                elif abs(dx) > abs(dy):
                    direction = "Right" if dx > 0 else "Left"

                else:
                    direction = "Down" if dy > 0 else "Up"

        else:
            trail.clear()


        for i, hand in enumerate(result.hand_landmarks):
            label = result.handedness[i][0].category_name

            wrist = hand[0]

            x = int(wrist.x * width)
            y = int(wrist.y * height)

            cv2.putText(
                frame, label, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 255), 2
            )



        # Draw fingertip trail
        for i in range(1, len(trail)):
            cv2.line(frame, trail[i - 1], trail[i], (255, 0, 0), 3)

        # Display results
        cv2.putText(
            frame, f"Gesture: {gesture}", (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )

        cv2.putText(
            frame, f"Direction: {direction}", (30, 75),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )

        cv2.putText(
            frame, f"Ratio: {normalized:.2f}", (30, 110),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )


        cv2.putText(
            frame, f"Index: {finger}", (30, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )


        cv2.putText(
            frame, f"Straight fingers: {straight}", (30, 190),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

        cv2.putText(
            frame, f"Hand shape: {shape}", (30, 230),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

        cv2.putText(
            frame, f"Hands detected: {hand_count}", (30, 270),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )
        
        cv2.imshow("Hand Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()