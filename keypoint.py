import cv2
import mediapipe as mp
import numpy as np

# ============================================================
# 1. LOAD VIDEO
# ============================================================

video_path = "video_4.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error opening video")
    exit()

# ============================================================
# 2. MEDIAPIPE SETUP
# ============================================================

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,        # 0,1,2
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ============================================================
# 3. VIDEO LOOP
# ============================================================

frame_id = 0

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    # ========================================================
    # Convert BGR -> RGB
    # ========================================================

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ========================================================
    # Mediapipe Pose Detection
    # ========================================================

    results = pose.process(rgb)

    # ========================================================
    # Draw Skeleton
    # ========================================================

    if results.pose_landmarks:

        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,

            landmark_drawing_spec=mp_drawing.DrawingSpec(
                color=(0,255,0),
                thickness=3,
                circle_radius=3
            ),

            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=(255,0,0),
                thickness=2
            )
        )

        # ====================================================
        # OPTIONAL: Draw Joint Numbers
        # ====================================================

        h, w, _ = frame.shape

        for idx, lm in enumerate(results.pose_landmarks.landmark):

            x = int(lm.x * w)
            y = int(lm.y * h)

            cv2.putText(
                frame,
                str(idx),
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0,0,255),
                1
            )

    # ========================================================
    # Frame Text
    # ========================================================

    cv2.putText(
        frame,
        f"Frame: {frame_id}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,255,255),
        2
    )

    # ========================================================
    # Show Output
    # ========================================================

    cv2.imshow("MediaPipe Pose Skeleton", frame)

    key = cv2.waitKey(1)

    if key == ord('q'):
        break

    frame_id += 1

# ============================================================
# CLEANUP
# ============================================================

cap.release()
pose.close()
cv2.destroyAllWindows()