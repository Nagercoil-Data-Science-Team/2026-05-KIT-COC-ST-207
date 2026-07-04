import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import mediapipe as mp
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 18
plt.rcParams['font.weight'] = 'bold'
# =========================================================
# INPUT ROOT FOLDER
# extracted_frames/
# ├── video1/
# ├── video2/
# =========================================================
input_root = "extracted_frames"

# =========================================================
# OUTPUT ROOT FOLDERS
# =========================================================
preprocess_root = "preprocessed_frames"
skeleton_root = "skeleton_output"

os.makedirs(preprocess_root, exist_ok=True)
os.makedirs(skeleton_root, exist_ok=True)

# =========================================================
# INITIALIZE MEDIAPIPE
# =========================================================
mp_pose = mp.solutions.pose

pose = mp_pose.Pose(
    static_image_mode=True,
    model_complexity=1,
    enable_segmentation=False,
    min_detection_confidence=0.5
)

# =========================================================
# PREPROCESSING FUNCTIONS
# =========================================================

# ---------------------------------------------------------
# Gaussian Filtering
# ---------------------------------------------------------
def gaussian_filtering(img):
    return cv2.GaussianBlur(img, (5,5), 0)

# ---------------------------------------------------------
# Frame Normalization
# ---------------------------------------------------------
def frame_normalization(img):
    return cv2.resize(img, (224,224))

# ---------------------------------------------------------
# Temporal Smoothing
# ---------------------------------------------------------
def temporal_smoothing(prev_img, current_img):

    if prev_img is None:
        return current_img

    smoothed = cv2.addWeighted(
        current_img, 0.7,
        prev_img, 0.3,
        0
    )

    return smoothed

# =========================================================
# PROCESS EACH VIDEO FOLDER
# =========================================================
subfolders = os.listdir(input_root)

for folder_name in subfolders:

    folder_path = os.path.join(input_root, folder_name)

    if not os.path.isdir(folder_path):
        continue

    print(f"\n🎥 Processing Folder: {folder_name}")

    # -----------------------------------------------------
    # Create output folders
    # -----------------------------------------------------
    preprocess_save_folder = os.path.join(
        preprocess_root,
        folder_name
    )

    skeleton_save_folder = os.path.join(
        skeleton_root,
        folder_name
    )

    os.makedirs(preprocess_save_folder, exist_ok=True)
    os.makedirs(skeleton_save_folder, exist_ok=True)

    # -----------------------------------------------------
    # Get image list
    # -----------------------------------------------------
    image_files = sorted([
        f for f in os.listdir(folder_path)
        if f.endswith((".jpg", ".png", ".jpeg"))
    ])

    prev_frame = None

    # =====================================================
    # PROCESS EACH IMAGE
    # =====================================================
    for idx, image_name in enumerate(image_files):

        image_path = os.path.join(folder_path, image_name)

        # -------------------------------------------------
        # LOAD ORIGINAL IMAGE
        # -------------------------------------------------
        original_img = cv2.imread(image_path)

        if original_img is None:
            continue

        # =================================================
        # STEP 1: PREPROCESSING
        # =================================================

        gaussian_img = gaussian_filtering(original_img)

        normalized_img = frame_normalization(gaussian_img)

        preprocessed_img = temporal_smoothing(
            prev_frame,
            normalized_img
        )

        prev_frame = preprocessed_img.copy()

        # =================================================
        # SAVE PREPROCESSED IMAGE
        # =================================================
        preprocess_save_path = os.path.join(
            preprocess_save_folder,
            image_name
        )

        cv2.imwrite(preprocess_save_path, preprocessed_img)

        # =================================================
        # STEP 2: POSE ESTIMATION
        # =================================================

        rgb_img = cv2.cvtColor(preprocessed_img, cv2.COLOR_BGR2RGB)

        results = pose.process(rgb_img)

        # =================================================
        # CREATE WHITE BACKGROUND IMAGE
        # =================================================
        skeleton_img = np.ones_like(preprocessed_img) * 255

        # =================================================
        # DRAW ONLY SKELETON LINES
        # =================================================
        if results.pose_landmarks:

            # Image dimensions
            h, w, _ = skeleton_img.shape

            # Draw skeleton connections
            for connection in mp_pose.POSE_CONNECTIONS:

                start_idx = connection[0]
                end_idx = connection[1]

                start_landmark = results.pose_landmarks.landmark[start_idx]
                end_landmark = results.pose_landmarks.landmark[end_idx]

                x1 = int(start_landmark.x * w)
                y1 = int(start_landmark.y * h)

                x2 = int(end_landmark.x * w)
                y2 = int(end_landmark.y * h)

                # Draw green skeleton line
                cv2.line(
                    skeleton_img,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

        # =================================================
        # SAVE SKELETON IMAGE
        # =================================================
        skeleton_save_path = os.path.join(
            skeleton_save_folder,
            image_name
        )

        cv2.imwrite(skeleton_save_path, skeleton_img)

        # =================================================
        # DISPLAY ONLY FIRST 3 SAMPLES
        # =================================================
        if idx < 3:

            plt.figure(figsize=(15,5))

            # ---------------------------------------------
            # Original Image
            # ---------------------------------------------
            plt.subplot(1,3,1)
            plt.imshow(cv2.cvtColor(original_img,
                                    cv2.COLOR_BGR2RGB))
            plt.title("Original",fontweight="bold")
            plt.axis("off")

            # ---------------------------------------------
            # Preprocessed Image
            # ---------------------------------------------
            plt.subplot(1,3,2)
            plt.imshow(cv2.cvtColor(preprocessed_img,
                                    cv2.COLOR_BGR2RGB))
            plt.title("Preprocessed",fontweight="bold")
            plt.axis("off")

            # ---------------------------------------------
            # Skeleton Image
            # ---------------------------------------------
            plt.subplot(1,3,3)
            plt.imshow(cv2.cvtColor(skeleton_img,
                                    cv2.COLOR_BGR2RGB))
            plt.title("Human pose image",fontweight="bold")
            plt.axis("off")

            plt.tight_layout()
            plt.show()

    print(f"✅ Completed Folder: {folder_name}")

# =========================================================
# RELEASE
# =========================================================
pose.close()

print("\n🎉 ALL PROCESSING COMPLETED")