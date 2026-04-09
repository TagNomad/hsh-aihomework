# -*- coding: utf-8 -*-
"""
人体姿势识别 - 基于 OpenCV + MediaPipe Tasks API
==================================================
适配 MediaPipe >= 0.10 新版 Tasks API
功能:
  1. 摄像头实时检测人体姿势
  2. 图片文件姿势检测
  3. 视频文件姿势检测
  4. 姿势分类 (站立/坐下/举手等)
  5. 关节角度计算
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import argparse
import os
import sys
import time


# ============================================================
# 模型路径
# ============================================================
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_landmarker.task")


# ============================================================
# 骨骼连接定义
# ============================================================
SKELETON_CONNECTIONS = [
    # 躯干
    (11, 12), (11, 23), (12, 24), (23, 24),
    # 左臂
    (11, 13), (13, 15),
    # 右臂
    (12, 14), (14, 16),
    # 左腿
    (23, 25), (25, 27),
    # 右腿
    (24, 26), (26, 28),
    # 左脚
    (27, 29), (27, 31), (29, 31),
    # 右脚
    (28, 30), (28, 32), (30, 32),
    # 左手
    (15, 17), (15, 19), (15, 21),
    # 右手
    (16, 18), (16, 20), (16, 22),
]


# ============================================================
# 工具函数
# ============================================================
def calculate_angle(a, b, c):
    """
    计算三个点之间的角度（以 b 为顶点）
    Args:
        a, b, c: 三个点的坐标 (x, y)
    Returns:
        angle: 角度（度）
    """
    ba = np.array([a[0] - b[0], a[1] - b[1]])
    bc = np.array([c[0] - b[0], c[1] - b[1]])
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    cosine = np.clip(cosine, -1.0, 1.0)
    angle = np.degrees(np.arccos(cosine))
    return angle


def get_pixel_landmarks(pose_landmarks, w, h):
    """
    将归一化的关键点坐标转换为像素坐标
    Args:
        pose_landmarks: MediaPipe 检测到的关键点列表
        w, h: 图像宽高
    Returns:
        landmarks: dict {index: (x, y, visibility)}
    """
    landmarks = {}
    for idx, lm in enumerate(pose_landmarks):
        landmarks[idx] = (int(lm.x * w), int(lm.y * h), lm.visibility)
    return landmarks


def classify_pose(landmarks):
    """
    基于关节角度对姿势进行分类
    Args:
        landmarks: 关键点字典 {idx: (x, y, visibility)}
    Returns:
        pose_name: 姿势名称
        details: 详细信息字典
    """
    if landmarks is None:
        return "Not Detected", {}

    details = {}

    # 计算关键角度
    left_elbow_angle = calculate_angle(
        landmarks[11][:2], landmarks[13][:2], landmarks[15][:2]
    )
    details['L.Elbow'] = left_elbow_angle

    right_elbow_angle = calculate_angle(
        landmarks[12][:2], landmarks[14][:2], landmarks[16][:2]
    )
    details['R.Elbow'] = right_elbow_angle

    left_shoulder_angle = calculate_angle(
        landmarks[13][:2], landmarks[11][:2], landmarks[23][:2]
    )
    details['L.Shoulder'] = left_shoulder_angle

    right_shoulder_angle = calculate_angle(
        landmarks[14][:2], landmarks[12][:2], landmarks[24][:2]
    )
    details['R.Shoulder'] = right_shoulder_angle

    left_knee_angle = calculate_angle(
        landmarks[23][:2], landmarks[25][:2], landmarks[27][:2]
    )
    details['L.Knee'] = left_knee_angle

    right_knee_angle = calculate_angle(
        landmarks[24][:2], landmarks[26][:2], landmarks[28][:2]
    )
    details['R.Knee'] = right_knee_angle

    left_hip_angle = calculate_angle(
        landmarks[11][:2], landmarks[23][:2], landmarks[25][:2]
    )
    details['L.Hip'] = left_hip_angle

    right_hip_angle = calculate_angle(
        landmarks[12][:2], landmarks[24][:2], landmarks[26][:2]
    )
    details['R.Hip'] = right_hip_angle

    # ---- 姿势判断 ----
    both_arms_up = (left_shoulder_angle > 160 and right_shoulder_angle > 160)
    left_arm_up = left_shoulder_angle > 160
    right_arm_up = right_shoulder_angle > 160

    t_pose = (80 < left_shoulder_angle < 110 and 80 < right_shoulder_angle < 110 and
              left_elbow_angle > 160 and right_elbow_angle > 160)

    standing = (left_knee_angle > 160 and right_knee_angle > 160 and
                left_hip_angle > 160 and right_hip_angle > 160)

    sitting = ((left_knee_angle < 120 or right_knee_angle < 120) and
               (left_hip_angle < 130 or right_hip_angle < 130))

    squatting = ((left_knee_angle < 90 or right_knee_angle < 90) and
                 (left_hip_angle < 100 or right_hip_angle < 100))

    if both_arms_up and standing:
        return "Both Arms Up (Standing)", details
    elif both_arms_up:
        return "Both Arms Up", details
    elif t_pose:
        return "T-Pose", details
    elif squatting:
        return "Squatting", details
    elif sitting:
        return "Sitting", details
    elif left_arm_up and not right_arm_up:
        return "Left Arm Up", details
    elif right_arm_up and not left_arm_up:
        return "Right Arm Up", details
    elif standing:
        return "Standing", details
    else:
        return "Other Pose", details


def draw_skeleton(frame, landmarks, show_angles=True):
    """
    在图像上绘制骨骼和关键点
    """
    if landmarks is None:
        return frame

    annotated = frame.copy()

    # 绘制骨骼连接线
    for start_idx, end_idx in SKELETON_CONNECTIONS:
        if (start_idx in landmarks and end_idx in landmarks and
                landmarks[start_idx][2] > 0.5 and landmarks[end_idx][2] > 0.5):
            pt1 = landmarks[start_idx][:2]
            pt2 = landmarks[end_idx][:2]
            cv2.line(annotated, pt1, pt2, (255, 200, 0), 2, cv2.LINE_AA)

    # 绘制关键点
    for idx, (x, y, vis) in landmarks.items():
        if vis > 0.5:
            # 外圈黑色
            cv2.circle(annotated, (x, y), 6, (0, 0, 0), -1, cv2.LINE_AA)
            # 内圈 - 按部位上色
            if idx in [11, 12, 23, 24]:  # 躯干
                color = (0, 200, 255)
            elif idx in [13, 14, 15, 16, 17, 18, 19, 20, 21, 22]:  # 手臂
                color = (0, 255, 128)
            elif idx in [25, 26, 27, 28, 29, 30, 31, 32]:  # 腿部
                color = (255, 128, 0)
            else:  # 头部
                color = (200, 0, 255)
            cv2.circle(annotated, (x, y), 4, color, -1, cv2.LINE_AA)

    # 显示关键角度
    if show_angles:
        angle_pairs = [
            ('L.Elbow', [11, 13, 15], 13),
            ('R.Elbow', [12, 14, 16], 14),
            ('L.Knee', [23, 25, 27], 25),
            ('R.Knee', [24, 26, 28], 26),
        ]
        for name, pts, label_pt in angle_pairs:
            if all(landmarks.get(p, (0, 0, 0))[2] > 0.5 for p in pts):
                angle = calculate_angle(
                    landmarks[pts[0]][:2],
                    landmarks[pts[1]][:2],
                    landmarks[pts[2]][:2]
                )
                pos = landmarks[label_pt][:2]
                cv2.putText(annotated, f"{int(angle)}",
                            (pos[0] + 10, pos[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)

    return annotated


def draw_info_panel(frame, pose_name, details, fps=0):
    """
    在画面上绘制信息面板
    """
    h, w = frame.shape[:2]

    # 半透明背景面板
    panel_h = 180
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (320, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # 标题
    cv2.putText(frame, "Pose Detection", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2, cv2.LINE_AA)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (220, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1, cv2.LINE_AA)

    # 分割线
    cv2.line(frame, (20, 45), (310, 45), (100, 100, 100), 1)

    # 姿势名称
    cv2.putText(frame, f"Pose: {pose_name}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # 显示关键角度
    y_offset = 95
    for key, val in details.items():
        color = (0, 255, 0) if 90 < val < 180 else (0, 200, 255)
        cv2.putText(frame, f"{key}: {val:.0f} deg", (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        y_offset += 16
        if y_offset > panel_h - 10:
            break

    # 底部操作提示
    cv2.putText(frame, "[Q] Quit  [S] Screenshot  [A] Angles",
                (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (180, 180, 180), 1, cv2.LINE_AA)

    return frame


# ============================================================
# 模式1：摄像头实时检测 (LIVE_STREAM)
# ============================================================
def run_camera(camera_id=0):
    """
    使用摄像头进行实时人体姿势检测
    """
    print("=" * 50)
    print("  Pose Estimation - Camera Mode")
    print("=" * 50)
    print(f"  Camera ID: {camera_id}")
    print(f"  Model: {MODEL_PATH}")
    print("-" * 50)
    print("  Controls:")
    print("    Q / ESC  - Quit")
    print("    S        - Screenshot")
    print("    A        - Toggle angle display")
    print("=" * 50)

    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model file not found: {MODEL_PATH}")
        print("  Download it from: https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task")
        return

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {camera_id}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # 使用 LIVE_STREAM 模式 + 回调
    latest_result = [None]
    latest_timestamp = [0]

    def result_callback(result, output_image, timestamp_ms):
        latest_result[0] = result

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
        result_callback=result_callback
    )

    landmarker = vision.PoseLandmarker.create_from_options(options)

    show_angles = True
    prev_time = time.time()
    fps = 0
    screenshot_count = 0
    timestamp_ms = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to read frame")
                break

            # 镜像翻转
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # 转换为 MediaPipe Image
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # 异步检测
            timestamp_ms += 33  # ~30fps
            landmarker.detect_async(mp_image, timestamp_ms)

            # 处理结果
            landmarks = None
            pose_name = "Detecting..."
            details = {}

            if latest_result[0] is not None and latest_result[0].pose_landmarks:
                pose_lms = latest_result[0].pose_landmarks[0]
                landmarks = get_pixel_landmarks(pose_lms, w, h)
                pose_name, details = classify_pose(landmarks)

            # 绘制
            annotated = draw_skeleton(frame, landmarks, show_angles=show_angles)

            # 计算 FPS
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time + 1e-8)
            prev_time = curr_time

            # 信息面板
            annotated = draw_info_panel(annotated, pose_name, details, fps)

            cv2.imshow("Pose Estimation", annotated)

            # 键盘控制
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('s'):
                screenshot_count += 1
                filename = f"pose_screenshot_{screenshot_count}.jpg"
                cv2.imwrite(filename, annotated)
                print(f"[Screenshot] Saved: {filename}")
            elif key == ord('a'):
                show_angles = not show_angles
                print(f"[Setting] Angles: {'ON' if show_angles else 'OFF'}")

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted")
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
        print("[INFO] Resources released")


# ============================================================
# 模式2：图片检测
# ============================================================
def run_image(image_path, output_path=None):
    """
    对图片进行人体姿势检测
    """
    print("=" * 50)
    print("  Pose Estimation - Image Mode")
    print("=" * 50)

    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model file not found: {MODEL_PATH}")
        return

    if not os.path.exists(image_path):
        print(f"[ERROR] Image not found: {image_path}")
        return

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[ERROR] Cannot read image: {image_path}")
        return

    h, w = frame.shape[:2]
    print(f"  Image: {image_path}")
    print(f"  Size: {w}x{h}")

    # 创建检测器（IMAGE 模式）
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        output_segmentation_masks=False,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    # 检测
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = landmarker.detect(mp_image)

    if not result.pose_landmarks:
        print("[Result] No pose detected")
        landmarker.close()
        return

    pose_lms = result.pose_landmarks[0]
    landmarks = get_pixel_landmarks(pose_lms, w, h)
    pose_name, details = classify_pose(landmarks)

    print(f"\n  Detected Pose: {pose_name}")
    print("-" * 50)
    for key, val in details.items():
        print(f"    {key}: {val:.1f} deg")

    # 绘制
    annotated = draw_skeleton(frame, landmarks, show_angles=True)
    annotated = draw_info_panel(annotated, pose_name, details)

    if output_path:
        cv2.imwrite(output_path, annotated)
        print(f"\n[Saved] {output_path}")
    else:
        cv2.imshow("Pose Estimation - Image", annotated)
        print("\nPress any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    landmarker.close()


# ============================================================
# 模式3：视频文件检测
# ============================================================
def run_video(video_path, output_path=None):
    """
    对视频文件进行人体姿势检测
    """
    print("=" * 50)
    print("  Pose Estimation - Video Mode")
    print("=" * 50)

    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model file not found: {MODEL_PATH}")
        return

    if not os.path.exists(video_path):
        print(f"[ERROR] Video not found: {video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"  Video: {video_path}")
    print(f"  Resolution: {w}x{h}")
    print(f"  FPS: {fps_video:.1f}")
    print(f"  Total frames: {total_frames}")
    print("-" * 50)

    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps_video, (w, h))
        print(f"  Output: {output_path}")

    # 创建检测器（VIDEO 模式）
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    prev_time = time.time()
    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # 转换并检测
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int(frame_count * 1000 / fps_video)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            # 处理结果
            landmarks = None
            pose_name = "Not Detected"
            details = {}

            if result.pose_landmarks:
                pose_lms = result.pose_landmarks[0]
                landmarks = get_pixel_landmarks(pose_lms, w, h)
                pose_name, details = classify_pose(landmarks)

            # 绘制
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time + 1e-8)
            prev_time = curr_time

            annotated = draw_skeleton(frame, landmarks, show_angles=True)
            annotated = draw_info_panel(annotated, pose_name, details, fps)

            # 进度
            progress = frame_count / total_frames * 100 if total_frames > 0 else 0
            cv2.putText(annotated, f"Frame: {frame_count}/{total_frames} ({progress:.1f}%)",
                        (w - 300, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (200, 200, 200), 1, cv2.LINE_AA)

            if writer:
                writer.write(annotated)

            cv2.imshow("Pose Estimation - Video", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break

            if frame_count % 100 == 0:
                print(f"  Progress: {frame_count}/{total_frames} ({progress:.1f}%)")

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted")
    finally:
        cap.release()
        if writer:
            writer.release()
        landmarker.close()
        cv2.destroyAllWindows()

    print(f"\n[Done] Processed {frame_count} frames")
    if output_path:
        print(f"[Saved] Output video: {output_path}")


# ============================================================
# 主入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Pose Estimation - OpenCV + MediaPipe Tasks API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Camera real-time detection (default)
  python pose_estimation.py

  # Specify camera ID
  python pose_estimation.py --mode camera --camera 1

  # Image detection
  python pose_estimation.py --mode image --input photo.jpg

  # Image detection with output
  python pose_estimation.py --mode image --input photo.jpg --output result.jpg

  # Video detection
  python pose_estimation.py --mode video --input video.mp4

  # Video detection with output
  python pose_estimation.py --mode video --input video.mp4 --output result.mp4
        """
    )

    parser.add_argument('--mode', type=str, default='camera',
                        choices=['camera', 'image', 'video'],
                        help='Mode: camera, image, video (default: camera)')
    parser.add_argument('--input', type=str, default=None,
                        help='Input file path (required for image/video mode)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file path (optional)')
    parser.add_argument('--camera', type=int, default=0,
                        help='Camera ID (default: 0)')

    args = parser.parse_args()

    if args.mode == 'camera':
        run_camera(camera_id=args.camera)
    elif args.mode == 'image':
        if not args.input:
            print("[ERROR] Image mode requires --input")
            sys.exit(1)
        run_image(args.input, args.output)
    elif args.mode == 'video':
        if not args.input:
            print("[ERROR] Video mode requires --input")
            sys.exit(1)
        run_video(args.input, args.output)


if __name__ == "__main__":
    main()
