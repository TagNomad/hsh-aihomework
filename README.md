# 人体姿势识别 - OpenCV + MediaPipe

基于 OpenCV 和 Google MediaPipe 开源库的实时人体姿势识别系统。

## 功能特性

- 🎥 **摄像头实时检测** - 实时识别人体姿势，支持镜像显示
- 🖼️ **图片姿势检测** - 分析静态图片中的人体姿势
- 📹 **视频文件检测** - 处理视频文件并输出标注结果
- 🏷️ **姿势分类** - 自动识别：站立、坐下、深蹲、举手、T-Pose 等
- 📐 **关节角度计算** - 实时计算肘部、肩部、膝部、髋部角度
- 🎭 **人体分割遮罩** - 可选的背景分割效果

## 技术栈

| 库 | 用途 |
|---|---|
| [OpenCV](https://opencv.org/) | 图像/视频处理、UI显示 |
| [MediaPipe](https://mediapipe.dev/) | 人体姿势估计（33个关键点） |
| [NumPy](https://numpy.org/) | 数值计算、角度计算 |

## 安装

```bash
pip install -r requirements.txt
```

## 使用方法

### 摄像头实时检测（默认）
```bash
python pose_estimation.py
```

### 图片检测
```bash
# 显示结果
python pose_estimation.py --mode image --input photo.jpg

# 保存结果
python pose_estimation.py --mode image --input photo.jpg --output result.jpg
```

### 视频检测
```bash
# 播放并显示结果
python pose_estimation.py --mode video --input video.mp4

# 保存标注后的视频
python pose_estimation.py --mode video --input video.mp4 --output result.mp4
```

### 参数说明

| 参数 | 说明 | 默认值 |
|---|---|---|
| `--mode` | 运行模式: camera / image / video | camera |
| `--input` | 输入文件路径 | - |
| `--output` | 输出文件路径 | - |
| `--camera` | 摄像头ID | 0 |
| `--complexity` | 模型复杂度 (0=快速, 1=平衡, 2=精确) | 1 |

## 快捷键（摄像头模式）

| 按键 | 功能 |
|---|---|
| `Q` / `ESC` | 退出 |
| `S` | 截图保存 |
| `A` | 切换角度显示 |
| `M` | 切换人体分割遮罩 |

## MediaPipe Pose 关键点

系统检测人体 **33 个关键点**，包括：
- 头部：鼻子、眼睛、耳朵、嘴角
- 上肢：肩、肘、腕、手指
- 躯干：肩、髋
- 下肢：膝、踝、脚跟、脚尖

## 姿势识别逻辑

通过计算关节角度来判断姿势：

| 姿势 | 判断条件 |
|---|---|
| 站立 | 膝关节 > 160° 且 髋关节 > 160° |
| 坐下 | 膝关节 < 120° 且 髋关节 < 130° |
| 深蹲 | 膝关节 < 90° 且 髋关节 < 100° |
| 双手举高 | 双肩角度 > 160° |
| T-Pose | 双肩角度 80°~110° 且 双肘 > 160° |
| 举手 | 单侧肩角度 > 160° |
