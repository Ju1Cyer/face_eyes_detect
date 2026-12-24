# 人脸在线采集与双眼定位系统

基于 **Python (MediaPipe FaceLandmarker + OpenCV)** 与 **MATLAB App Designer** 的实时人脸检测与双眼定位课程设计系统。

## 系统架构

为避免 MATLAB 直接调用 Python（`pyenv`）时产生 `pyexpat` DLL 冲突，项目采用**本地文件桥接解耦架构**：

- **`vision_core.py`**：封装 MediaPipe FaceLandmarker，检测画面中多张人脸（默认最多 5 张），提取人脸框（bbox）与左右眼中心坐标，并按人脸框面积从大到小排序。
- **`bridge_worker.py`**：后台摄像头采集进程，循环调用检测并将结果写入 `captures/latest.jpg` 和 `captures/latest.json`（含临时文件原子替换与 Windows 文件锁重试机制）。
- **`matlab工程文件/app.mlapp`**：MATLAB R2024a App Designer 交互界面，通过 `timer` 定时读取桥接文件，实时绘制人脸框、编号（`#1`、`#2`…）与双眼坐标点，并在界面列出所有检测到的人脸双眼坐标。

## 环境依赖

- **OS**：Windows
- **Python**：3.10（Conda 环境 `face_eyes_detect`）
  - `numpy`
  - `opencv-python`
  - `mediapipe`
- **MATLAB**：R2024a（App Designer）
- **模型文件**：MediaPipe `face_landmarker.task`（需自行下载并放到 `models/face_landmarker.task`，仓库已通过 `.gitignore` 忽略）

## 快速运行

### 1. 启动 Python 采集桥接进程

```powershell
conda activate face_eyes_detect
python bridge_worker.py
