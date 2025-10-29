import cv2
import threading
import time
import signal
import sys
import os
import uuid
import pandas as pd
import joblib
import numpy as np
from datetime import datetime
import imageio.v3 as iio
from flask import Flask, Response, render_template, request, send_from_directory, jsonify
from werkzeug.utils import secure_filename
from collections import defaultdict

# ===== 深度学习相关 =====
import torch
from torchvision import transforms
from PIL import Image

# ===== 可选：scikit-image 的自适应直方图均衡（若无则回退到 OpenCV CLAHE）=====
try:
    from skimage import exposure
    HAS_SKI_EXPOSURE = True
except Exception:
    HAS_SKI_EXPOSURE = False


# === 选择更靠谱的后端优先级（Windows优先 MSMF；Linux V4L2；macOS AVFOUNDATION）===
if sys.platform.startswith('win'):
    BACKENDS = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY]
elif sys.platform == 'darwin':
    BACKENDS = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
else:
    BACKENDS = [cv2.CAP_V4L2, cv2.CAP_ANY]

def open_capture_with_backends(index: int):
    """按后端优先级尝试打开某个 index 的摄像头，成功则返回 (cap, backend)，失败返回 (None, None)。"""
    for be in BACKENDS:
        cap = cv2.VideoCapture(index, be)
        if cap.isOpened():
            # 尝试读一帧来确认真的有视频流，而不是“打开成功但读不出”
            ok, _ = cap.read()
            if ok:
                return cap, be
            cap.release()
    return None, None


# =========================
# 配置与全局状态
# =========================
app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
RECORDINGS_DIR = 'recordings'
OUTPUT_ROOT_DIR = 'test_output'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'webm', 'mkv'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RECORDINGS_DIR'] = RECORDINGS_DIR

camera_lock = threading.Lock()
current_camera_index = 0
active_camera = None

is_recording = threading.Event()
video_writer = None
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30
CODEC = cv2.VideoWriter_fourcc(*'mp4v')

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RECORDINGS_DIR, exist_ok=True)
os.makedirs(OUTPUT_ROOT_DIR, exist_ok=True)

# =========================
# 模型路径 & 实时参数
# =========================
RESNET_WEIGHTS_PATH = 'best_resnet50_eardrum.pth'
LOGREG_MODEL_PATH = 'logistic_regression_model.pkl'

EARD_NUM_THRESH = 0.7
QUALITY_THRESH = 0.5
INFER_EVERY_N_FRAMES = 2           # 每隔几帧跑一次推理
MASK_UPDATE_EVERY_N_FRAMES = 5     # 每隔几帧更新一次FOV掩膜

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ====== 加载 ResNet50（鼓膜打分）======
resnet50 = None
try:
    from net.resnet50_cam import Net as ResNet50CAM
    resnet50 = ResNet50CAM(out_dim=2)
    state = torch.load(RESNET_WEIGHTS_PATH, map_location=device)
    resnet50.load_state_dict(state)
    resnet50.to(device).eval()
    print("INFO: ResNet50 eardrum model loaded.")
except Exception as e:
    print(f"FATAL: Unable to load ResNet50 eardrum model: {e}")
    resnet50 = None

# ====== 加载逻辑回归（质量打分）======
logreg_model = None
try:
    logreg_model = joblib.load(LOGREG_MODEL_PATH)
    print("INFO: Logistic regression model loaded.")
except Exception as e:
    print(f"FATAL: Unable to load logistic regression model: {e}")
    logreg_model = None

# ResNet50 预处理
img_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])

# 重置实时状态
frame_counter = 0
last_eardrum_score = None
last_quality_score = None
record_start_time = time.time()
per_second_good_counts = defaultdict(int)

# === 新增：整体统计重置
total_eval_frames = 0
total_good_frames = 0


# 掩膜缓存
last_mask = None          # 上一张布尔掩膜(与原始帧同尺寸)
last_circle = None        # (cx, cy, r) 在缩放后坐标
last_mask_frame_id = -1   # 上一次更新mask的帧号

# =========================
# 摄像头工具
# =========================
def get_available_cameras(max_check=6):
    """
    尝试索引 0..max_check-1，用统一的后端优先级去探测；
    只要能成功打开并读到一帧，就认为可用。
    """
    available = []
    print("Checking for available cameras...")
    for i in range(max_check):
        try:
            cap, be = open_capture_with_backends(i)
            if cap is not None:
                print(f"Camera found at index {i} via backend {be}")
                available.append(i)
                cap.release()
        except Exception as e:
            print(f"Error checking camera index {i}: {e}")
    # 去重 & 排序（理论上没必要，但以防万一）
    available = sorted(list(set(available)))
    return available


CAMERA_INDICES = get_available_cameras()
if CAMERA_INDICES:
    current_camera_index = CAMERA_INDICES[0]

def get_camera():
    """根据全局 current_camera_index 管理全局 active_camera，索引变化时强制重开。"""
    global active_camera, current_camera_index

    if not CAMERA_INDICES:
        return None

    with camera_lock:
        need_reopen = (
            active_camera is None or
            active_camera.get('index') != current_camera_index or
            not active_camera['cap'].isOpened()
        )

        if need_reopen:
            # 释放旧句柄
            if active_camera and 'cap' in active_camera and active_camera['cap'].isOpened():
                try:
                    active_camera['cap'].release()
                    time.sleep(0.15)  # 给驱动一点时间释放
                except Exception:
                    pass

            # 用优先后端打开
            cap, backend_used = open_capture_with_backends(current_camera_index)
            if cap is None:
                print(f"ERROR: Failed to open camera index {current_camera_index} with any backend")
                active_camera = None
                return None

            # 配置分辨率（有的驱动需要在 open 之后设置）
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

            active_camera = {'index': current_camera_index, 'cap': cap, 'backend': backend_used}
            print(f"Switched active camera to index: {current_camera_index} (backend={backend_used})")

        return active_camera['cap']

# =========================
# FOV 掩膜（实时优化版）
# =========================
def _clahe_equalize(gray_uint8):
    """自适应直方图均衡（首选 skimage.exposure；无则用 OpenCV CLAHE）"""
    if HAS_SKI_EXPOSURE:
        eq = exposure.equalize_adapthist(gray_uint8 / 255.0) * 255.0
        return eq.astype(np.uint8)
    # OpenCV CLAHE 备用
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    return clahe.apply(gray_uint8)

def generate_mask_from_frame(img_bgr, hough_scale_target=224.0):
    """
    基于单帧估计 otoscope FOV 圆形掩膜（不落盘）：
    1) 在缩放的灰度图上做 Hough 圆
    2) 得到最佳圆后，在原图尺寸上生成布尔掩膜
    3) 剔除极亮/极暗区域，并做一次腐蚀
    返回：mask(uint8, 0/1), gray(uint8)
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # --- 缩放加速 ---
    scale = hough_scale_target / max(h, w)
    resized_h, resized_w = int(h * scale), int(w * scale)
    gray_resized = cv2.resize(gray, (resized_w, resized_h), interpolation=cv2.INTER_AREA)

    # 对比度增强 + 平滑
    gray_eq = _clahe_equalize(gray_resized)
    blurred = cv2.medianBlur(gray_eq, 5)

    # --- Hough 圆 ---
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=20,
        param1=50, param2=20, minRadius=20, maxRadius=int(max(resized_h, resized_w) * 0.5)
    )

    best_score = -1e9
    best_circle = None
    Y, X = np.ogrid[:resized_h, :resized_w]
    if circles is not None:
        for c in np.uint16(np.around(circles[0])):
            cx, cy, r = c
            # 限制圆接近中心（减噪）
            if abs(cx - resized_w // 2) > 40 or abs(cy - resized_h // 2) > 20:
                continue
            mask_in = (X - cx)**2 + (Y - cy)**2 <= r**2
            mask_out = ((X - cx)**2 + (Y - cy)**2 <= (r + 12)**2) & (~mask_in)
            if mask_in.sum() < 100:
                continue
            mean_in = gray_resized[mask_in].mean()
            mean_out = gray_resized[mask_out].mean() if mask_out.sum() > 0 else 0.0
            score = mean_in - mean_out
            if score > best_score:
                best_score = score
                best_circle = (cx, cy, r)

    # 生成缩放图上的圆掩膜
    mask_circle = np.zeros((resized_h, resized_w), dtype=bool)
    if best_circle is not None:
        cx, cy, r = best_circle
        mask_circle = (X - cx)**2 + (Y - cy)**2 <= r**2
    else:
        cx, cy = resized_w // 2, resized_h // 2
        r = int(min(resized_h, resized_w) * 0.45)
        mask_circle = (X - cx)**2 + (Y - cy)**2 <= r**2

    # 上采样回原图
    mask_full = cv2.resize(mask_circle.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

    # 极亮/极暗剔除（在原分辨率上）
    gray_eq_fullres = _clahe_equalize(gray)
    _, bright_mask = cv2.threshold(gray_eq_fullres, 200, 255, cv2.THRESH_BINARY)
    _, dark_mask   = cv2.threshold(gray_eq_fullres, 30, 255, cv2.THRESH_BINARY_INV)
    remove_mask = (bright_mask > 0) | (dark_mask > 0)
    final_mask = mask_full & (~remove_mask)

    # 腐蚀减少边缘效应
    kernel = np.ones((19, 19), np.uint8)
    final_mask = cv2.erode(final_mask.astype(np.uint8), kernel, iterations=1).astype(np.uint8)

    return final_mask, gray  # uint8(0/1), uint8灰度

# =========================
# 帧质量特征（基于掩膜）
# =========================
def compute_image_quality_with_mask(img_bgr, mask_uint8, gray_uint8):
    """
    返回 brightness / sharpness / local_std / colorfulness（仅在 mask 内统计）
    """
    mask = mask_uint8.astype(bool)
    if mask.sum() == 0:
        return {"brightness": -1, "local_std": -1, "sharpness": -1, "colorfulness": -1}

    gray = gray_uint8
    gray_masked = gray[mask]

    brightness = float(np.mean(gray_masked))

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(np.var(lap[mask]))

    g1 = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0)
    g2 = cv2.GaussianBlur((gray.astype(np.float32) ** 2), (3, 3), 0)
    local_std = np.sqrt(np.maximum(g2 - g1**2, 0))
    local_std_mean = float(np.mean(local_std[mask]))

    B = img_bgr[:, :, 0].astype(np.float32)
    G = img_bgr[:, :, 1].astype(np.float32)
    R = img_bgr[:, :, 2].astype(np.float32)
    rg = np.abs(R - G)
    yb = np.abs(0.5 * (R + G) - B)
    colorfulness = float(
        np.sqrt(np.var(rg[mask]) + np.var(yb[mask])) +
        0.3 * np.sqrt(np.mean(rg[mask]) ** 2 + np.mean(yb[mask]) ** 2)
    )

    return {
        "brightness": brightness,
        "sharpness": sharpness,
        "local_std": local_std_mean,
        "colorfulness": colorfulness
    }

# =========================
# 视频验证（imageio→OpenCV 回退）
# =========================
def validate_video(video_path):
    try:
        meta = iio.improps(video_path)
        frame_count = meta.shape[0]
        width, height = meta.shape[2], meta.shape[1]
        fps = 30
        if hasattr(meta, 'meta') and isinstance(meta.meta, dict):
            fps = meta.meta.get('fps', fps)
        elif hasattr(meta, 'fps'):
            fps = meta.fps
        duration_sec = frame_count / (fps if fps else 30)
        return frame_count, fps, width, height, duration_sec
    except Exception:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Video validation failed: neither imageio nor OpenCV could open the file.")
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        duration_sec = frame_count / (fps if fps else 30)
        return frame_count, fps, width, height, duration_sec

# =========================
# 实时推流（含掩膜、打分、叠字）
# =========================
def generate_frames():
    global video_writer
    global frame_counter, last_eardrum_score, last_quality_score
    global record_start_time, per_second_good_counts
    global last_mask, last_circle, last_mask_frame_id
    global total_eval_frames, total_good_frames
    while True:
        camera = get_camera()
        if camera is None:
            frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
            cv2.putText(frame, "NO CAMERA FEED", (50, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            (flag, encodedImage) = cv2.imencode(".jpg", frame)
            if flag:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
                       bytearray(encodedImage) + b'\r\n')
            time.sleep(1)
            continue

        ret, frame = camera.read()
        if not ret:
            time.sleep(0.5)
            continue

        # === 实时推理 ===
        do_infer = is_recording.is_set() and (resnet50 is not None) and (logreg_model is not None)
        if do_infer:
            frame_counter += 1

            # —— 掩膜更新：每隔 MASK_UPDATE_EVERY_N_FRAMES 更新一次 —— #
            need_update_mask = (last_mask is None) or (frame_counter - last_mask_frame_id >= MASK_UPDATE_EVERY_N_FRAMES)
            if need_update_mask:
                try:
                    mask_u8, gray_u8 = generate_mask_from_frame(frame)
                    last_mask = mask_u8
                    last_mask_frame_id = frame_counter
                    last_gray_for_mask = gray_u8
                except Exception as e:
                    # 掩膜失败时，退化为全图
                    last_mask = np.ones((frame.shape[0], frame.shape[1]), dtype=np.uint8)
                    last_mask_frame_id = frame_counter
                    last_gray_for_mask = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # —— 每隔 INFER_EVERY_N_FRAMES 推理一次 —— #
            if frame_counter % INFER_EVERY_N_FRAMES == 0:
                # 1) eardrum_score
                try:
                    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    tensor = img_transform(pil_img).unsqueeze(0).to(device)
                    with torch.no_grad():
                        logits = resnet50(tensor)
                        probs = torch.softmax(logits, dim=1)
                        eardrum_score = float(probs[0, 1].item())
                    last_eardrum_score = eardrum_score
                except Exception as e:
                    print(f"[EardrumScore] inference error: {e}")
                    eardrum_score = None

                # 2) 质量打分（基于掩膜）
                try:
                    feats = compute_image_quality_with_mask(frame, last_mask, last_gray_for_mask)
                    if feats["brightness"] < 0:
                        quality_score = None
                    else:
                        X = pd.DataFrame([feats])[['colorfulness', 'local_std', 'sharpness', 'brightness']]
                        quality_score = float(logreg_model.predict_proba(X)[:, 1][0])
                    last_quality_score = quality_score
                    # === 新增：整体统计（只在两项分数都得到时计入）
                    if (eardrum_score is not None) and (quality_score is not None):
                        total_eval_frames += 1
                        if (eardrum_score > EARD_NUM_THRESH) and (quality_score > QUALITY_THRESH):
                            total_good_frames += 1
                except Exception as e:
                    print(f"[Quality] inference error: {e}")
                    quality_score = None

                # 3) 统计每秒≥5帧条件满足
                try:
                    if (eardrum_score is not None and quality_score is not None and
                        eardrum_score > EARD_NUM_THRESH and quality_score > QUALITY_THRESH and
                        record_start_time is not None):
                        sec = int(time.time() - record_start_time)
                        per_second_good_counts[sec] += 1
                except Exception as e:
                    print(f"[Counter] update error: {e}")

        # === 右上角叠字 ===
        disp_e = last_eardrum_score
        disp_q = last_quality_score
        if disp_e is not None and disp_q is not None:
            ok = (disp_e > EARD_NUM_THRESH and disp_q > QUALITY_THRESH)
            color = (0, 255, 0) if ok else (0, 0, 255)
            text = f"Eardrum {disp_e:.2f} | Quality {disp_q:.2f}"

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            thickness = 2
            (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
            x = frame.shape[1] - tw - 10
            y = 10 + th

            overlay = frame.copy()
            cv2.rectangle(overlay, (x-6, y-th-6), (x+tw+6, y+6), (0,0,0), -1)
            alpha = 0.4
            frame = cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0)
            cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

        # === 录制 ===
        if is_recording.is_set() and video_writer is not None:
            try:
                video_writer.write(frame)
            except Exception as e:
                print(f"Error writing frame: {e}")
                is_recording.clear()
                if video_writer:
                    video_writer.release()
                    video_writer = None

        # === 推流 ===
        (flag, encodedImage) = cv2.imencode(".jpg", frame)
        if flag:
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
                   bytearray(encodedImage) + b'\r\n')

        time.sleep(1/FPS)

# =========================
# 路由
# =========================
@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/select_camera', methods=['POST'])
def select_camera():
    global current_camera_index
    if is_recording.is_set():
        return jsonify({'status': 'error', 'message': 'Cannot switch camera while recording is active.'}), 400
    new_index = request.form.get('camera_index', type=int)
    if new_index is not None and new_index in CAMERA_INDICES:
        with camera_lock:
            current_camera_index = new_index
            print(f"User requested camera index change to {current_camera_index}")
        return jsonify({'status': 'success'}), 204
    return jsonify({'status': 'error', 'message': 'Invalid camera index or camera not found.'}), 400

@app.route('/start_recording', methods=['POST'])
def start_recording():
    global video_writer
    global frame_counter, last_eardrum_score, last_quality_score
    global record_start_time, per_second_good_counts
    global last_mask, last_circle, last_mask_frame_id
    global total_eval_frames, total_good_frames
    if get_camera() is None:
        return jsonify({"status": "error", "message": "No active camera feed."}), 500
    if is_recording.is_set():
        return jsonify({"status": "error", "message": "Already recording."}), 409

    data = request.get_json() or {}
    filename_base = data.get('filename', f'recording_{int(time.time())}')
    safe_filename = secure_filename(filename_base) or f"recording_{int(time.time())}"
    final_filename = f"{safe_filename}_{str(uuid.uuid4())[:8]}.mp4"
    file_path = os.path.join(RECORDINGS_DIR, final_filename)

    try:
        video_writer = cv2.VideoWriter(file_path, CODEC, FPS, (FRAME_WIDTH, FRAME_HEIGHT))
        if video_writer.isOpened():
            is_recording.set()
            # 重置实时状态
            frame_counter = 0
            last_eardrum_score = None
            last_quality_score = None
            record_start_time = time.time()
            per_second_good_counts = defaultdict(int)
            # 掩膜缓存也重置
            last_mask = None
            last_circle = None
            last_mask_frame_id = -1

            print(f"Recording started to: {file_path}")
            return jsonify({"status": "success", "message": "Recording started.", "filename": final_filename, "filepath": file_path}), 200
        else:
            return jsonify({"status": "error", "message": "Failed to initialize video writer. Check permissions."}), 500
    except Exception as e:
        print(f"Error starting recording: {e}")
        return jsonify({"status": "error", "message": f"Server error: {e}"}), 500

@app.route('/stop_recording', methods=['POST'])
def stop_recording():
    global video_writer
    global last_eardrum_score, last_quality_score
    if not is_recording.is_set():
        return jsonify({"status": "error", "message": "Not currently recording."}), 409

    is_recording.clear()
    try:
        data = request.get_json() or {}
        filename = data.get('filename')

        if video_writer:
            video_writer.release()
            video_writer = None
            
            # === 新增：停止后清空叠字分数（这样 generate_frames 不会叠字）
            last_eardrum_score = None
            last_quality_score = None

            # 汇总：是否存在某 1 秒内 ≥5 帧满足条件
            try:
                any_second_good = any(cnt >= 5 for cnt in per_second_good_counts.values())

                # === 新增：全局 >50% 规则
                ratio_good = (total_good_frames / total_eval_frames) if total_eval_frames > 0 else 0.0
                more_than_half_good = ratio_good > 0.5
                
                is_good = any_second_good or more_than_half_good
                overall_result = "good quality video" if is_good else "low quality video"
                overall_color = "green" if is_good else "red"

            except Exception as e:
                overall_result = f"analysis error: {e}"
                overall_color = "red"

            final_path = os.path.join(RECORDINGS_DIR, filename) if filename else None
            if final_path and os.path.exists(final_path):
                return jsonify({
                    "status": "success",
                    "message": "Recording stopped and file closed.",
                    "filepath": final_path,
                    "filename": filename,
                    "analysis_result": overall_result,
                    "analysis_color": overall_color,
                    "ratio_good": round(ratio_good, 3),
                    "total_eval_frames": int(total_eval_frames),
                    "total_good_frames": int(total_good_frames),
                }), 200
            else:
                return jsonify({
                    "status": "success",
                    "message": "Recording stopped.",
                    "filename": filename,
                    "analysis_result": overall_result,
                    "analysis_color": overall_color,
                    "ratio_good": round(ratio_good, 3),
                    "total_eval_frames": int(total_eval_frames),
                    "total_good_frames": int(total_good_frames),
                }), 200
        else:
            return jsonify({"status": "error", "message": "Video writer object was not active."}), 500
    except Exception as e:
        print(f"Error stopping recording: {e}")
        return jsonify({"status": "error", "message": f"Server error: {e}"}), 500

@app.route('/download_file/<filename>')
def download_file(filename):
    try:
        return send_from_directory(RECORDINGS_DIR, filename, as_attachment=True)
    except FileNotFoundError:
        return "File not found.", 404

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    camera_options = ""
    if CAMERA_INDICES:
        for index in CAMERA_INDICES:
            selected = "selected" if index == current_camera_index else ""
            camera_options += f'<option value="{index}" {selected}>Camera Index {index}</option>'
    else:
        camera_options = '<option value="-1" disabled>No Cameras Found</option>'

    template_vars = {
        'camera_options': camera_options,
        'current_time_default': f'recording_{int(time.time())}',
        'current_camera_index': current_camera_index,
        'camera_indices_found': bool(CAMERA_INDICES)
    }
    return render_template('index.html', **template_vars)

# =========================
# 优雅退出
# =========================
def shutdown_handler(sig, frame):
    print("\nShutting down application and releasing resources...")
    global active_camera, video_writer
    with camera_lock:
        if active_camera and 'cap' in active_camera and active_camera['cap'].isOpened():
            active_camera['cap'].release()
            print("Released active camera.")
        if video_writer:
            video_writer.release()
            print("Released video writer.")
    sys.exit(0)

signal.signal(signal.SIGINT, shutdown_handler)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
