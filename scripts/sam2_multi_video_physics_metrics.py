import os
import sys
import gc
import json
import csv
import shutil
import contextlib
from typing import List, Dict, Tuple, Optional

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================
# USER SETTINGS
# ============================================================
VIDEO_ITEMS = [
    {"name": "groundtruth", "video_path": "/home/jwen/Documents/Github/physics_test_density/testing_data/WoodCube_Original.mp4"},
    {"name": "sora",        "video_path": "/home/jwen/Documents/Github/physics_test_density/testing_data/WoodCube_Sora.mp4"},
    {"name": "kling",       "video_path": "/home/jwen/Documents/Github/physics_test_density/testing_data/WoodCube_Kling.mp4"},
    {"name": "veo",         "video_path": "/home/jwen/Documents/Github/physics_test_density/testing_data/WoodCube_Veo.mp4"},
]

OUTPUT_ROOT = "Snapshot/WoodCube"

# Change these to your local SAM2 repo/checkpoint
SAM2_REPO = "/home/jwen/Documents/Github/sam2"
MODEL_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
CHECKPOINT = "/home/jwen/Documents/Github/sam2/checkpoints/sam2.1_hiera_large.pt"

# SAM2 / tracking settings
OBJ_ID = 1
MASK_THRESHOLD = 0.0
USE_VOS_OPTIMIZED = False
JPEG_QUALITY = 95
OVERLAY_ALPHA = 0.45
EXPORT_MASK_PNG = True

# Memory-saving knobs passed to predictor.init_state. Useful on consumer GPUs
# (e.g. 12 GB) when running multiple videos in one process. Frames are
# decoded once into a CPU tensor and paged onto GPU as needed; the per-frame
# inference state can also be kept on CPU at the cost of some speed.
OFFLOAD_VIDEO_TO_CPU = True
OFFLOAD_STATE_TO_CPU = False
ASYNC_LOADING_FRAMES = False

# Auto-suggest review of frames whose mask area drops below this fraction of the
# previous valid frame's area, or grows by more than the inverse. Used only to
# print a hint, never to skip frames.
AREA_DROP_RATIO = 0.25
AREA_GROW_RATIO = 4.0

# Metric settings
COMMON_NUM_SAMPLES = 200       # resample each metric curve to a common normalized time grid [0,1]
SMOOTHING_WINDOW = 7           # odd integer >= 1; applied to normalized y before derivatives
MIN_VALID_MASK_PIXELS = 8      # if mask has fewer foreground pixels than this, treat as missing
ANNOTATE_WATERLINE_ON_FRAME = 0  # frame index to draw the waterline on (per video)


# ============================================================
# Helpers
# ============================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def sanitize_name(name: str) -> str:
    keep = []
    for ch in name:
        if ch.isalnum() or ch in ('-', '_'):
            keep.append(ch)
        else:
            keep.append('_')
    return ''.join(keep)


def moving_average_1d(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x.copy()
    if window % 2 == 0:
        window += 1
    pad = window // 2
    xpad = np.pad(x, (pad, pad), mode='edge')
    kernel = np.ones(window, dtype=np.float64) / window
    y = np.convolve(xpad, kernel, mode='valid')
    return y.astype(np.float64)


def fill_missing_linear(x: np.ndarray) -> np.ndarray:
    y = x.astype(np.float64).copy()
    n = len(y)
    valid = np.isfinite(y)
    if valid.sum() == 0:
        return np.full_like(y, np.nan, dtype=np.float64)
    if valid.sum() == 1:
        y[:] = y[valid][0]
        return y
    idx = np.arange(n)
    y[~valid] = np.interp(idx[~valid], idx[valid], y[valid])
    return y


def resample_to_common_grid(t_src: np.ndarray, y_src: np.ndarray, num_samples: int) -> Tuple[np.ndarray, np.ndarray]:
    t_common = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)
    valid = np.isfinite(y_src) & np.isfinite(t_src)
    if valid.sum() == 0:
        return t_common, np.full(num_samples, np.nan, dtype=np.float64)
    if valid.sum() == 1:
        return t_common, np.full(num_samples, y_src[valid][0], dtype=np.float64)
    y_common = np.interp(t_common, t_src[valid], y_src[valid])
    return t_common, y_common


def overlay_mask(frame_bgr: np.ndarray, mask_bool: Optional[np.ndarray], alpha: float = 0.45,
                 color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    out = frame_bgr.copy()
    color_arr = np.array(color, dtype=np.uint8)
    if mask_bool is not None and mask_bool.any():
        out[mask_bool] = (alpha * color_arr + (1.0 - alpha) * out[mask_bool]).astype(np.uint8)
    return out


def draw_prompt_marks(frame: np.ndarray, box: Optional[np.ndarray],
                      points: Optional[np.ndarray], labels: Optional[np.ndarray]) -> np.ndarray:
    out = frame.copy()
    if box is not None:
        x1, y1, x2, y2 = np.asarray(box).astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
    if points is not None and len(points) > 0:
        for (x, y), lab in zip(np.asarray(points).astype(int), labels):
            color = (0, 255, 0) if lab == 1 else (0, 0, 255)
            cv2.circle(out, (x, y), 5, color, -1)
            cv2.circle(out, (x, y), 9, color, 2)
    return out


def draw_waterline(frame: np.ndarray, pt1: Tuple[int, int], pt2: Tuple[int, int], y_line: int) -> np.ndarray:
    out = frame.copy()
    cv2.circle(out, pt1, 5, (255, 255, 0), -1)
    cv2.circle(out, pt2, 5, (255, 255, 0), -1)
    cv2.line(out, (0, y_line), (out.shape[1] - 1, y_line), (255, 255, 0), 2)
    cv2.line(out, pt1, pt2, (0, 255, 255), 1)
    return out


def extract_frames(video_path: str, out_dir: str, jpeg_quality: int = 95) -> Dict[str, float]:
    ensure_dir(out_dir)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {video_path}')
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imwrite(os.path.join(out_dir, f'{idx:05d}.jpg'), frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        idx += 1
    cap.release()
    return {
        'fps': fps,
        'width': width,
        'height': height,
        'frame_count': idx if frame_count_meta <= 0 else max(frame_count_meta, idx),
    }


def get_frame_or_raise(frames_dir: str, frame_idx: int) -> np.ndarray:
    path = os.path.join(frames_dir, f'{frame_idx:05d}.jpg')
    img = cv2.imread(path)
    if img is None:
        raise RuntimeError(f'Cannot read frame: {path}')
    return img


def autocast_ctx(device: torch.device):
    if device.type == 'cuda':
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def release_gpu_memory():
    """Run between videos to free the previous video's frame tensors."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


# ============================================================
# Single-frame prompt editor (interactive)
# ============================================================
class PromptUI:
    """Draw a box and/or click points on a single frame.

    - Drag LEFT mouse to draw a box
    - SHIFT + LEFT click  = positive point
    - SHIFT + RIGHT click = negative point
    - r = reset prompts on this frame
    - Backspace = remove last point
    - Enter / Space = confirm, q / Esc = cancel this annotation
    """

    def __init__(self, image_bgr, title_lines=None, background_overlay=None, window_title='SAM2 prompt editor'):
        base = background_overlay if background_overlay is not None else image_bgr
        self.original = base.copy()
        self.image = base.copy()
        self.box = None
        self.points = []
        self.labels = []
        self.drawing = False
        self.start_xy = None
        self.temp_box = None
        self.window_name = window_title
        self.title_lines = title_lines or [
            "Drag LEFT mouse = box",
            "SHIFT + LEFT click = positive point, SHIFT + RIGHT click = negative point",
            "r = reset, Backspace = undo last point, Enter/Space = confirm, q/Esc = cancel",
        ]

    def redraw(self):
        canvas = self.original.copy()
        if self.box is not None:
            x1, y1, x2, y2 = self.box
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
        if self.temp_box is not None:
            x1, y1, x2, y2 = self.temp_box
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 0), 1)
        for (x, y), lab in zip(self.points, self.labels):
            color = (0, 255, 0) if lab == 1 else (0, 0, 255)
            cv2.circle(canvas, (x, y), 5, color, -1)
            cv2.circle(canvas, (x, y), 9, color, 2)
        y = 25
        for t in self.title_lines:
            cv2.putText(canvas, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(canvas, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            y += 24
        self.image = canvas

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if flags & cv2.EVENT_FLAG_SHIFTKEY:
                self.points.append((x, y))
                self.labels.append(1)
                self.redraw()
                return
            self.drawing = True
            self.start_xy = (x, y)
            self.temp_box = (x, y, x, y)
            self.redraw()
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing and self.start_xy is not None:
                x0, y0 = self.start_xy
                self.temp_box = (min(x0, x), min(y0, y), max(x0, x), max(y0, y))
                self.redraw()
        elif event == cv2.EVENT_LBUTTONUP:
            if self.drawing and self.start_xy is not None:
                self.drawing = False
                x0, y0 = self.start_xy
                x1, y1, x2, y2 = min(x0, x), min(y0, y), max(x0, x), max(y0, y)
                if abs(x2 - x1) >= 3 and abs(y2 - y1) >= 3:
                    self.box = (x1, y1, x2, y2)
                self.temp_box = None
                self.start_xy = None
                self.redraw()
        elif event == cv2.EVENT_RBUTTONDOWN:
            if flags & cv2.EVENT_FLAG_SHIFTKEY:
                self.points.append((x, y))
                self.labels.append(0)
                self.redraw()

    def run(self, require_box=False):
        self.redraw()
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.on_mouse)
        while True:
            cv2.imshow(self.window_name, self.image)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 32):  # Enter / Space
                if require_box and self.box is None:
                    print('[WARN] Please draw a box first.')
                    continue
                if self.box is None and len(self.points) == 0:
                    print('[WARN] Provide a box or at least one point.')
                    continue
                if self.box is None and not any(l == 1 for l in self.labels):
                    print('[WARN] Need at least one positive point if no box is drawn.')
                    continue
                break
            elif key in (ord('r'), ord('R')):
                self.box = None
                self.points = []
                self.labels = []
                self.temp_box = None
                self.start_xy = None
                self.redraw()
            elif key in (8, 127):  # Backspace / Delete
                if self.points:
                    self.points.pop()
                    self.labels.pop()
                    self.redraw()
            elif key in (27, ord('q'), ord('Q')):
                cv2.destroyWindow(self.window_name)
                return None
        cv2.destroyWindow(self.window_name)
        box_arr = np.array(self.box, dtype=np.float32) if self.box is not None else None
        pts_arr = np.array(self.points, dtype=np.float32) if self.points else np.zeros((0, 2), dtype=np.float32)
        lab_arr = np.array(self.labels, dtype=np.int32) if self.labels else np.zeros((0,), dtype=np.int32)
        return box_arr, pts_arr, lab_arr


# ============================================================
# Waterline editor (manual click of two points along the waterline)
# ============================================================
class HorizontalLineUI:
    def __init__(self, image_bgr: np.ndarray, title: str = 'Waterline editor'):
        self.original = image_bgr.copy()
        self.image = image_bgr.copy()
        self.window_name = title
        self.points = []

    def redraw(self):
        canvas = self.original.copy()
        if len(self.points) >= 1:
            cv2.circle(canvas, self.points[0], 5, (255, 255, 0), -1)
        if len(self.points) >= 2:
            cv2.circle(canvas, self.points[1], 5, (255, 255, 0), -1)
            y_line = int(round((self.points[0][1] + self.points[1][1]) / 2.0))
            cv2.line(canvas, self.points[0], self.points[1], (0, 255, 255), 1)
            cv2.line(canvas, (0, y_line), (canvas.shape[1] - 1, y_line), (255, 255, 0), 2)
        lines = [
            'Click 2 points along the waterline',
            'A full-width horizontal waterline will be built from their average y',
            'r = reset, Space/Enter = confirm, q/Esc = quit',
        ]
        y = 25
        for t in lines:
            cv2.putText(canvas, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(canvas, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            y += 24
        self.image = canvas

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.points) < 2:
                self.points.append((x, y))
            else:
                self.points[1] = (x, y)
            self.redraw()

    def run(self) -> Tuple[Tuple[int, int], Tuple[int, int], int]:
        self.redraw()
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.on_mouse)
        while True:
            cv2.imshow(self.window_name, self.image)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 32):
                if len(self.points) < 2:
                    print('[WARN] Please click two points along the waterline.')
                    continue
                break
            elif key in (ord('r'), ord('R')):
                self.points = []
                self.redraw()
            elif key in (27, ord('q'), ord('Q')):
                cv2.destroyWindow(self.window_name)
                raise SystemExit('User cancelled.')
        cv2.destroyWindow(self.window_name)
        pt1, pt2 = self.points[0], self.points[1]
        y_line = int(round((pt1[1] + pt2[1]) / 2.0))
        return pt1, pt2, y_line


# ============================================================
# Tracking session: holds inference state + per-frame annotations
# ============================================================
class TrackingSession:
    def __init__(self, predictor, frames_dir: str, device: torch.device, obj_id: int = 1):
        self.predictor = predictor
        self.frames_dir = frames_dir
        self.device = device
        self.obj_id = obj_id
        self.annotations: Dict[int, Dict] = {}
        self.video_segments: Dict[int, np.ndarray] = {}
        with torch.inference_mode():
            self.inference_state = predictor.init_state(
                video_path=frames_dir,
                offload_video_to_cpu=OFFLOAD_VIDEO_TO_CPU,
                offload_state_to_cpu=OFFLOAD_STATE_TO_CPU,
                async_loading_frames=ASYNC_LOADING_FRAMES,
            )

    def close(self):
        """Release this session's GPU memory so the next video can use init_state."""
        if getattr(self, 'inference_state', None) is not None:
            try:
                with torch.inference_mode():
                    self.predictor.reset_state(self.inference_state)
            except Exception:
                pass
            self.inference_state = None
        self.video_segments = {}
        self.annotations = {}

    def reset_predictor_state(self):
        with torch.inference_mode():
            self.predictor.reset_state(self.inference_state)

    def set_annotation(self, frame_idx: int, box, points, labels):
        self.annotations[frame_idx] = {
            'box': box,
            'points': points if points is not None else np.zeros((0, 2), dtype=np.float32),
            'labels': labels if labels is not None else np.zeros((0,), dtype=np.int32),
        }

    def remove_annotation(self, frame_idx: int):
        self.annotations.pop(frame_idx, None)

    def propagate(self):
        if not self.annotations:
            print('[WARN] No annotations to propagate.')
            return
        self.reset_predictor_state()
        with torch.inference_mode(), autocast_ctx(self.device):
            for fidx in sorted(self.annotations.keys()):
                ann = self.annotations[fidx]
                pts = ann['points'] if len(ann['points']) > 0 else None
                labs = ann['labels'] if len(ann['labels']) > 0 else None
                self.predictor.add_new_points_or_box(
                    inference_state=self.inference_state,
                    frame_idx=fidx,
                    obj_id=self.obj_id,
                    points=pts,
                    labels=labs,
                    box=ann['box'],
                )
            self.video_segments = {}
            for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(self.inference_state):
                for i, oid in enumerate(out_obj_ids):
                    if int(oid) != self.obj_id:
                        continue
                    mask = (out_mask_logits[i] > MASK_THRESHOLD).detach().cpu().numpy().squeeze().astype(bool)
                    self.video_segments[int(out_frame_idx)] = mask
        self._report_suspicious_frames()

    def _report_suspicious_frames(self):
        prev_area = None
        suspicious = []
        for fidx in sorted(self.video_segments.keys()):
            area = int(self.video_segments[fidx].sum())
            if area == 0:
                if prev_area is not None and prev_area > 0:
                    suspicious.append((fidx, 'mask vanished'))
            else:
                if prev_area is not None and prev_area > 0:
                    ratio = area / max(prev_area, 1)
                    if ratio < AREA_DROP_RATIO:
                        suspicious.append((fidx, f'area dropped {prev_area}->{area}'))
                    elif ratio > AREA_GROW_RATIO:
                        suspicious.append((fidx, f'area grew {prev_area}->{area}'))
                prev_area = area
        if suspicious:
            print(f'[HINT] {len(suspicious)} frame(s) look suspicious; consider reviewing them:')
            for fidx, reason in suspicious[:20]:
                print(f'       frame {fidx}: {reason}')
            if len(suspicious) > 20:
                print(f'       ... and {len(suspicious) - 20} more')


# ============================================================
# Review / refinement UI
# ============================================================
class ReviewUI:
    """Scrub through frames, view current mask, re-annotate failing frames."""

    def __init__(self, session: TrackingSession, frame_count: int, frames_dir: str, video_name: str = ''):
        self.session = session
        self.frame_count = frame_count
        self.frames_dir = frames_dir
        self.cur = 0
        suffix = f' [{video_name}]' if video_name else ''
        self.window_name = f'SAM2 review{suffix} (drag scrub bar; a=annotate p=propagate s=save q=skip)'
        self.dirty = False

        first_frame = cv2.imread(os.path.join(frames_dir, '00000.jpg'))
        if first_frame is None:
            raise RuntimeError('ReviewUI could not read the first frame to size the scrubber.')
        self.img_h, self.img_w = first_frame.shape[:2]
        self.scrub_pad = 10
        self.scrub_h = 22
        self.scrub_bottom_margin = 8
        self._scrub_dragging = False

    def _frame_path(self, idx):
        return os.path.join(self.frames_dir, f'{idx:05d}.jpg')

    def _scrub_bar_rect(self):
        y1 = self.img_h - self.scrub_bottom_margin - self.scrub_h
        y2 = self.img_h - self.scrub_bottom_margin
        return self.scrub_pad, y1, self.img_w - self.scrub_pad, y2

    def _x_to_frame(self, x):
        usable = self.img_w - 2 * self.scrub_pad
        rel = (x - self.scrub_pad) / max(usable, 1)
        rel = max(0.0, min(1.0, rel))
        return int(round(rel * max(self.frame_count - 1, 0)))

    def _on_mouse(self, event, x, y, flags, param):
        x1, y1, x2, y2 = self._scrub_bar_rect()
        in_bar = (x1 - 4 <= x <= x2 + 4) and (y1 - 6 <= y <= y2 + 6)
        if event == cv2.EVENT_LBUTTONDOWN and in_bar:
            self._scrub_dragging = True
            self.cur = self._x_to_frame(x)
        elif event == cv2.EVENT_MOUSEMOVE and self._scrub_dragging:
            self.cur = self._x_to_frame(x)
        elif event == cv2.EVENT_LBUTTONUP:
            self._scrub_dragging = False

    def _build_window(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self._on_mouse)

    def _render(self):
        idx = self.cur
        frame = cv2.imread(self._frame_path(idx))
        if frame is None:
            return None
        mask = self.session.video_segments.get(idx)
        vis = frame
        if mask is not None and mask.any():
            vis = overlay_mask(frame, mask, alpha=OVERLAY_ALPHA)
            ys, xs = np.where(mask)
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.circle(vis, (int(xs.mean()), int(ys.mean())), 4, (255, 255, 255), -1)
        if idx in self.session.annotations:
            ann = self.session.annotations[idx]
            vis = draw_prompt_marks(vis, ann['box'], ann['points'], ann['labels'])

        keyframes = sorted(self.session.annotations.keys())
        area = int(mask.sum()) if mask is not None else 0
        lines = [
            f'frame {idx}/{self.frame_count - 1}    mask area: {area}',
            f"keyframes: {keyframes}    {'[NEEDS PROPAGATION]' if self.dirty else ''}",
            ', . = -/+ 1 frame   [ ] = -/+ 10   a=annotate  d=del-kf  p=propagate  s=save  q=skip',
        ]
        y = 25
        for t in lines:
            cv2.putText(vis, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            y += 24

        x1, y1, x2, y2 = self._scrub_bar_rect()
        cv2.rectangle(vis, (x1, y1), (x2, y2), (60, 60, 60), -1)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (180, 180, 180), 1)
        usable_w = x2 - x1
        if self.frame_count > 1:
            for kf in keyframes:
                kx = x1 + int(usable_w * kf / (self.frame_count - 1))
                cv2.line(vis, (kx, y1 + 2), (kx, y2 - 2), (0, 220, 0), 2)
            cur_x = x1 + int(usable_w * idx / (self.frame_count - 1))
            cv2.line(vis, (cur_x, y1 - 3), (cur_x, y2 + 3), (0, 255, 255), 2)
            cv2.circle(vis, (cur_x, (y1 + y2) // 2),
                       (y2 - y1) // 2 - 2, (0, 255, 255), -1)
        return vis

    def _annotate_current(self):
        idx = self.cur
        frame = cv2.imread(self._frame_path(idx))
        if frame is None:
            return
        mask = self.session.video_segments.get(idx)
        bg = overlay_mask(frame, mask, alpha=0.30) if mask is not None else frame
        title = [
            f'Annotating frame {idx}.  Drag LEFT = box, SHIFT+LEFT = pos pt, SHIFT+RIGHT = neg pt.',
            'r=reset  Backspace=undo  Enter/Space=confirm  q/Esc=cancel',
        ]
        result = PromptUI(frame, title_lines=title, background_overlay=bg).run(require_box=False)
        if result is None:
            print(f'[INFO] cancelled annotation on frame {idx}')
            return
        box, pts, labs = result
        self.session.set_annotation(idx, box, pts, labs)
        self.dirty = True
        print(f"[INFO] saved annotation on frame {idx} (box={'yes' if box is not None else 'no'}, pts={len(pts)})")

    def _delete_current(self):
        idx = self.cur
        if idx in self.session.annotations:
            self.session.remove_annotation(idx)
            self.dirty = True
            print(f'[INFO] removed annotation on frame {idx}')
        else:
            print(f'[INFO] frame {idx} has no annotation')

    def _jump_to_frame_via_terminal(self):
        try:
            s = input('Jump to frame index: ').strip()
            target = int(s)
            self.cur = max(0, min(self.frame_count - 1, target))
        except Exception as e:
            print(f'[WARN] invalid input: {e}')

    def run(self) -> bool:
        self._build_window()
        print()
        print('[INFO] Review UI controls:')
        print('         - Click or drag the scrub bar at the bottom of the video to seek.')
        print('         - , / . : step -1 / +1 frame')
        print('         - [ / ] : step -10 / +10 frames')
        print('         - h / e : jump to first / last frame')
        print('         - a     : annotate current frame (add a keyframe)')
        print('         - d     : delete annotation on current frame')
        print('         - p     : propagate (re-run tracking with all keyframes)')
        print('         - g     : type a frame index in this terminal to jump to it')
        print('         - s     : save outputs and continue to metrics')
        print('         - q/Esc : skip this video without computing metrics')
        print()

        save_requested = False
        while True:
            img = self._render()
            if img is not None:
                cv2.imshow(self.window_name, img)
            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                continue

            if key == ord('.'):
                self.cur = min(self.frame_count - 1, self.cur + 1)
            elif key == ord(','):
                self.cur = max(0, self.cur - 1)
            elif key == ord(']'):
                self.cur = min(self.frame_count - 1, self.cur + 10)
            elif key == ord('['):
                self.cur = max(0, self.cur - 10)
            elif key in (ord('h'), ord('H')):
                self.cur = 0
            elif key in (ord('e'), ord('E')):
                self.cur = self.frame_count - 1
            elif key in (ord('a'), ord('A')):
                cv2.destroyWindow(self.window_name)
                self._annotate_current()
                self._build_window()
            elif key in (ord('d'), ord('D')):
                self._delete_current()
            elif key in (ord('p'), ord('P')):
                print('[INFO] propagating with all annotations...')
                cv2.imshow(self.window_name, self._render() if img is None else img)
                cv2.waitKey(1)
                self.session.propagate()
                self.dirty = False
                print('[INFO] propagation complete.')
            elif key in (ord('g'), ord('G')):
                self._jump_to_frame_via_terminal()
            elif key in (ord('s'), ord('S')):
                if self.dirty:
                    print('[INFO] propagating before save (annotations changed)...')
                    self.session.propagate()
                    self.dirty = False
                save_requested = True
                break
            elif key in (27, ord('q'), ord('Q')):
                ans = input('Skip this video without computing metrics? (y/N): ').strip().lower()
                if ans == 'y':
                    save_requested = False
                    break
        cv2.destroyAllWindows()
        return save_requested


# ============================================================
# Output writers
# ============================================================
def compute_centroid_from_mask(mask_bool: np.ndarray) -> Tuple[float, float, int]:
    ys, xs = np.where(mask_bool)
    if len(xs) < MIN_VALID_MASK_PIXELS:
        return np.nan, np.nan, 0
    return float(xs.mean()), float(ys.mean()), int(len(xs))


def write_metrics_csv(csv_path: str, rows: List[Dict[str, float]], fieldnames: List[str]):
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_json(path: str, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def save_keyframe_annotations(session: TrackingSession, path: str):
    payload = {}
    for fidx, ann in session.annotations.items():
        payload[f'f{fidx}_box'] = ann['box'] if ann['box'] is not None else np.array([], dtype=np.float32)
        payload[f'f{fidx}_points'] = ann['points']
        payload[f'f{fidx}_labels'] = ann['labels']
    payload['frame_indices'] = np.array(sorted(session.annotations.keys()), dtype=np.int64)
    np.savez(path, **payload)


def build_predictor_and_device():
    sys.path.insert(0, SAM2_REPO)
    from sam2.build_sam import build_sam2_video_predictor

    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    predictor = build_sam2_video_predictor(
        MODEL_CFG,
        CHECKPOINT,
        device=device,
        vos_optimized=USE_VOS_OPTIMIZED,
    )
    return predictor, device


# ============================================================
# Per-video pipeline
# ============================================================
def _finalize_video_outputs(session: 'TrackingSession', name: str, video_path: str,
                            out_dir: str, frames_dir: str, masks_dir: str, vis_dir: str,
                            frame_count: int, fps: float, width: int, height: int,
                            waterline_y_px: int) -> Dict[str, np.ndarray]:
    """Compute metrics, write per-video outputs, and return the curves used for combined plots.

    Called only after the user has confirmed save in the Review UI.
    """
    frame_idxs = np.arange(frame_count, dtype=np.int32)
    t_seconds = frame_idxs.astype(np.float64) / max(fps, 1e-8)
    t_norm = np.zeros(frame_count, dtype=np.float64) if frame_count <= 1 else frame_idxs.astype(np.float64) / float(frame_count - 1)

    cx_px = np.full(frame_count, np.nan, dtype=np.float64)
    cy_px = np.full(frame_count, np.nan, dtype=np.float64)
    area_px = np.zeros(frame_count, dtype=np.int32)

    print('[INFO] Saving masks / overlays and computing centroids...')
    for fidx in range(frame_count):
        frame = get_frame_or_raise(frames_dir, fidx)
        mask_bool = session.video_segments.get(fidx, None)
        vis = frame.copy()

        if mask_bool is not None:
            if EXPORT_MASK_PNG:
                cv2.imwrite(os.path.join(masks_dir, f'{fidx:05d}.png'), mask_bool.astype(np.uint8) * 255)

            vis = overlay_mask(vis, mask_bool, alpha=OVERLAY_ALPHA)
            cx, cy, area = compute_centroid_from_mask(mask_bool)
            cx_px[fidx] = cx
            cy_px[fidx] = cy
            area_px[fidx] = area

            if np.isfinite(cx) and np.isfinite(cy):
                ys, xs = np.where(mask_bool)
                x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.circle(vis, (int(round(cx)), int(round(cy))), 4, (255, 255, 255), -1)

        cv2.line(vis, (0, waterline_y_px), (width - 1, waterline_y_px), (255, 255, 0), 2)
        if fidx in session.annotations:
            ann = session.annotations[fidx]
            vis = draw_prompt_marks(vis, ann['box'], ann['points'], ann['labels'])
        cv2.imwrite(os.path.join(vis_dir, f'{fidx:05d}.jpg'), vis, [int(cv2.IMWRITE_JPEG_QUALITY), int(JPEG_QUALITY)])

    save_keyframe_annotations(session, os.path.join(out_dir, 'keyframe_annotations.npz'))

    ann0 = session.annotations.get(0)
    if ann0 is not None:
        prompt_preview = draw_prompt_marks(get_frame_or_raise(frames_dir, 0), ann0['box'], ann0['points'], ann0['labels'])
        cv2.imwrite(os.path.join(out_dir, 'annotation_prompts.jpg'), prompt_preview)

    cy_px_filled = fill_missing_linear(cy_px)
    valid_mask = np.isfinite(cy_px)

    if not np.isfinite(cy_px_filled).any():
        raise RuntimeError(f'No valid tracked centroid found for video: {name}')

    y_norm = cy_px_filled / max(height - 1, 1)
    y_norm_smooth = moving_average_1d(y_norm, SMOOTHING_WINDOW)
    depth_rel_waterline_norm = (cy_px_filled - float(waterline_y_px)) / max(height - 1, 1)
    depth_rel_waterline_norm_smooth = moving_average_1d(depth_rel_waterline_norm, SMOOTHING_WINDOW)

    if frame_count <= 1:
        vy_fh_per_sec = np.zeros_like(y_norm_smooth)
        ay_fh_per_sec2 = np.zeros_like(y_norm_smooth)
    else:
        vy_fh_per_sec = np.gradient(y_norm_smooth, t_seconds)
        ay_fh_per_sec2 = np.gradient(vy_fh_per_sec, t_seconds)

    t_common, y_common = resample_to_common_grid(t_norm, y_norm_smooth, COMMON_NUM_SAMPLES)
    _, vy_common = resample_to_common_grid(t_norm, vy_fh_per_sec, COMMON_NUM_SAMPLES)
    _, ay_common = resample_to_common_grid(t_norm, ay_fh_per_sec2, COMMON_NUM_SAMPLES)
    _, depth_common = resample_to_common_grid(t_norm, depth_rel_waterline_norm_smooth, COMMON_NUM_SAMPLES)

    rows = []
    for i in range(frame_count):
        rows.append({
            'frame_idx': int(frame_idxs[i]),
            'time_seconds': float(t_seconds[i]),
            'time_normalized_0_1': float(t_norm[i]),
            'cx_px': float(cx_px[i]) if np.isfinite(cx_px[i]) else np.nan,
            'cy_px_raw': float(cy_px[i]) if np.isfinite(cy_px[i]) else np.nan,
            'cy_px_filled': float(cy_px_filled[i]),
            'mask_area_px': int(area_px[i]),
            'tracked_valid_raw': int(valid_mask[i]),
            'y_normalized_by_frame_height': float(y_norm[i]),
            'y_normalized_smoothed': float(y_norm_smooth[i]),
            'vertical_velocity_frameHeight_per_sec': float(vy_fh_per_sec[i]),
            'vertical_acceleration_frameHeight_per_sec2': float(ay_fh_per_sec2[i]),
            'waterline_y_px': int(waterline_y_px),
            'waterline_y_normalized': float(waterline_y_px / max(height - 1, 1)),
            'depth_relative_to_waterline_norm': float(depth_rel_waterline_norm[i]),
            'depth_relative_to_waterline_norm_smoothed': float(depth_rel_waterline_norm_smooth[i]),
        })
    write_metrics_csv(
        os.path.join(out_dir, 'per_frame_metrics.csv'),
        rows,
        fieldnames=list(rows[0].keys()),
    )

    common_rows = []
    for i in range(COMMON_NUM_SAMPLES):
        common_rows.append({
            'time_normalized_0_1': float(t_common[i]),
            'y_normalized_smoothed': float(y_common[i]),
            'vertical_velocity_frameHeight_per_sec': float(vy_common[i]),
            'vertical_acceleration_frameHeight_per_sec2': float(ay_common[i]),
            'depth_relative_to_waterline_norm_smoothed': float(depth_common[i]),
        })
    write_metrics_csv(
        os.path.join(out_dir, 'metrics_resampled_common_grid.csv'),
        common_rows,
        fieldnames=list(common_rows[0].keys()),
    )

    out_video = os.path.join(out_dir, 'tracked_overlay.mp4')
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f'Cannot open VideoWriter for: {out_video}')
    for fidx in range(frame_count):
        vis_path = os.path.join(vis_dir, f'{fidx:05d}.jpg')
        frame = cv2.imread(vis_path)
        if frame is None:
            frame = get_frame_or_raise(frames_dir, fidx)
        writer.write(frame)
    writer.release()

    fig, axes = plt.subplots(4, 1, figsize=(10, 14), sharex=True)
    axes[0].plot(t_common, y_common)
    axes[0].set_ylabel('y / frame_height')
    axes[0].set_title(f'{name} - normalized vertical position')

    axes[1].plot(t_common, vy_common)
    axes[1].set_ylabel('frame-height / sec')
    axes[1].set_title(f'{name} - vertical velocity')

    axes[2].plot(t_common, ay_common)
    axes[2].set_ylabel('frame-height / sec^2')
    axes[2].set_title(f'{name} - vertical acceleration')

    axes[3].plot(t_common, depth_common)
    axes[3].axhline(0.0, linestyle='--')
    axes[3].set_ylabel('(y - waterline) / frame_height')
    axes[3].set_xlabel('normalized time [0, 1]')
    axes[3].set_title(f'{name} - normalized depth relative to waterline')

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'metrics_plot.png'), dpi=180)
    plt.close(fig)

    save_json(os.path.join(out_dir, 'run_info.json'), {
        'name': name,
        'video_path': video_path,
        'width': width,
        'height': height,
        'fps': fps,
        'frame_count': frame_count,
        'keyframe_indices': sorted(session.annotations.keys()),
        'waterline_frame_idx': ANNOTATE_WATERLINE_ON_FRAME,
        'common_num_samples': COMMON_NUM_SAMPLES,
        'smoothing_window': SMOOTHING_WINDOW,
        'metric_notes': {
            'normalized_time': 'frame index mapped to [0,1]',
            'normalized_y': 'centroid y divided by frame height-1',
            'vertical_velocity': 'gradient of smoothed normalized y with respect to real time in seconds; units = frame-height / sec',
            'vertical_acceleration': 'gradient of vertical velocity with respect to real time in seconds; units = frame-height / sec^2',
            'depth_relative_to_waterline': '(centroid_y - waterline_y) / frame_height; positive means below waterline if image y increases downward',
        }
    })

    print(f'[INFO] Saved outputs to: {out_dir}')
    return {
        'name': name,
        't_common': t_common,
        'y_common': y_common,
        'vy_common': vy_common,
        'ay_common': ay_common,
        'depth_common': depth_common,
    }


def process_one_video(predictor, device, item: Dict[str, str]) -> Optional[Dict[str, np.ndarray]]:
    name = sanitize_name(item['name'])
    video_path = item['video_path']
    if not os.path.exists(video_path):
        raise FileNotFoundError(f'Video not found: {video_path}')

    out_dir = os.path.join(OUTPUT_ROOT, name)
    frames_dir = os.path.join(out_dir, 'frames_jpg')
    masks_dir = os.path.join(out_dir, 'masks_png')
    vis_dir = os.path.join(out_dir, 'vis_frames')
    ensure_dir(out_dir)

    # Re-extract frames every run; SAM2's init_state expects a clean numbered dir.
    if os.path.isdir(frames_dir):
        shutil.rmtree(frames_dir)
    ensure_dir(frames_dir)
    ensure_dir(masks_dir)
    ensure_dir(vis_dir)

    print('\n' + '=' * 70)
    print(f'[INFO] Processing video: {name}')
    print(f'[INFO] path: {video_path}')

    info = extract_frames(video_path, frames_dir, jpeg_quality=JPEG_QUALITY)
    fps = float(info['fps']) if info['fps'] > 0 else 30.0
    width = int(info['width'])
    height = int(info['height'])
    frame_count = len([n for n in os.listdir(frames_dir) if n.endswith('.jpg')])
    print(f'[INFO] extracted {frame_count} frames | size={width}x{height} | fps={fps:.4f}')

    # ---- waterline annotation ----
    waterline_frame = get_frame_or_raise(frames_dir, ANNOTATE_WATERLINE_ON_FRAME)
    print('[INFO] Click two points along the waterline...')
    pt1, pt2, waterline_y_px = HorizontalLineUI(waterline_frame, title=f'Waterline editor - {name}').run()
    waterline_preview = draw_waterline(waterline_frame, pt1, pt2, waterline_y_px)
    cv2.imwrite(os.path.join(out_dir, 'waterline_annotation.jpg'), waterline_preview)
    save_json(os.path.join(out_dir, 'waterline_annotation.json'), {
        'point1_xy': [int(pt1[0]), int(pt1[1])],
        'point2_xy': [int(pt2[0]), int(pt2[1])],
        'waterline_y_px': int(waterline_y_px),
        'waterline_y_normalized': float(waterline_y_px / max(height - 1, 1)),
        'annotate_frame_idx': int(ANNOTATE_WATERLINE_ON_FRAME),
    })

    # ---- build tracking session and capture frame-0 annotation ----
    print('[INFO] initializing SAM2 video state (this encodes all frames once)...')
    session = TrackingSession(predictor, frames_dir, device, obj_id=OBJ_ID)
    try:
        first_frame = get_frame_or_raise(frames_dir, 0)
        print('[INFO] Draw initial box around the object on frame 0.')
        title = [
            f'Frame 0 [{name}]: initial annotation. Drag LEFT = box (required to start).',
            'SHIFT + LEFT click = positive point, SHIFT + RIGHT click = negative point.',
            'r=reset  Backspace=undo  Enter/Space=confirm  q/Esc=skip this video',
        ]
        result = PromptUI(first_frame, title_lines=title, window_title=f'SAM2 prompt editor - {name}').run(require_box=True)
        if result is None:
            print(f'[WARN] cancelled by user before any annotation on {name}; skipping.')
            return None
        box, pts, labs = result
        session.set_annotation(0, box, pts, labs)
        print(f'[INFO] frame 0 annotation: box={box.tolist()}, points={pts.tolist()}, labels={labs.tolist()}')

        # ---- initial propagation ----
        print('[INFO] running initial propagation...')
        session.propagate()
        print(f'[INFO] tracked {len(session.video_segments)} frames.')

        # ---- interactive review / refinement ----
        print()
        print('[INFO] entering review UI. Add keyframes on failing frames, then press s to save.')
        review = ReviewUI(session, frame_count, frames_dir, video_name=name)
        save_requested = review.run()
        if not save_requested:
            print(f'[WARN] {name}: skipped without saving; no metrics will be computed.')
            return None

        return _finalize_video_outputs(
            session=session,
            name=name,
            video_path=video_path,
            out_dir=out_dir,
            frames_dir=frames_dir,
            masks_dir=masks_dir,
            vis_dir=vis_dir,
            frame_count=frame_count,
            fps=fps,
            width=width,
            height=height,
            waterline_y_px=waterline_y_px,
        )
    finally:
        session.close()
        del session
        release_gpu_memory()


# ============================================================
# Combined output writers
# ============================================================
def save_combined_plots(results: List[Dict[str, np.ndarray]]):
    if len(results) == 0:
        return
    ensure_dir(OUTPUT_ROOT)

    def save_plot(metric_key: str, title: str, ylabel: str, out_name: str, add_zero_line: bool = False):
        plt.figure(figsize=(10, 5))
        for r in results:
            plt.plot(r['t_common'], r[metric_key], label=r['name'])
        if add_zero_line:
            plt.axhline(0.0, linestyle='--')
        plt.title(title)
        plt.xlabel('normalized time [0, 1]')
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_ROOT, out_name), dpi=180)
        plt.close()

    save_plot('y_common', 'Normalized vertical trajectory comparison', 'y / frame_height', 'compare_vertical_trajectory.png')
    save_plot('vy_common', 'Vertical velocity comparison', 'frame-height / sec', 'compare_vertical_velocity.png', add_zero_line=True)
    save_plot('ay_common', 'Vertical acceleration comparison', 'frame-height / sec^2', 'compare_vertical_acceleration.png', add_zero_line=True)
    save_plot('depth_common', 'Normalized depth relative to waterline comparison', '(y - waterline) / frame_height', 'compare_depth_relative_to_waterline.png', add_zero_line=True)

    fig, axes = plt.subplots(4, 1, figsize=(11, 16), sharex=True)
    for r in results:
        axes[0].plot(r['t_common'], r['y_common'], label=r['name'])
        axes[1].plot(r['t_common'], r['vy_common'], label=r['name'])
        axes[2].plot(r['t_common'], r['ay_common'], label=r['name'])
        axes[3].plot(r['t_common'], r['depth_common'], label=r['name'])

    axes[0].set_title('Normalized vertical trajectory comparison')
    axes[0].set_ylabel('y / frame_height')
    axes[1].set_title('Vertical velocity comparison')
    axes[1].set_ylabel('frame-height / sec')
    axes[1].axhline(0.0, linestyle='--')
    axes[2].set_title('Vertical acceleration comparison')
    axes[2].set_ylabel('frame-height / sec^2')
    axes[2].axhline(0.0, linestyle='--')
    axes[3].set_title('Normalized depth relative to waterline comparison')
    axes[3].set_ylabel('(y - waterline) / frame_height')
    axes[3].axhline(0.0, linestyle='--')
    axes[3].set_xlabel('normalized time [0, 1]')

    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_ROOT, 'compare_all_metrics_4panel.png'), dpi=180)
    plt.close(fig)


def save_combined_csv(results: List[Dict[str, np.ndarray]]):
    if len(results) == 0:
        return
    out_csv = os.path.join(OUTPUT_ROOT, 'combined_metrics_common_grid.csv')
    num_samples = len(results[0]['t_common'])
    fieldnames = ['time_normalized_0_1']
    for r in results:
        n = r['name']
        fieldnames.extend([
            f'{n}__y_normalized_smoothed',
            f'{n}__vertical_velocity_frameHeight_per_sec',
            f'{n}__vertical_acceleration_frameHeight_per_sec2',
            f'{n}__depth_relative_to_waterline_norm_smoothed',
        ])

    rows = []
    for i in range(num_samples):
        row = {'time_normalized_0_1': float(results[0]['t_common'][i])}
        for r in results:
            n = r['name']
            row[f'{n}__y_normalized_smoothed'] = float(r['y_common'][i])
            row[f'{n}__vertical_velocity_frameHeight_per_sec'] = float(r['vy_common'][i])
            row[f'{n}__vertical_acceleration_frameHeight_per_sec2'] = float(r['ay_common'][i])
            row[f'{n}__depth_relative_to_waterline_norm_smoothed'] = float(r['depth_common'][i])
        rows.append(row)
    write_metrics_csv(out_csv, rows, fieldnames=fieldnames)


# ============================================================
# Main
# ============================================================
def main():
    if len(VIDEO_ITEMS) == 0:
        raise ValueError('VIDEO_ITEMS is empty. Please fill in your videos at the top of the script.')
    if not os.path.isdir(SAM2_REPO):
        raise FileNotFoundError(f'SAM2_REPO not found: {SAM2_REPO}')
    if not os.path.exists(CHECKPOINT):
        raise FileNotFoundError(f'CHECKPOINT not found: {CHECKPOINT}')

    ensure_dir(OUTPUT_ROOT)

    predictor, device = build_predictor_and_device()
    print(f'[INFO] device = {device}')

    results: List[Dict[str, np.ndarray]] = []
    for item in VIDEO_ITEMS:
        result = process_one_video(predictor, device, item)
        if result is not None:
            results.append(result)
        release_gpu_memory()

    save_combined_plots(results)
    save_combined_csv(results)

    save_json(os.path.join(OUTPUT_ROOT, 'batch_run_summary.json'), {
        'videos': [{k: v for k, v in item.items()} for item in VIDEO_ITEMS],
        'output_root': OUTPUT_ROOT,
        'common_num_samples': COMMON_NUM_SAMPLES,
        'smoothing_window': SMOOTHING_WINDOW,
        'completed_videos': [r['name'] for r in results],
        'notes': {
            'tracking': 'Per-video interactive multi-keyframe SAM2 tracking. Initial annotation on frame 0, then a Review UI lets you add keyframes on failing frames and re-propagate before saving.',
            'time_normalization': 'Each video is mapped from its own frame indices to [0,1] for comparison on the x-axis.',
            'pixel_normalization': 'Vertical position and depth are normalized by frame height.',
            'derivative_units': 'Velocity and acceleration are computed with respect to real time in seconds, giving frame-height / sec and frame-height / sec^2.',
            'depth_sign': 'Positive depth means centroid is below the annotated waterline because image y increases downward.',
        }
    })

    print('\n[INFO] All videos processed.')
    print(f'[INFO] Output root: {OUTPUT_ROOT}')
    print(f'[INFO] Combined CSV: {os.path.join(OUTPUT_ROOT, "combined_metrics_common_grid.csv")}')
    print(f'[INFO] Combined plots: {os.path.join(OUTPUT_ROOT, "compare_all_metrics_4panel.png")}')


if __name__ == '__main__':
    main()
