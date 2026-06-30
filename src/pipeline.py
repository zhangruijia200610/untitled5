"""主流程编排。

capture -> track(检测+ByteTrack) -> 锁定单一目标 -> 卡尔曼预测 -> visualize。
单目标最小验证版：每帧选检测框面积最大的车为目标并锁定其 track_id，
丢失后才重新选择；只对该目标画历史/预测轨迹，其他车仅画框。
"""
from __future__ import annotations

import ctypes
import os
from typing import Any, Dict, List, Optional

import cv2

# 全局热键虚拟键码（Windows）：不依赖窗口焦点
_VK_F9 = 0x78   # 暂停/恢复控制
_VK_F10 = 0x79  # 退出程序

from src.capture.video_source import VideoSource
from src.controller.mouse_controller import MouseController
from src.core.types import Point, Track
from src.detector.yolo_detector import YoloDetector
from src.predictor.kalman import KalmanPredictor, KalmanSmoother
from src.tracker.byte_tracker import ByteTracker
from src.visualizer.drawer import Drawer, FPSMeter


class Pipeline:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        m = cfg["model"]
        s = cfg["source"]
        v = cfg["visualizer"]
        t = cfg.get("tracker", {})
        p = cfg.get("predictor", {})
        c = cfg.get("controller", {})

        self.source = VideoSource(source=s["path"], loop=s.get("loop", False))
        self.detector = YoloDetector(
            weights=m["weights"], conf=m["conf"], iou=m["iou"],
            imgsz=m["imgsz"], device=m.get("device", ""),
            classes=m.get("classes"),
            tracker=t.get("config", "bytetrack.yaml"),
            track_conf=m.get("track_conf", 0.1),
        )
        self.tracker = ByteTracker(config=t.get("config", "bytetrack.yaml"))
        self.acquire_conf = float(m["conf"])  # 选新目标/显示阈值（已锁定目标低分也保持）
        self.predict_enabled = bool(p.get("enabled", True))
        self.history_len = int(p.get("history_len", 30))
        self.predict_len = int(p.get("predict_len", 15))
        self.predict_seconds = float(p.get("predict_seconds", 1.0))
        self.predictor: Optional[KalmanPredictor] = None  # run() 内按 fps 构建
        # 目标中心卡尔曼去抖：滤平抖动后再喂鼠标控制
        self.smooth_enabled = bool(p.get("smooth", True))
        self.smoother = KalmanSmoother(
            q=float(p.get("smooth_q", 1.0)), r=float(p.get("smooth_r", 8.0)))
        self._mouse_target_id: Optional[int] = None  # 上次喂给鼠标的目标 id
        self.target_id: Optional[int] = None
        # 目标锁定稳定化：丢失宽限帧 + 最近邻重选
        self.lost_grace = int(t.get("lost_grace", 15))  # ID 消失后保持锁定的帧数
        self.target_lost = 0                            # 目标连续未出现的帧计数
        self.last_target_center: Optional[Point] = None
        self.mouse = MouseController(
            enabled=c.get("enabled", False),
            mode=c.get("mode", "absolute"),
            smoothing=c.get("smoothing", 0.25),
            deadzone=c.get("deadzone", 8.0),
            max_step=c.get("max_step", 60.0),
            invert_x=c.get("invert_x", False),
            invert_y=c.get("invert_y", False),
            kp=c.get("kp", 0.35),
            ki=c.get("ki", 0.02),
            kd=c.get("kd", 0.1),
            integral_limit=c.get("integral_limit", 1500.0),
            max_accel=c.get("max_accel", 12.0),
            x_scale=c.get("x_scale", 1.0),
            y_scale=c.get("y_scale", 1.0),
        )
        self.mouse_lead = int(c.get("lead_frames", 5))  # 鼠标瞄准未来第 N 帧预测点

        self.drawer = Drawer(
            draw_conf=v.get("draw_conf", True),
            draw_fps=v.get("draw_fps", True),
        )
        self.show = v.get("show", True)
        self.save = v.get("save", False)
        self.output = v.get("output", "outputs/result.mp4")
        self._writer = None

        # 全局热键仅 Windows 可用；非 Windows 上禁用以免报错
        self._user32 = ctypes.windll.user32 if os.name == "nt" else None
        self._key_prev: Dict[int, bool] = {}

    def _key_rising(self, vk: int) -> bool:
        """检测某个全局按键的"刚按下"边沿（不依赖窗口焦点）。"""
        if self._user32 is None:
            return False
        down = bool(self._user32.GetAsyncKeyState(vk) & 0x8000)
        rose = down and not self._key_prev.get(vk, False)
        self._key_prev[vk] = down
        return rose

    @staticmethod
    def _largest_track_id(tracks: List[Track]) -> Optional[int]:
        if not tracks:
            return None
        def area(trk: Track) -> float:
            x1, y1, x2, y2 = trk.bbox
            return (x2 - x1) * (y2 - y1)
        return max(tracks, key=area).track_id

    def _pick_target(self, tracks: List[Track]) -> Optional[int]:
        """重选目标：有上次位置就挑离它最近的（防跳到远处别的车），
        否则（首次锁定）挑最大框（通常最近、最清晰）。"""
        if not tracks:
            return None
        if self.last_target_center is not None:
            cx, cy = self.last_target_center
            def dist(trk: Track) -> float:
                tx, ty = trk.center
                return (tx - cx) ** 2 + (ty - cy) ** 2
            return min(tracks, key=dist).track_id
        return self._largest_track_id(tracks)

    def _init_writer(self, frame) -> None:
        if not self.save or self._writer is not None:
            return
        import os
        os.makedirs(os.path.dirname(self.output) or ".", exist_ok=True)
        h, w = frame.shape[:2]
        fps = self.source.fps or 25.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(self.output, fourcc, fps, (w, h))

    def run(self) -> None:
        meter = FPSMeter()
        with self.source as src:
            # 按视频帧率把"未来约 N 秒"换算成预测帧数
            fps_src = src.fps or 25.0
            predict_len = max(self.predict_len, round(fps_src * self.predict_seconds))
            self.predictor = KalmanPredictor(
                predict_len=predict_len, history_len=self.history_len)

            for frame in src.frames():
                # 全局热键（不依赖窗口焦点）：F10 退出，F9 暂停/恢复控制
                if self._key_rising(_VK_F10):
                    break
                if self._key_rising(_VK_F9):
                    self.mouse.active = not self.mouse.active

                detections = self.detector.track(frame)
                tracks = self.tracker.update(detections)

                # 高分框：选新目标与显示的候选；已锁定目标即使低分也继续保持
                confident = [trk for trk in tracks
                             if trk.conf >= self.acquire_conf]

                # ---- 目标锁定：宽限帧 + 最近邻重选 ----
                track_by_id = {trk.track_id: trk for trk in tracks}
                target: Optional[Track] = track_by_id.get(self.target_id)
                if target is not None:
                    self.target_lost = 0
                    self.last_target_center = target.center
                else:
                    # 目标这帧没出现：宽限期内保持锁定，超期才在高分候选里重选
                    self.target_lost += 1
                    if self.target_id is None or self.target_lost > self.lost_grace:
                        self.target_id = self._pick_target(confident)
                        target = track_by_id.get(self.target_id)
                        if target is not None:
                            self.target_lost = 0
                            self.last_target_center = target.center

                # 轨迹预测只对锁定目标计算
                for trk in tracks:
                    if trk is target and self.predict_enabled:
                        trk.predicted = self.predictor.predict(list(trk.history))
                    else:
                        trk.predicted = []

                # 鼠标跟随目标车：方框中心经卡尔曼去抖后喂给 PID 控制
                if target is not None:
                    h, w = frame.shape[:2]
                    # 目标切换：重置去抖滤波与 PID，避免历史状态造成突跳
                    if target.track_id != self._mouse_target_id:
                        self.smoother.reset()
                        self.mouse.reset()
                        self._mouse_target_id = target.track_id
                    x1, y1, x2, y2 = target.bbox
                    center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                    if self.smooth_enabled:
                        fx, fy = self.smoother.update(center)
                        # 速度前馈：瞄准未来 lead 帧的位置，抵消整条链路的滞后
                        vx, vy = self.smoother.velocity()
                        lead = self.mouse_lead
                        aim = (fx + vx * lead, fy + vy * lead)
                    else:
                        aim = center
                    self.mouse.control(aim, (w, h))

                fps = meter.tick()
                # 只画高分框；锁定目标即使低分也始终画出
                draw_list = list(confident)
                if target is not None and target.track_id not in {
                        trk.track_id for trk in confident}:
                    draw_list.append(target)
                frame = self.drawer.draw_tracks(frame, draw_list, self.target_id)
                frame = self.drawer.draw_fps_overlay(frame, fps, len(draw_list))
                if self.mouse.enabled:
                    state = "ON" if self.mouse.active else "PAUSED"
                    color = (0, 255, 0) if self.mouse.active else (0, 165, 255)
                    cv2.putText(frame, f"MOUSE {state} (F9 toggle / F10 quit)",
                                (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
                                cv2.LINE_AA)

                self._init_writer(frame)
                if self._writer is not None:
                    self._writer.write(frame)

                if self.show:
                    cv2.imshow("EV Tracking", frame)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):  # ESC / q 退出
                        break

        if self._writer is not None:
            self._writer.release()
        cv2.destroyAllWindows()
