"""
Monitor Logger

为视频抽帧检测与摄像头实时监控提供实时日志记录、事件聚合与报告生成能力。
每个监控会话会生成一个 JSON 日志文件与一个 Markdown 报告文件。
"""

import os
import json
import base64
import threading
from datetime import datetime
from typing import Dict, List, Any, Optional

try:
    import cv2
except Exception:
    cv2 = None


class MonitorSession:
    """表示一次视频/摄像头监控会话，负责收集检测事件并生成日志与报告。"""

    def __init__(self, source_type: str, source_name: str, log_dir: str, report_dir: str):
        """
        Args:
            source_type: "video" 或 "camera"
            source_name: 源标识（视频文件名 / 摄像头ID）
            log_dir: 日志目录
            report_dir: 报告目录
        """
        self.source_type = source_type
        self.source_name = source_name
        self.start_time = datetime.now()
        self.events: List[Dict[str, Any]] = []
        self.total_processed = 0
        self.detected_frames = 0
        self.total_detections = 0
        self.total_detected_frames = 0
        self.widths = []
        self.lengths = []
        self.confidences = []
        self.lock = threading.Lock()
        self._file = None
        self._log_path = None
        self._log_file = None
        self.detection_log = []  # 记录每个检出事件
        self.crack_types = {}    # 类型统计
        self.frame_count = 0

        self.log_dir = log_dir
        self.report_dir = report_dir
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(report_dir, exist_ok=True)

    @property
    def session_id(self) -> str:
        return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

    def open_log(self):
        """打开实时日志文件（NDJSON）。"""
        fname = f"monitor_{self.source_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.ndjson"
        self._log_path = os.path.join(self.log_dir, fname)
        self._log_file = open(self._log_path, "w", encoding="utf-8")
        self._write_entry({
            "type": "session_start",
            "source_type": self.source_type,
            "source_name": self.source_name,
            "timestamp": datetime.now().isoformat(),
        })
        return self._log_path

    def _write_entry(self, entry: Dict[str, Any]):
        if self._log_file:
            try:
                self._log_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
                self._log_file.flush()
            except Exception:
                pass

    def log_frame(self, frame_idx: int, num_detections: int, conf: float,
                  avg_conf: float, widths: List[float], lengths: List[float],
                  snapshot_b64: Optional[str] = None):
        """记录一帧的检测统计。"""
        with self.lock:
            self.total_processed += 1
            if num_detections > 0:
                self.detected_frames += 1
                self.total_detections += num_detections
                self.widths.extend(widths)
                self.lengths.extend(lengths)
            self.frame_count += 1

            entry = {
                "type": "frame",
                "frame_idx": frame_idx,
                "timestamp": datetime.now().isoformat(),
                "num_detections": num_detections,
                "has_detection": num_detections > 0,
            }
            self._write_entry(entry)

            if num_detections > 0:
                det_entry = {
                    "type": "event",
                    "frame_idx": frame_idx,
                    "timestamp": datetime.now().isoformat(),
                    "num_detections": num_detections,
                    "avg_conf": round(avg_conf, 3),
                    "widths": widths,
                    "lengths": lengths,
                }
                self.detection_log.append(det_entry)
                self._write_entry(det_entry)

    def finalize(self, reason: str = "completed") -> Dict[str, Any]:
        """结束会话，生成报告文件，返回汇总信息。"""
        with self.lock:
            end_time = datetime.now()
            duration = (end_time - self.start_time).total_seconds()
            avg_fps = (self.total_processed / duration) if duration > 0 else 0
            detected_ratio = (self.detected_frames / self.total_processed * 100) if self.total_processed > 0 else 0

            summary = {
                "type": "session_end",
                "source_type": self.source_type,
                "source_name": self.source_name,
                "start_time": self.start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "duration_sec": round(duration, 2),
                "total_processed": self.total_processed,
                "detected_frames": self.detected_frames,
                "total_detections": self.total_detections,
                "detected_ratio": round(detected_ratio, 2),
                "avg_fps": round(avg_fps, 1),
                "avg_width_mm": round(sum(self.widths) / len(self.widths), 2) if self.widths else 0,
                "max_width_mm": round(max(self.widths), 2) if self.widths else 0,
                "avg_length_mm": round(sum(self.lengths) / len(self.lengths), 2) if self.lengths else 0,
                "max_length_mm": round(max(self.lengths), 2) if self.lengths else 0,
                "event_count": len(self.detection_log),
                "reason": reason,
            }
            self._write_entry(summary)

            if self._log_file:
                try:
                    self._log_file.close()
                except Exception:
                    pass
            return summary

    def build_report_markdown(self, extra: Optional[Dict[str, Any]] = None) -> str:
        """基于会话汇总生成 Markdown 报告。"""
        summary = self.finalize(reason="report")
        src_label = "视频文件" if self.source_type == "video" else "摄像头"
        lines = []
        lines.append("# 实时监控日志报告")
        lines.append("")
        lines.append(f"**监控类型**：{src_label}")
        lines.append(f"**监控对象**：{self.source_name}")
        lines.append(f"**开始时间**：{self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"**结束时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"**检测模型**：YOLO 分割模型 + 混合注意力机制")
        lines.append("")

        # 摘要
        lines.append("## 一、监控摘要")
        lines.append("")
        lines.append(f"本次监控共处理 **{summary['total_processed']}** 帧画面，其中 **{summary['detected_frames']}** 帧检出裂隙，检出率为 **{summary['detected_ratio']}%**。")
        lines.append("")
        lines.append("| 指标 | 数值 |")
        lines.append("|------|------|")
        lines.append(f"| 监控时长 | {summary['duration_sec']} 秒 |")
        lines.append(f"| 处理帧数 | {summary['total_processed']} |")
        lines.append(f"| 检出裂隙帧数 | {summary['detected_frames']} |")
        lines.append(f"| 裂隙检出总数 | {summary['total_detections']} |")
        lines.append(f"| 平均帧率 | {summary['avg_fps']} FPS |")
        lines.append(f"| 平均裂隙宽度 | {summary['avg_width_mm']} mm |")
        lines.append(f"| 最大裂隙宽度 | {summary['max_width_mm']} mm |")
        lines.append(f"| 平均裂隙长度 | {summary['avg_length_mm']} mm |")
        lines.append(f"| 最大裂隙长度 | {summary['max_length_mm']} mm |")
        lines.append("")

        # 事件列表
        lines.append("## 二、检出事件明细")
        lines.append("")
        if not self.detection_log:
            lines.append("监控期间未检出明显裂隙。")
            lines.append("")
        else:
            lines.append("| 序号 | 帧号 | 时间 | 检出数 | 平均置信度 | 平均宽度(mm) | 平均长度(mm) |")
            lines.append("|------|------|------|--------|------------|--------------|--------------|")
            for i, e in enumerate(self.detection_log, 1):
                t = e["timestamp"][11:19]
                aw = round(sum(e["widths"]) / len(e["widths"]), 2) if e["widths"] else 0
                al = round(sum(e["lengths"]) / len(e["lengths"]), 2) if e["lengths"] else 0
                lines.append(
                    f"| {i} | {e['frame_idx']} | {t} | {e['num_detections']} | "
                    f"{e['avg_conf']} | {aw} | {al} |"
                )
            lines.append("")

        # 结论
        lines.append("## 三、结论与建议")
        lines.append("")
        if summary["total_detections"] == 0:
            lines.append("监控期间未发现明显裂隙发育，画面结构完整性较好，建议继续保持常规巡查。")
        elif summary["max_width_mm"] >= 5.0:
            lines.append("监控期间检出宽度较大的裂隙（≥5mm），裂隙发育程度已达**危急**级别。")
            lines.append("1. 建议立即组织专业人员现场勘查，制定抢险加固方案。")
            lines.append("2. 对影响区域设立警戒，防止突发性岩体失稳。")
            lines.append("3. 保持持续实时监控，布设自动化变形监测点。")
        elif summary["max_width_mm"] >= 2.0:
            lines.append("监控期间检出中等宽度裂隙（2~5mm），裂隙发育程度为**严重**。")
            lines.append("1. 建议对该区域布设监测点，关注裂隙扩展速率。")
            lines.append("2. 结合现场地质条件排查成因，制定针对性加固方案。")
            lines.append("3. 定期复测评估发展趋势。")
        else:
            lines.append("监控期间检出的裂隙宽度较小，处于**早期发育**阶段。")
            lines.append("1. 建议常规监测，纳入日常巡检范围。")
            lines.append("2. 对表面裂隙采取封闭处理，防止水分渗入加速扩展。")
            lines.append("3. 定期复测跟踪其变化趋势。")
        lines.append("")

        lines.append("---")
        lines.append("")
        lines.append("*本报告由自动化裂隙监控系统实时生成，仅供工程技术人员参考。*")
        return "\n".join(lines)

    def save_report(self, md: str) -> str:
        """保存 Markdown 报告文件，返回相对 URL。"""
        fname = f"monitor_report_{self.source_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        path = os.path.join(self.report_dir, fname)
        with open(path, "w", encoding="utf-8") as f:
            f.write(md)
        return f"/view_report/{fname}"


def list_monitor_sessions(log_dir: str, limit: int = 50) -> List[Dict[str, Any]]:
    """列出最近的监控日志文件及其摘要。"""
    if not os.path.isdir(log_dir):
        return []
    sessions = []
    for fname in os.listdir(log_dir):
        if not fname.endswith(".ndjson"):
            continue
        fpath = os.path.join(log_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                lines = f.readlines()
            if not lines:
                continue
            first = json.loads(lines[0])
            last = json.loads(lines[-1]) if lines[-1].strip() else {}
            sessions.append({
                "filename": fname,
                "path": fpath,
                "source_type": first.get("source_type"),
                "source_name": first.get("source_name"),
                "start_time": first.get("timestamp"),
                "end_time": last.get("end_time"),
                "duration_sec": last.get("duration_sec"),
                "total_processed": last.get("total_processed"),
                "detected_frames": last.get("detected_frames"),
                "total_detections": last.get("total_detections"),
                "detected_ratio": last.get("detected_ratio"),
                "avg_fps": last.get("avg_fps"),
            })
        except Exception:
            continue
    sessions.sort(key=lambda s: s.get("start_time") or "", reverse=True)
    return sessions[:limit]
