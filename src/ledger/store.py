"""
病害台账（Ledger）：把"单张图检测"升级为"同一点位长期跟踪"。

数据模型（默认 ``logs/ledger.json``）::

    sites   工程点位：名称、桩号 / 位置描述、所属工程、备注
    batches 检测批次：某个点位的一次检测，保存汇总指标与报告链接
    tracks  病害轨迹：同一处病害在多次检测之间的连续记录，含逐次观测

轨迹匹配使用归一化图像坐标（0~1），因此同一位置在不同分辨率下重拍也能对上；
匹配成功后比较宽度变化，给出 新增 / 发展 / 稳定 / 收敛 状态，
本次未再检出的轨迹标记为 闭合。台账与 ``logs/detection_history.json``
互不影响：历史记录仍是"按次的流水账"，台账负责"按点位的演变"。
"""

from __future__ import annotations

import json
import math
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

LEDGER_VERSION = 1

STATUS_NEW = "新增"
STATUS_DEVELOPING = "发展"
STATUS_STABLE = "稳定"
STATUS_CONVERGING = "收敛"
STATUS_CLOSED = "闭合"

TRACK_ACTIVE = "active"
TRACK_CLOSED = "closed"

# 宽度变化判定：相对变化 10% 或绝对变化 0.2mm，任一满足即认为状态改变。
_WIDTH_REL = 0.10
_WIDTH_ABS_MM = 0.2

# 同一病害的匹配阈值（归一化坐标）。
_IOU_MIN = 0.10
_DIST_MAX = 0.08
_DIST_REL_MAX = 0.75
_DIST_REL_CAP = 0.12


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _empty_ledger() -> Dict[str, Any]:
    return {"version": LEDGER_VERSION, "sites": [], "batches": [], "tracks": []}


def _num(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _bbox_iou(a: List[float], b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _detection_bbox(det: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
    """兼容两种 bbox 写法：engine 输出的扁平 x1..y2 与报告层的 bbox 字典。"""
    box = det.get("bbox")
    if isinstance(box, dict):
        values = [box.get("x1"), box.get("y1"), box.get("x2"), box.get("y2")]
    else:
        values = [det.get("x1"), det.get("y1"), det.get("x2"), det.get("y2")]
    if any(v is None for v in values):
        return None
    x1, y1, x2, y2 = (_num(v) for v in values)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _defect_severity(cracks: List[Dict[str, Any]]) -> Tuple[str, float]:
    """单处病害的等级：复用引擎的分级口径，避免出现第二套阈值。"""
    try:
        from src.pipeline.engine import classify_detection

        cls = classify_detection([{"separation": {"cracks": cracks}}], len(cracks))
        return cls.get("category", ""), _num(cls.get("severity_score"))
    except Exception:  # pragma: no cover - 分级不可用时不影响台账入库
        return "", 0.0


def summarize_detection(
    det: Dict[str, Any], image_width: int, image_height: int
) -> Optional[Dict[str, Any]]:
    """把一个 YOLO 检测结果压成台账需要的一条病害记录（归一化坐标）。"""
    if not image_width or not image_height:
        return None
    bbox_px = _detection_bbox(det)
    if bbox_px is None:
        return None
    cracks = (det.get("separation") or {}).get("cracks") or []
    if not cracks:
        return None

    widths = [_num(c.get("width_mm")) for c in cracks]
    lengths = [_num(c.get("length_mm")) for c in cracks]
    angles = [_num(c.get("dip_angle_deg")) for c in cracks]
    widest = max(range(len(cracks)), key=lambda i: widths[i])
    severity, score = _defect_severity(cracks)

    x1, y1, x2, y2 = bbox_px
    bbox = [
        round(x1 / image_width, 5),
        round(y1 / image_height, 5),
        round(x2 / image_width, 5),
        round(y2 / image_height, 5),
    ]
    return {
        "bbox": bbox,
        "cx": round((bbox[0] + bbox[2]) / 2, 5),
        "cy": round((bbox[1] + bbox[3]) / 2, 5),
        "max_width_mm": round(max(widths), 2),
        "avg_width_mm": round(sum(widths) / len(widths), 2),
        "max_length_mm": round(max(lengths), 2),
        "segments": len(cracks),
        "dip_angle_deg": round(angles[widest], 1),
        "severity": severity,
        "severity_score": round(score, 1),
        "confidence": round(_num(det.get("confidence")), 3),
    }


def _match_score(prev: Dict[str, Any], cur: Dict[str, Any]) -> Optional[Tuple[int, float]]:
    """
    两处病害是否为同一处的打分，返回 (优先级, 距离度量)；None 表示不匹配。

    优先看 bbox 重叠，其次看形心距离，最后按病害自身尺寸放宽——
    同一处裂隙在不同角度拍摄时 bbox 可能偏移，但形心不会跑到别处。
    """
    iou = _bbox_iou(prev["bbox"], cur["bbox"])
    if iou >= _IOU_MIN:
        return 0, -iou
    dist = math.hypot(prev["cx"] - cur["cx"], prev["cy"] - cur["cy"])
    if dist <= _DIST_MAX:
        return 1, dist
    diag_prev = math.hypot(prev["bbox"][2] - prev["bbox"][0], prev["bbox"][3] - prev["bbox"][1])
    diag_cur = math.hypot(cur["bbox"][2] - cur["bbox"][0], cur["bbox"][3] - cur["bbox"][1])
    limit = min(_DIST_REL_CAP, _DIST_REL_MAX * max(diag_prev, diag_cur))
    if dist <= limit:
        return 2, dist
    return None


def _change_status(prev_width: float, cur_width: float) -> str:
    """
    宽度变化判定。

    阈值取 ``max(0.2mm, 10% × 上次宽度)``：绝对下限用来压住重复量测的噪声
    （宽度 MAE 约 0.55px ≈ 0.06mm），相对项保证宽裂隙按比例判定。
    """
    delta = cur_width - prev_width
    limit = max(_WIDTH_ABS_MM, _WIDTH_REL * max(prev_width, 0.0))
    if delta >= limit:
        return STATUS_DEVELOPING
    if -delta >= limit:
        return STATUS_CONVERGING
    return STATUS_STABLE


def _batch_summary(batch: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": batch["id"],
        "timestamp": batch["timestamp"],
        "filename": batch.get("filename") or "",
        "source": batch.get("source") or "",
        "category": batch.get("category") or "",
        "severity_score": batch.get("severity_score"),
        "defect_count": batch.get("defect_count", 0),
        "max_width_mm": batch.get("max_width_mm"),
        "new_count": batch.get("new_count", 0),
        "developing_count": batch.get("developing_count", 0),
        "stable_count": batch.get("stable_count", 0),
        "converging_count": batch.get("converging_count", 0),
        "closed_count": batch.get("closed_count", 0),
        "original_image": batch.get("original_image"),
        "result_image": batch.get("result_image"),
        "report_url": batch.get("report_url"),
        "summary_url": batch.get("summary_url"),
    }


class LedgerStore:
    """JSON 文件台账，写入走临时文件 + 原子替换，读写用同一把可重入锁。"""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ #
    # storage
    # ------------------------------------------------------------------ #
    def _load(self) -> Dict[str, Any]:
        if not self.path.exists():
            return _empty_ledger()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return _empty_ledger()
        if not isinstance(data, dict):
            return _empty_ledger()
        for key in ("sites", "batches", "tracks"):
            if not isinstance(data.get(key), list):
                data[key] = []
        data.setdefault("version", LEDGER_VERSION)
        return data

    def _save(self, data: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.tmp-{uuid.uuid4().hex}")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------ #
    # sites
    # ------------------------------------------------------------------ #
    def create_site(
        self, name: str, stake: str = "", project: str = "", note: str = ""
    ) -> Dict[str, Any]:
        name = (name or "").strip()
        if not name:
            raise ValueError("点位名称不能为空")
        with self._lock:
            data = self._load()
            if any(s.get("name") == name for s in data["sites"]):
                raise ValueError(f"点位「{name}」已存在")
            site = {
                "id": _uid("site"),
                "name": name,
                "stake": (stake or "").strip(),
                "project": (project or "").strip(),
                "note": (note or "").strip(),
                "created_at": _now(),
                "updated_at": _now(),
            }
            data["sites"].append(site)
            self._save(data)
        return site

    def delete_site(self, site_id: str) -> bool:
        with self._lock:
            data = self._load()
            before = len(data["sites"])
            data["sites"] = [s for s in data["sites"] if s["id"] != site_id]
            if len(data["sites"]) == before:
                return False
            data["batches"] = [b for b in data["batches"] if b.get("site_id") != site_id]
            data["tracks"] = [t for t in data["tracks"] if t.get("site_id") != site_id]
            self._save(data)
        return True

    def _site_summary(self, site: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, Any]:
        batches = [b for b in data["batches"] if b.get("site_id") == site["id"]]
        batches.sort(key=lambda b: b["timestamp"])
        tracks = [t for t in data["tracks"] if t.get("site_id") == site["id"]]
        active = [t for t in tracks if t.get("status") == TRACK_ACTIVE]
        latest = batches[-1] if batches else None
        summary = dict(site)
        summary.update(
            {
                "batch_count": len(batches),
                "track_count": len(tracks),
                "active_defects": len(active),
                "closed_defects": len(tracks) - len(active),
                "last_seen": latest["timestamp"] if latest else None,
                "latest_category": latest.get("category") if latest else None,
                "latest_score": latest.get("severity_score") if latest else None,
                "max_width_mm": latest.get("max_width_mm") if latest else None,
            }
        )
        return summary

    def list_sites(self) -> List[Dict[str, Any]]:
        with self._lock:
            data = self._load()
        sites = [self._site_summary(s, data) for s in data["sites"]]
        sites.sort(key=lambda s: (s.get("last_seen") or "", s.get("created_at") or ""), reverse=True)
        return sites

    def get_site(self, site_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            data = self._load()
        site = next((s for s in data["sites"] if s["id"] == site_id), None)
        if site is None:
            return None

        batches = [b for b in data["batches"] if b.get("site_id") == site_id]
        batches.sort(key=lambda b: b["timestamp"])
        tracks = [t for t in data["tracks"] if t.get("site_id") == site_id]
        tracks.sort(key=lambda t: t.get("last_seen") or "", reverse=True)

        trends = {
            "timestamps": [b["timestamp"] for b in batches],
            "max_width_mm": [b.get("max_width_mm") for b in batches],
            "defect_count": [b.get("defect_count", 0) for b in batches],
            "new_count": [b.get("new_count", 0) for b in batches],
            "closed_count": [b.get("closed_count", 0) for b in batches],
            "category": [b.get("category") for b in batches],
        }
        return {
            "site": self._site_summary(site, data),
            "batches": [_batch_summary(b) for b in reversed(batches)],
            "tracks": tracks,
            "trends": trends,
        }

    # ------------------------------------------------------------------ #
    # batches
    # ------------------------------------------------------------------ #
    def record_batch(
        self,
        site_id: str,
        detections: List[Dict[str, Any]],
        image_width: int,
        image_height: int,
        filename: str = "",
        source: str = "",
        original_image: Optional[str] = None,
        result_image: Optional[str] = None,
        report_url: Optional[str] = None,
        summary_url: Optional[str] = None,
        category: Optional[str] = None,
        severity_score: Optional[float] = None,
        classification_reason: Optional[str] = None,
        scene: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        记录一次检测：新建批次、更新 / 新建 / 闭合病害轨迹。

        Returns:
            ``{"batch": ..., "counts": {...}, "summary": {...}}``
        """
        items = [
            item
            for item in (summarize_detection(d, image_width, image_height) for d in detections)
            if item is not None
        ]

        with self._lock:
            data = self._load()
            site = next((s for s in data["sites"] if s["id"] == site_id), None)
            if site is None:
                raise ValueError("点位不存在")

            timestamp = _now()
            batch = {
                "id": _uid("bat"),
                "site_id": site_id,
                "timestamp": timestamp,
                "filename": filename or "",
                "source": source or "",
                "original_image": original_image,
                "result_image": result_image,
                "report_url": report_url,
                "summary_url": summary_url,
                "category": category or "",
                "severity_score": severity_score,
                "classification_reason": classification_reason or "",
                "scene": scene or "",
                "image_width": int(image_width),
                "image_height": int(image_height),
                "defect_count": len(items),
                "max_width_mm": round(max((i["max_width_mm"] for i in items), default=0.0), 2),
            }

            active_tracks = [
                t
                for t in data["tracks"]
                if t.get("site_id") == site_id and t.get("status") == TRACK_ACTIVE
            ]
            mapping = self._match(active_tracks, items)

            counts = {
                STATUS_NEW: 0,
                STATUS_DEVELOPING: 0,
                STATUS_STABLE: 0,
                STATUS_CONVERGING: 0,
                STATUS_CLOSED: 0,
            }
            matched_ids = set()

            for index, item in enumerate(items):
                track_id = mapping.get(index)
                if track_id is None:
                    track = {
                        "id": _uid("trk"),
                        "site_id": site_id,
                        "status": TRACK_ACTIVE,
                        "first_seen": timestamp,
                        "last_seen": timestamp,
                        "first_batch_id": batch["id"],
                        "last_batch_id": batch["id"],
                        "closed_at": None,
                        "observations": [],
                    }
                    status = STATUS_NEW
                    prev = None
                else:
                    track = next(t for t in active_tracks if t["id"] == track_id)
                    prev = track["observations"][-1]
                    status = _change_status(_num(prev.get("max_width_mm")), item["max_width_mm"])
                    track["last_seen"] = timestamp
                    track["last_batch_id"] = batch["id"]
                    matched_ids.add(track_id)

                observation = dict(item)
                observation.update(
                    {
                        "batch_id": batch["id"],
                        "timestamp": timestamp,
                        "status": status,
                        "delta_width_mm": round(
                            item["max_width_mm"] - _num(prev.get("max_width_mm")), 2
                        )
                        if prev
                        else None,
                        "delta_length_mm": round(
                            item["max_length_mm"] - _num(prev.get("max_length_mm")), 2
                        )
                        if prev
                        else None,
                        "delta_segments": item["segments"] - int(prev.get("segments") or 0)
                        if prev
                        else None,
                    }
                )
                track["observations"].append(observation)
                if track_id is None:
                    data["tracks"].append(track)
                counts[status] += 1

            for track in active_tracks:
                if track["id"] in matched_ids:
                    continue
                track["status"] = TRACK_CLOSED
                track["closed_at"] = timestamp
                track["closed_batch_id"] = batch["id"]
                counts[STATUS_CLOSED] += 1

            batch.update(
                {
                    "new_count": counts[STATUS_NEW],
                    "developing_count": counts[STATUS_DEVELOPING],
                    "stable_count": counts[STATUS_STABLE],
                    "converging_count": counts[STATUS_CONVERGING],
                    "closed_count": counts[STATUS_CLOSED],
                }
            )
            data["batches"].append(batch)
            site["updated_at"] = timestamp
            self._save(data)

        return {
            "batch": _batch_summary(batch),
            "counts": counts,
            "defects": len(items),
            "site_name": site["name"],
        }

    @staticmethod
    def _match(
        tracks: List[Dict[str, Any]], items: List[Dict[str, Any]]
    ) -> Dict[int, str]:
        """贪心最近匹配：先按重叠 / 距离排序，再一对一分配。"""
        pairs: List[Tuple[Tuple[int, float], int, int]] = []
        for ti, track in enumerate(tracks):
            last = track["observations"][-1] if track["observations"] else None
            if last is None:
                continue
            for ii, item in enumerate(items):
                score = _match_score(last, item)
                if score is not None:
                    pairs.append((score, ti, ii))
        pairs.sort(key=lambda p: p[0])

        used_tracks: set = set()
        used_items: set = set()
        mapping: Dict[int, str] = {}
        for _, ti, ii in pairs:
            if ti in used_tracks or ii in used_items:
                continue
            used_tracks.add(ti)
            used_items.add(ii)
            mapping[ii] = tracks[ti]["id"]
        return mapping
