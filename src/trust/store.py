"""
可信性记录落盘与复核动作存证（交底书 S5 / 3.3(3)）。

- 每次可信性评估落盘为单条 JSON：records/<record_id>.json
- 追加一条索引记录到 index.ndjson，便于批量标定脚本读取
- 复核动作追加到 reviews.ndjson，并把更新后的证据链写回原记录
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .evidence import EvidenceChain


class EvidenceStore:
    def __init__(self, root: str = "logs/trust_records"):
        self.root = Path(root)
        self.records_dir = self.root / "records"
        self.records_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.ndjson"
        self.review_path = self.root / "reviews.ndjson"

    @staticmethod
    def _dump_line(path: Path, payload: Dict[str, Any]) -> None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def save(self, evaluation: Dict[str, Any]) -> str:
        """保存一次评估结果，返回 record_id。"""
        rid = str(evaluation.get("record_id") or "").strip()
        if not rid:
            raise ValueError("评估结果缺少 record_id")
        record_path = self.records_dir / f"{rid}.json"
        with open(record_path, "w", encoding="utf-8") as f:
            json.dump(evaluation, f, ensure_ascii=False, indent=2, default=str)
            f.flush()
            os.fsync(f.fileno())
        self._dump_line(self.index_path, self._index_entry(evaluation))
        return rid

    def load(self, record_id: str) -> Dict[str, Any]:
        path = self.records_dir / f"{record_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"证据记录不存在: {record_id}")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def apply_review(
        self,
        record_id: str,
        statement_index: int,
        action: str,
        reviewer: str = "",
        new_statement: Optional[str] = None,
    ) -> Dict[str, Any]:
        """在已落盘记录上执行复核动作，更新证据链并追加复核日志。"""
        evaluation = self.load(record_id)
        chain = EvidenceChain.from_dict(evaluation.get("evidence_chain") or {})
        action_record = chain.add_review_action(
            statement_index, action, reviewer=reviewer, new_statement=new_statement
        )
        verified = chain.verify_integrity()
        evaluation["evidence_chain"] = chain.to_dict()
        evaluation["last_review"] = {
            "action": action, "reviewer": reviewer,
            "timestamp": action_record["timestamp"],
            "statement_index": statement_index,
            "chain_verified": verified,
        }
        with open(self.records_dir / f"{record_id}.json", "w", encoding="utf-8") as f:
            json.dump(evaluation, f, ensure_ascii=False, indent=2, default=str)
            f.flush()
            os.fsync(f.fileno())
        self._dump_line(self.review_path, {
            "record_id": record_id,
            "action": action,
            "reviewer": reviewer,
            "statement_index": statement_index,
            "before": action_record.get("before"),
            "after": action_record.get("after"),
            "timestamp": action_record["timestamp"],
            "chain_hash": action_record["chain_hash"],
            "chain_verified": verified,
        })
        return {
            "record_id": record_id,
            "review": action_record,
            "chain": chain.to_dict(),
            "verified": verified,
        }

    def list_records(self) -> List[Dict[str, Any]]:
        if not self.index_path.exists():
            return []
        out: List[Dict[str, Any]] = []
        with open(self.index_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return out

    @staticmethod
    def _index_entry(ev: Dict[str, Any]) -> Dict[str, Any]:
        trust = ev.get("trust") or {}
        route = ev.get("route") or {}
        dev = ev.get("deviation") or {}
        return {
            "record_id": ev.get("record_id"),
            "image_md5": ev.get("image_md5"),
            "image_path": ev.get("image_path"),
            "T": trust.get("T"),
            "c1": trust.get("c1"),
            "c2": trust.get("c2"),
            "c2_available": trust.get("c2_available"),
            "cost_level": ev.get("cost_level"),
            "disposition": route.get("disposition"),
            "n1": dev.get("n1"),
            "n2": dev.get("n2"),
            "n3": dev.get("n3"),
            "n4": dev.get("n4"),
            "delta": dev.get("delta"),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
