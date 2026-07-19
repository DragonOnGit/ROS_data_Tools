# -*- coding: utf-8 -*-
"""Disk-backed topic storage for ROS bag imports."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd


STORE_VERSION = 4


def default_cache_root() -> Path:
    """Return a writable, per-user cache directory without requiring Qt."""
    try:
        from PyQt5.QtCore import QStandardPaths

        base = QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation)
        if base:
            return Path(base) / "ROSDataTools" / "cache"
    except Exception:
        pass
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME")
    if not base:
        base = str(Path.home() / ".cache")
    return Path(base) / "ROSDataTools" / "cache"


class TopicCsvWriter:
    """Incremental CSV writer with a fixed schema."""

    def __init__(self, path: Path, fieldnames: List[str]):
        self.path = path
        self.fieldnames = list(fieldnames)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", newline="", encoding="utf-8-sig")
        self._writer = csv.DictWriter(
            self._handle, fieldnames=self.fieldnames, extrasaction="ignore"
        )
        self._writer.writeheader()
        self.row_count = 0

    def writerow(self, row: Dict[str, Any]) -> None:
        self._writer.writerow(row)
        self.row_count += 1

    def writerows(self, rows: Iterator[Dict[str, Any]]) -> None:
        for row in rows:
            self.writerow(row)

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.flush()
            self._handle.close()


class CsvTopicStore:
    """Manage an atomic, reusable CSV cache for one bag file."""

    def __init__(self, bag_path: str, cache_root: Optional[str] = None):
        self.bag_path = Path(bag_path).expanduser().resolve()
        self.cache_root = Path(cache_root).expanduser() if cache_root else default_cache_root()
        self.fingerprint = self.compute_fingerprint(self.bag_path)
        self.cache_dir = self.cache_root / self.fingerprint
        self.manifest_path = self.cache_dir / "manifest.json"
        self.manifest: Dict[str, Any] = {}
        self._work_dir: Optional[Path] = None
        self._writers: Dict[str, TopicCsvWriter] = {}

    @staticmethod
    def compute_fingerprint(path: Path) -> str:
        stat = path.stat()
        identity = json.dumps(
            {
                "path": str(path).lower() if os.name == "nt" else str(path),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "store_version": STORE_VERSION,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(identity).hexdigest()[:20]

    @staticmethod
    def safe_topic_name(topic: str) -> str:
        slug = "_".join(part for part in topic.strip("/").split("/") if part)
        slug = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in slug)
        slug = slug[:80] or "root"
        suffix = hashlib.sha1(topic.encode("utf-8")).hexdigest()[:8]
        return f"{slug}_{suffix}.csv"

    def is_valid(self) -> bool:
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            valid = (
                data.get("store_version") == STORE_VERSION
                and data.get("fingerprint") == self.fingerprint
                and data.get("complete") is True
            )
            if valid:
                for entry in data.get("topics", {}).values():
                    if not (self.cache_dir / entry["raw_csv"]).is_file():
                        return False
                self.manifest = data
            return valid
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def load(self) -> Dict[str, Any]:
        if not self.is_valid():
            raise ValueError("CSV cache is missing, incomplete, or stale")
        return self.manifest

    def begin(self, backend: str) -> None:
        self.cache_root.mkdir(parents=True, exist_ok=True)
        work = tempfile.mkdtemp(prefix=f".{self.fingerprint}-", dir=str(self.cache_root))
        self._work_dir = Path(work)
        self._writers.clear()
        self.manifest = {
            "store_version": STORE_VERSION,
            "fingerprint": self.fingerprint,
            "bag_path": str(self.bag_path),
            "backend": backend,
            "complete": False,
            "topics": {},
        }

    def open_topic(
        self, topic: str, msg_type: str, schema: str, fieldnames: List[str]
    ) -> TopicCsvWriter:
        if self._work_dir is None:
            raise RuntimeError("begin() must be called before opening topics")
        if topic in self._writers:
            return self._writers[topic]
        filename = self.safe_topic_name(topic)
        writer = TopicCsvWriter(self._work_dir / "topics" / filename, fieldnames)
        self._writers[topic] = writer
        self.manifest["topics"][topic] = {
            "msg_type": msg_type,
            "schema": schema,
            "raw_csv": str(Path("topics") / filename),
            "transformed_csv": None,
            "message_count": 0,
            "csv_row_count": 0,
            "start_time": None,
            "end_time": None,
            "frame_ids": [],
        }
        return writer

    def record_message(self, topic: str, timestamp: float, frame_id: str = "") -> None:
        entry = self.manifest["topics"][topic]
        entry["message_count"] += 1
        entry["start_time"] = (
            timestamp if entry["start_time"] is None else min(entry["start_time"], timestamp)
        )
        entry["end_time"] = (
            timestamp if entry["end_time"] is None else max(entry["end_time"], timestamp)
        )
        if frame_id and frame_id not in entry["frame_ids"]:
            entry["frame_ids"].append(frame_id)

    def finalize(self) -> Path:
        if self._work_dir is None:
            raise RuntimeError("No import is in progress")
        for topic, writer in self._writers.items():
            writer.close()
            self.manifest["topics"][topic]["csv_row_count"] = writer.row_count

        summary_fields = [
            "topic", "msg_type", "schema", "message_count", "csv_row_count",
            "start_time", "end_time", "duration", "frame_ids", "raw_csv",
        ]
        with (self._work_dir / "topics_summary.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=summary_fields)
            writer.writeheader()
            for topic, entry in sorted(self.manifest["topics"].items()):
                start = entry["start_time"] or 0.0
                end = entry["end_time"] or start
                writer.writerow(
                    {
                        "topic": topic,
                        **{key: entry.get(key) for key in summary_fields if key != "topic"},
                        "duration": end - start,
                        "frame_ids": json.dumps(entry["frame_ids"], ensure_ascii=False),
                    }
                )

        self.manifest["complete"] = True
        (self._work_dir / "manifest.json").write_text(
            json.dumps(self.manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
        self._work_dir.replace(self.cache_dir)
        self._work_dir = None
        self.manifest_path = self.cache_dir / "manifest.json"
        return self.cache_dir

    def abort(self) -> None:
        for writer in self._writers.values():
            writer.close()
        self._writers.clear()
        if self._work_dir and self._work_dir.exists():
            shutil.rmtree(self._work_dir, ignore_errors=True)
        self._work_dir = None

    def topic_path(self, topic: str, variant: str = "raw") -> Path:
        if not self.manifest:
            self.load()
        entry = self.manifest["topics"][topic]
        key = "transformed_csv" if variant == "transformed" else "raw_csv"
        relative = entry.get(key)
        if not relative:
            raise FileNotFoundError(f"No {variant} CSV exists for topic {topic}")
        return self.cache_dir / relative

    def iter_topic_chunks(
        self, topic: str, variant: str = "raw", chunk_size: int = 50000,
        usecols: Optional[List[str]] = None,
    ) -> Iterator[pd.DataFrame]:
        path = self.topic_path(topic, variant)
        yield from pd.read_csv(path, chunksize=max(1, int(chunk_size)), usecols=usecols)

    def register_transformed(
        self, topic: str, csv_path: Path, metadata: Dict[str, Any]
    ) -> Path:
        if not self.manifest:
            self.load()
        target_dir = self.cache_dir / "transformed"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / self.safe_topic_name(topic)
        os.replace(str(csv_path), str(target))
        entry = self.manifest["topics"][topic]
        entry["transformed_csv"] = str(target.relative_to(self.cache_dir))
        entry["transform"] = metadata
        manifest_temp = self.manifest_path.with_suffix(".json.tmp")
        manifest_temp.write_text(
            json.dumps(self.manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(manifest_temp), str(self.manifest_path))
        return target

    def clear(self) -> None:
        self.abort()
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
        self.manifest = {}
