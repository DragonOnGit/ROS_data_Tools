"""JSON settings with a one-time migration from the v4 Qt settings."""

from __future__ import annotations

import configparser
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable


SETTING_DEFAULTS: Dict[str, Any] = {
    "cache_dir": "",
    "show_all": True,
    "show_actual": True,
    "show_expected": True,
    "show_current_position": True,
    "show_local_grid": True,
    "reference_source": "topic",
    "reference_topic": "",
    "reference_xml_path": "",
    "reference_time_offset": 0.0,
    "pose_show_reference_curve": True,
    "theme": "system",
    "language": "zh-CN",
}

MIGRATED_KEYS = tuple(SETTING_DEFAULTS)


def app_config_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("APPDATA") or os.environ.get("LOCALAPPDATA")
        return Path(base) / "ROSDataTools" if base else Path.home() / "AppData/Roaming/ROSDataTools"
    base = os.environ.get("XDG_CONFIG_HOME")
    return Path(base) / "ROSDataTools" if base else Path.home() / ".config/ROSDataTools"


class SettingsStore:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else app_config_dir() / "settings.json"
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.path = Path(tempfile.gettempdir()) / "ROSDataTools" / "settings.json"
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: Dict[str, Any] = dict(SETTING_DEFAULTS)
        self.migrated = False
        self.load()

    def load(self) -> Dict[str, Any]:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                self.data.update({key: value[key] for key in SETTING_DEFAULTS if key in value})
                return self.data
        except (OSError, ValueError, TypeError):
            pass
        migrated = self._read_legacy()
        if migrated:
            self.data.update(migrated)
            self.migrated = True
            self.save()
        return self.data

    def save(self) -> None:
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, self.path)

    def update(self, values: Dict[str, Any]) -> Dict[str, Any]:
        for key in SETTING_DEFAULTS:
            if key in values:
                self.data[key] = values[key]
        self.save()
        return dict(self.data)

    def _read_legacy(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        if os.name == "nt":
            try:
                import winreg

                for path in (
                    r"Software\ROSDataTools\ROSDataTools",
                    r"Software\ROSBagAnalyzer\TrajectorySettings",
                ):
                    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path) as key:
                        for name in MIGRATED_KEYS:
                            try:
                                result[name] = winreg.QueryValueEx(key, name)[0]
                            except OSError:
                                pass
            except (ImportError, OSError):
                pass
        else:
            config_root = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
            for path in (
                config_root / "ROSDataTools/ROSDataTools.conf",
                config_root / "ROSBagAnalyzer/TrajectorySettings.conf",
            ):
                result.update(self._read_ini(path))
        for key in ("show_all", "show_actual", "show_expected", "show_current_position",
                    "show_local_grid", "pose_show_reference_curve"):
            if key in result and isinstance(result[key], str):
                result[key] = result[key].lower() in {"1", "true", "yes", "on"}
        if "reference_time_offset" in result:
            try:
                result["reference_time_offset"] = float(result["reference_time_offset"])
            except (TypeError, ValueError):
                result.pop("reference_time_offset", None)
        return result

    @staticmethod
    def _read_ini(path: Path) -> Dict[str, Any]:
        if not path.is_file():
            return {}
        parser = configparser.ConfigParser()
        try:
            parser.read(path, encoding="utf-8")
        except (OSError, configparser.Error):
            return {}
        result: Dict[str, Any] = {}
        for section in parser.sections():
            for key, value in parser.items(section):
                if key in SETTING_DEFAULTS:
                    result[key] = value
        return result
