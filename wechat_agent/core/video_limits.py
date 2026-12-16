"""Live limits for automatic link cards, shared by the console and worker."""
import json
import sqlite3
import time
from dataclasses import asdict, dataclass

from wechat_agent.config import AgentConfig

_KEY = "settings:link_video_limits"
_RANGES = {
    "max_video_mb": (0, 200),
    "video_target_mb": (0, 100),
    "video_send_max_mb": (1, 200),
    "video_max_duration_s": (0, 3600),
    "bilibili_video_max_duration_s": (0, 1800),
}


@dataclass(frozen=True)
class VideoLimits:
    max_video_mb: int
    video_target_mb: int
    video_send_max_mb: int
    video_max_duration_s: int
    bilibili_video_max_duration_s: int

    @classmethod
    def parse(cls, values):
        if not isinstance(values, dict) or values.keys() != _RANGES.keys():
            raise ValueError("请提交完整的视频设置")
        for key, (low, high) in _RANGES.items():
            if type(values[key]) is not int or not low <= values[key] <= high:
                raise ValueError("视频设置超出范围，请检查时长和大小")
        return cls(**values)


def read_video_limits(conn: sqlite3.Connection, cfg: AgentConfig) -> tuple[VideoLimits, bool]:
    row = conn.execute("SELECT value FROM kv_state WHERE key=?", (_KEY,)).fetchone()
    if row:
        try:
            return VideoLimits.parse(json.loads(row[0])), True
        except (TypeError, ValueError):
            pass  # A corrupt override must not disable link summaries.
    return VideoLimits(**{key: getattr(cfg, key) for key in _RANGES}), False


def video_settings(conn: sqlite3.Connection, cfg: AgentConfig, args: dict) -> dict:
    """Read, replace or reset a complete snapshot inside the caller's transaction."""
    if not isinstance(args, dict):
        raise ValueError("无效的视频设置")
    if args.keys() == {"limits"}:
        limits = VideoLimits.parse(args["limits"])
        conn.execute(
            "INSERT INTO kv_state(key,value,updated_at) VALUES(?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at",
            (_KEY, json.dumps(asdict(limits)), time.time()),
        )
    elif args.keys() == {"reset"} and args["reset"] is True:
        conn.execute("DELETE FROM kv_state WHERE key=?", (_KEY,))
    elif args:
        raise ValueError("无效的视频设置")
    current, overridden = read_video_limits(conn, cfg)
    return {"limits": asdict(current), "overridden": overridden}
