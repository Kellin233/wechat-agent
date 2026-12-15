"""Inspect local API usage without starting the agent or connecting to WeChat."""
import argparse
import sqlite3
import sys
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wechat_agent.billing import BEIJING, Billing
from wechat_agent.config import AgentConfig


class Reader:
    def __init__(self, conn):
        self.conn = conn

    @contextmanager
    def read(self):
        yield self.conn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--period", help="YYYY-MM or YYYY-MM-DD")
    parser.add_argument("--by", choices=["会话", "人设", "日期", "消息"], default="")
    args = parser.parse_args()
    cfg = AgentConfig.from_env(ROOT / ".env")
    path = ROOT / (args.db or cfg.db_path)
    if not path.is_file():
        print("尚未产生用量记录。")
        return
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='api_usage'").fetchone():
            print("该数据库尚未记录用量，历史调用无法精确补算。")
            return
        billing = Billing(Reader(conn), cfg)
        day = datetime.now(BEIJING).date().isoformat()
        for period in [args.period] if args.period else [day, day[:7]]:
            datetime.strptime(period, "%Y-%m" if len(period) == 7 else "%Y-%m-%d")
            print(billing.report(period, args.by, limit=1000000))


if __name__ == "__main__":
    main()
