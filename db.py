"""SQLite 去重資料庫操作模組。"""

from __future__ import annotations

import sqlite3
from pathlib import Path


class SentItemsDB:
    """管理已推播項目 ID 的 SQLite 資料庫。"""

    def __init__(self, db_path: str | Path = "sent_items.db") -> None:
        self.db_path = Path(db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        """建立 sent_items 資料表（若尚未存在）。"""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sent_items (
                    source TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (source, item_id)
                )
                """
            )
            conn.commit()

    def is_sent(self, source: str, item_id: str) -> bool:
        """檢查指定來源與 ID 是否已推播過。"""
        with self._connect() as conn:
            cursor = conn.execute(
                "SELECT 1 FROM sent_items WHERE source = ? AND item_id = ? LIMIT 1",
                (source, str(item_id)),
            )
            return cursor.fetchone() is not None

    def mark_as_sent(self, source: str, item_id: str) -> None:
        """將指定來源與 ID 標記為已推播。"""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO sent_items (source, item_id)
                VALUES (?, ?)
                """,
                (source, str(item_id)),
            )
            conn.commit()
