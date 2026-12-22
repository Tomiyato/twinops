"""Incident memory: resolved incidents with outcomes, retrievable by keyword overlap. Persisted as JSON."""
from __future__ import annotations

import json
import re
from pathlib import Path


class Memory:
    def __init__(self, path: str | None = None):
        self.path = Path(path) if path else None
        self.items: list[dict] = []
        if self.path and self.path.exists():
            self.items = json.loads(self.path.read_text(encoding="utf-8"))

    def add(self, item: dict):
        self.items.append(item)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.items, ensure_ascii=False, indent=1), encoding="utf-8")

    @staticmethod
    def _tok(s: str) -> set[str]:
        return set(re.findall(r"[a-z0-9_]+", s.lower()))

    def search(self, query: str, k: int = 3) -> list[dict]:
        q = self._tok(query)
        scored = [(len(q & self._tok(json.dumps(i))), i) for i in self.items]
        return [i for s, i in sorted(scored, key=lambda x: -x[0])[:k] if s > 0]
