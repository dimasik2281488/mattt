"""Undo history based on full graph snapshots (cheap for <= 50 vertices)."""
from __future__ import annotations

from collections import deque

from model.graph import Graph


class History:
    def __init__(self, limit: int = 200):
        self._stack: deque[dict] = deque(maxlen=limit)

    @property
    def can_undo(self) -> bool:
        return bool(self._stack)

    def push(self, graph: Graph) -> None:
        """Remember the current state (call BEFORE changing the graph)."""
        self._stack.append(graph.to_dict())

    def push_snapshot(self, snapshot: dict) -> None:
        self._stack.append(snapshot)

    def undo(self, graph: Graph) -> bool:
        if not self._stack:
            return False
        graph.restore(self._stack.pop())
        return True

    def clear(self) -> None:
        self._stack.clear()
