"""Graph model: vertices, edges, degrees, handshake lemma, matrices.

This module contains no GUI code, so it can be tested in isolation.

Conventions
-----------
* Vertex ids are positive integers. A new vertex gets the smallest free id.
* Edges have a stable internal ``id`` (used by the UI for selection) and a
  display label ``e1, e2, ...`` that is simply the edge's position in the
  edge list. Labels therefore always match the columns of the incidence
  matrix.
* Undirected graph: a loop adds 2 to the degree of its vertex.
* Directed graph: a loop adds 1 to deg+ and 1 to deg- of its vertex.
* Adjacency matrix: ``a[i][j]`` is the number of edges i->j (directed) or
  between i and j (undirected). In an undirected graph a loop contributes 2
  to the diagonal, so every row sum equals the vertex degree.
* Incidence matrix: undirected -> 1 for each endpoint (a loop gives 2);
  directed -> +1 at the tail, -1 at the head (a loop column is all zeros).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

MAX_VERTICES = 50
FORMAT_VERSION = 1


class GraphError(Exception):
    """Base class for errors whose message can be shown to the user."""


class GraphLimitError(GraphError):
    """Raised when the vertex limit is exceeded."""


class InvalidEdgeError(GraphError):
    """Raised when an edge/arc cannot be added."""


class InvalidDataError(GraphError):
    """Raised when a vertex id or a saved file is invalid."""


@dataclass
class Vertex:
    id: int
    x: float = 0.0
    y: float = 0.0


@dataclass
class Edge:
    id: int
    u: int  # tail (first selected vertex) for directed graphs
    v: int  # head

    @property
    def is_loop(self) -> bool:
        return self.u == self.v


@dataclass(frozen=True)
class LemmaReport:
    """Result of the handshake-lemma check."""

    directed: bool
    n: int
    m: int
    sum_deg: int = 0  # undirected: sum of degrees
    sum_out: int = 0  # directed: sum of out-degrees
    sum_in: int = 0  # directed: sum of in-degrees
    odd_vertices: tuple[int, ...] = ()  # undirected only

    @property
    def holds(self) -> bool:
        if self.directed:
            return self.sum_out == self.m and self.sum_in == self.m
        return self.sum_deg == 2 * self.m

    @property
    def odd_count_is_even(self) -> bool:
        return len(self.odd_vertices) % 2 == 0


class Graph:
    def __init__(self, directed: bool = False, allow_loops_multi: bool = False):
        self.directed = directed
        self.allow_loops_multi = allow_loops_multi
        self._vertices: dict[int, Vertex] = {}
        self._edges: list[Edge] = []
        self._next_edge_id = 1

    # ------------------------------------------------------------------ queries
    @property
    def n(self) -> int:
        return len(self._vertices)

    @property
    def m(self) -> int:
        return len(self._edges)

    @property
    def vertices(self) -> list[Vertex]:
        return [self._vertices[i] for i in sorted(self._vertices)]

    @property
    def edges(self) -> list[Edge]:
        return list(self._edges)

    def vertex_ids(self) -> list[int]:
        return sorted(self._vertices)

    def has_vertex(self, vid: int) -> bool:
        return vid in self._vertices

    def vertex(self, vid: int) -> Vertex:
        self._require_vertex(vid)
        return self._vertices[vid]

    def has_edge(self, eid: int) -> bool:
        return any(e.id == eid for e in self._edges)

    def edge_label(self, eid: int) -> str:
        for index, edge in enumerate(self._edges, start=1):
            if edge.id == eid:
                return f"e{index}"
        raise InvalidDataError("Такого ребра нет.")

    def edge_labels(self) -> list[str]:
        return [f"e{i}" for i in range(1, self.m + 1)]

    def find_edges(self, u: int, v: int) -> list[Edge]:
        """Edges u->v (directed) or between u and v (undirected)."""
        key = self._key(u, v, self.directed)
        return [e for e in self._edges if self._key(e.u, e.v, self.directed) == key]

    @staticmethod
    def _key(u: int, v: int, directed: bool) -> tuple[int, int]:
        return (u, v) if directed else (min(u, v), max(u, v))

    def _require_vertex(self, vid: int) -> None:
        if vid not in self._vertices:
            raise InvalidDataError(f"Вершины {vid} нет в графе.")

    # --------------------------------------------------------------- mutations
    def add_vertex(self, x: float = 0.0, y: float = 0.0, vid: int | None = None) -> int:
        if self.n >= MAX_VERTICES:
            raise GraphLimitError(
                f"Достигнут предел: в графе не может быть больше {MAX_VERTICES} вершин."
            )
        if vid is None:
            vid = 1
            while vid in self._vertices:
                vid += 1
        elif vid < 1 or vid in self._vertices:
            raise InvalidDataError(f"Недопустимый номер вершины: {vid}.")
        self._vertices[vid] = Vertex(vid, float(x), float(y))
        return vid

    def remove_vertex(self, vid: int) -> int:
        """Remove a vertex with all incident edges. Returns removed edge count."""
        self._require_vertex(vid)
        before = len(self._edges)
        self._edges = [e for e in self._edges if vid not in (e.u, e.v)]
        del self._vertices[vid]
        return before - len(self._edges)

    def add_edge(self, u: int, v: int) -> Edge:
        self._require_vertex(u)
        self._require_vertex(v)
        if not self.allow_loops_multi:
            if u == v:
                raise InvalidEdgeError(
                    "Петли выключены. Включите «Петли и кратные рёбра», чтобы их добавлять."
                )
            if self.find_edges(u, v):
                raise InvalidEdgeError(
                    "Такое ребро уже есть. Включите «Петли и кратные рёбра» для кратных рёбер."
                )
        edge = Edge(self._next_edge_id, u, v)
        self._next_edge_id += 1
        self._edges.append(edge)
        return edge

    def remove_edge(self, eid: int) -> None:
        for index, edge in enumerate(self._edges):
            if edge.id == eid:
                del self._edges[index]
                return
        raise InvalidDataError("Такого ребра нет.")

    def set_position(self, vid: int, x: float, y: float) -> None:
        vertex = self.vertex(vid)
        vertex.x, vertex.y = float(x), float(y)

    def clear(self) -> None:
        self._vertices.clear()
        self._edges.clear()

    # -------------------------------------------------- type / simplicity switch
    def _conflicting_edge_ids(self, directed: bool, allow_loops_multi: bool) -> list[int]:
        """Edges that would violate the simple-graph rules in the given mode."""
        if allow_loops_multi:
            return []
        seen: set[tuple[int, int]] = set()
        bad: list[int] = []
        for e in self._edges:
            key = self._key(e.u, e.v, directed)
            if e.is_loop or key in seen:
                bad.append(e.id)
            else:
                seen.add(key)
        return bad

    def preview_conflicts(
        self, directed: bool | None = None, allow_loops_multi: bool | None = None
    ) -> int:
        """How many edges would be dropped by switching to the given mode."""
        d = self.directed if directed is None else directed
        a = self.allow_loops_multi if allow_loops_multi is None else allow_loops_multi
        return len(self._conflicting_edge_ids(d, a))

    def _apply_mode(self, directed: bool, allow_loops_multi: bool) -> int:
        bad = set(self._conflicting_edge_ids(directed, allow_loops_multi))
        self._edges = [e for e in self._edges if e.id not in bad]
        self.directed = directed
        self.allow_loops_multi = allow_loops_multi
        return len(bad)

    def set_directed(self, directed: bool) -> int:
        """Switch graph type, keeping vertices and edges.

        Returns the number of edges dropped (only possible when switching to an
        undirected simple graph where 1->2 and 2->1 collapse into one edge).
        """
        return self._apply_mode(directed, self.allow_loops_multi)

    def set_allow_loops_multi(self, allow: bool) -> int:
        """Enable/disable loops and multi-edges. Returns number of dropped edges."""
        return self._apply_mode(self.directed, allow)

    # ----------------------------------------------------------------- degrees
    def degrees(self) -> dict[int, int]:
        """Undirected: deg(v), a loop counts twice. Directed: deg+ + deg-."""
        deg = {v: 0 for v in self._vertices}
        for e in self._edges:
            deg[e.u] += 1
            deg[e.v] += 1
        return deg

    def out_degrees(self) -> dict[int, int]:
        out = {v: 0 for v in self._vertices}
        for e in self._edges:
            out[e.u] += 1
        return out

    def in_degrees(self) -> dict[int, int]:
        inn = {v: 0 for v in self._vertices}
        for e in self._edges:
            inn[e.v] += 1
        return inn

    def lemma_report(self) -> LemmaReport:
        if self.directed:
            return LemmaReport(
                True,
                self.n,
                self.m,
                sum_out=sum(self.out_degrees().values()),
                sum_in=sum(self.in_degrees().values()),
            )
        deg = self.degrees()
        odd = tuple(sorted(v for v, d in deg.items() if d % 2 == 1))
        return LemmaReport(False, self.n, self.m, sum_deg=sum(deg.values()), odd_vertices=odd)

    # ---------------------------------------------------------------- matrices
    def adjacency_matrix(self) -> list[list[int]]:
        ids = self.vertex_ids()
        index = {v: i for i, v in enumerate(ids)}
        a = [[0] * len(ids) for _ in ids]
        for e in self._edges:
            i, j = index[e.u], index[e.v]
            if self.directed:
                a[i][j] += 1
            elif i == j:
                a[i][i] += 2
            else:
                a[i][j] += 1
                a[j][i] += 1
        return a

    def incidence_matrix(self) -> list[list[int]]:
        ids = self.vertex_ids()
        index = {v: i for i, v in enumerate(ids)}
        b = [[0] * self.m for _ in ids]
        for k, e in enumerate(self._edges):
            i, j = index[e.u], index[e.v]
            if self.directed:
                if i != j:
                    b[i][k] = 1
                    b[j][k] = -1
            elif i == j:
                b[i][k] = 2
            else:
                b[i][k] = 1
                b[j][k] = 1
        return b

    # ------------------------------------------------------------------ layout
    def apply_circular_layout(self, width: float, height: float) -> None:
        ids = self.vertex_ids()
        count = len(ids)
        if count == 0:
            return
        cx, cy = width / 2, height / 2
        if count == 1:
            self.set_position(ids[0], cx, cy)
            return
        radius = max(min(width, height) / 2 - 60, 10)
        for k, vid in enumerate(ids):
            angle = -math.pi / 2 + 2 * math.pi * k / count
            self.set_position(vid, cx + radius * math.cos(angle), cy + radius * math.sin(angle))

    # ----------------------------------------------------------- serialization
    def to_dict(self) -> dict:
        return {
            "version": FORMAT_VERSION,
            "directed": self.directed,
            "allow_loops_multi": self.allow_loops_multi,
            "vertices": [{"id": v.id, "x": v.x, "y": v.y} for v in self.vertices],
            "edges": [{"u": e.u, "v": e.v} for e in self._edges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Graph":
        try:
            graph = cls(bool(data["directed"]), bool(data["allow_loops_multi"]))
            for item in data["vertices"]:
                graph.add_vertex(float(item["x"]), float(item["y"]), vid=int(item["id"]))
            for item in data["edges"]:
                graph.add_edge(int(item["u"]), int(item["v"]))
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise InvalidDataError("Файл повреждён или имеет неверный формат.") from exc
        return graph

    def replace_with(self, other: "Graph") -> None:
        """Copy the full state of ``other`` into this object (keeps identity)."""
        self.directed = other.directed
        self.allow_loops_multi = other.allow_loops_multi
        self._vertices = other._vertices
        self._edges = other._edges
        self._next_edge_id = other._next_edge_id

    def restore(self, data: dict) -> None:
        self.replace_with(Graph.from_dict(data))

    def save(self, path: str | Path) -> None:
        text = json.dumps(self.to_dict(), ensure_ascii=False, indent=2)
        Path(path).write_text(text, encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Graph":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except OSError as exc:
            raise InvalidDataError(f"Не удалось прочитать файл: {exc}") from exc
        except ValueError as exc:  # includes JSONDecodeError and UnicodeDecodeError
            raise InvalidDataError("Файл не является корректным JSON.") from exc
        return cls.from_dict(data)
