"""Drawing canvas: renders the graph and handles mouse/keyboard interaction."""
from __future__ import annotations

import math
from enum import Enum, auto

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QMessageBox, QWidget

from model.graph import Graph, GraphError, GraphLimitError
from model.history import History

VERTEX_RADIUS = 20
CURVE_SAMPLES = 48  # points per edge polyline; also used for hit-testing
EDGE_HIT_DISTANCE = 6
PARALLEL_SPACING = 30  # distance between parallel edges

COLOR_BG = QColor("#ffffff")
COLOR_EDGE = QColor("#37474f")
COLOR_EDGE_SELECTED = QColor("#ef6c00")
COLOR_EDGE_HIGHLIGHT = QColor("#d81b60")
COLOR_VERTEX_FILL = QColor("#bbdefb")
COLOR_VERTEX_BORDER = QColor("#1565c0")
COLOR_VERTEX_START = QColor("#a5d6a7")
COLOR_TEXT = QColor("#102027")
COLOR_HINT = QColor("#90a4ae")


class Mode(Enum):
    VERTEX = auto()
    EDGE = auto()
    DELETE = auto()
    MOVE = auto()


def _bezier(p0: QPointF, p1: QPointF, p2: QPointF, t: float) -> QPointF:
    s = 1.0 - t
    return QPointF(
        s * s * p0.x() + 2 * s * t * p1.x() + t * t * p2.x(),
        s * s * p0.y() + 2 * s * t * p1.y() + t * t * p2.y(),
    )


def _distance_to_segment(p: QPointF, a: QPointF, b: QPointF) -> float:
    abx, aby = b.x() - a.x(), b.y() - a.y()
    length_sq = abx * abx + aby * aby
    if length_sq == 0:
        return math.hypot(p.x() - a.x(), p.y() - a.y())
    t = ((p.x() - a.x()) * abx + (p.y() - a.y()) * aby) / length_sq
    t = max(0.0, min(1.0, t))
    return math.hypot(p.x() - (a.x() + t * abx), p.y() - (a.y() + t * aby))


class Canvas(QWidget):
    graphChanged = pyqtSignal()  # emitted after every change of the model
    message = pyqtSignal(str)  # short status/error text for the status bar

    def __init__(self, graph: Graph, history: History, parent: QWidget | None = None):
        super().__init__(parent)
        self.graph = graph
        self.history = history
        self.mode = Mode.VERTEX
        self._selected: tuple[str, int] | None = None  # ("v", id) or ("e", id)
        self._edge_start: int | None = None
        self._highlight: frozenset[int] = frozenset()
        self._drag_vid: int | None = None
        self._drag_offset = QPointF()
        self._drag_snapshot: dict | None = None
        self._drag_moved = False
        self.setMinimumSize(480, 400)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # ------------------------------------------------------------- public API
    def set_mode(self, mode: Mode) -> None:
        self.mode = mode
        self._edge_start = None
        self._drag_vid = None
        self.update()

    def set_highlight(self, edge_ids) -> None:
        self._highlight = frozenset(edge_ids)
        self.update()

    def reset_interaction(self) -> None:
        self._selected = None
        self._edge_start = None
        self._highlight = frozenset()
        self._drag_vid = None
        self.update()

    def undo(self) -> None:
        if self.history.undo(self.graph):
            self.reset_interaction()
            self.graphChanged.emit()
        else:
            self.message.emit("Нечего отменять.")

    def clear_all(self) -> None:
        if self.graph.n:
            self._selected = None
            self._edge_start = None
            self._mutate(self.graph.clear)

    def auto_layout(self) -> None:
        if self.graph.n:
            self._mutate(lambda: self.graph.apply_circular_layout(self.width(), self.height()))

    def delete_selected(self) -> None:
        if self._selected is None:
            return
        kind, ident = self._selected
        self._selected = None
        if kind == "v":
            self._mutate(lambda: self.graph.remove_vertex(ident))
        else:
            self._mutate(lambda: self.graph.remove_edge(ident))

    # --------------------------------------------------------------- mutation
    def _mutate(self, action) -> bool:
        """Run a model change; record an undo snapshot only if it succeeded."""
        snapshot = self.graph.to_dict()
        try:
            action()
        except GraphLimitError as exc:
            QMessageBox.warning(self, "Graph Lab", str(exc))
            return False
        except GraphError as exc:
            self.message.emit(str(exc))
            return False
        self.history.push_snapshot(snapshot)
        self._highlight = frozenset()
        self._validate_selection()
        self.graphChanged.emit()
        self.update()
        return True

    def _validate_selection(self) -> None:
        if self._selected is None:
            return
        kind, ident = self._selected
        exists = self.graph.has_vertex(ident) if kind == "v" else self.graph.has_edge(ident)
        if not exists:
            self._selected = None

    # --------------------------------------------------------------- geometry
    def _clamp(self, x: float, y: float) -> tuple[float, float]:
        r = VERTEX_RADIUS
        return (
            min(max(x, r), max(self.width() - r, r)),
            min(max(y, r), max(self.height() - r, r)),
        )

    def _edge_groups(self) -> dict[int, tuple[int, int]]:
        """edge id -> (index inside its group of parallel edges, group size)."""
        groups: dict[frozenset, list[int]] = {}
        for e in self.graph.edges:
            groups.setdefault(frozenset((e.u, e.v)), []).append(e.id)
        info: dict[int, tuple[int, int]] = {}
        for ids in groups.values():
            for i, eid in enumerate(ids):
                info[eid] = (i, len(ids))
        return info

    def _edge_points(self, e, index: int, count: int) -> list[QPointF]:
        """Polyline of an edge, trimmed to the boundaries of its end vertices."""
        r = VERTEX_RADIUS
        vu, vv = self.graph.vertex(e.u), self.graph.vertex(e.v)
        pu, pv = QPointF(vu.x, vu.y), QPointF(vv.x, vv.y)
        if e.is_loop:
            radius = r * (0.8 + 0.4 * index)
            center = QPointF(pu.x(), pu.y() - (radius + 0.55 * r))
            raw = []
            for k in range(CURVE_SAMPLES + 1):
                angle = math.pi / 2 + 2 * math.pi * k / CURVE_SAMPLES
                raw.append(QPointF(center.x() + radius * math.cos(angle),
                                   center.y() + radius * math.sin(angle)))
        else:
            # The normal is taken relative to a canonical direction so that
            # opposite arcs 1->2 and 2->1 are curved to different sides.
            a, b = sorted((e.u, e.v))
            va, vb = self.graph.vertex(a), self.graph.vertex(b)
            dx, dy = vb.x - va.x, vb.y - va.y
            length = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / length, dx / length
            offset = (index - (count - 1) / 2) * PARALLEL_SPACING
            ctrl = QPointF((pu.x() + pv.x()) / 2 + nx * offset * 2,
                           (pu.y() + pv.y()) / 2 + ny * offset * 2)
            raw = [_bezier(pu, ctrl, pv, k / CURVE_SAMPLES) for k in range(CURVE_SAMPLES + 1)]

        def inside(p: QPointF, c: QPointF) -> bool:
            return math.hypot(p.x() - c.x(), p.y() - c.y()) < r

        start = 0
        while start < len(raw) and inside(raw[start], pu):
            start += 1
        end = len(raw) - 1
        while end >= 0 and inside(raw[end], pv):
            end -= 1
        points = raw[start:end + 1]
        return points if len(points) >= 2 else []

    def _vertex_at(self, pos: QPointF) -> int | None:
        for v in reversed(self.graph.vertices):
            if math.hypot(pos.x() - v.x, pos.y() - v.y) <= VERTEX_RADIUS + 3:
                return v.id
        return None

    def _edge_at(self, pos: QPointF) -> int | None:
        info = self._edge_groups()
        for e in reversed(self.graph.edges):
            pts = self._edge_points(e, *info[e.id])
            for a, b in zip(pts, pts[1:]):
                if _distance_to_segment(pos, a, b) <= EDGE_HIT_DISTANCE:
                    return e.id
        return None

    # ----------------------------------------------------------------- events
    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self.setFocus()
        pos = event.position()
        vid = self._vertex_at(pos)
        eid = self._edge_at(pos) if vid is None else None

        if self.mode is Mode.VERTEX:
            if vid is not None:
                self._selected = ("v", vid)
            elif eid is not None:
                self._selected = ("e", eid)
            else:
                self._selected = None
                x, y = self._clamp(pos.x(), pos.y())
                self._mutate(lambda: self.graph.add_vertex(x, y))
        elif self.mode is Mode.EDGE:
            if vid is None:
                self._edge_start = None
                self._selected = ("e", eid) if eid is not None else None
            elif self._edge_start is None:
                self._edge_start = vid
            else:
                start, self._edge_start = self._edge_start, None
                self._mutate(lambda: self.graph.add_edge(start, vid))
        elif self.mode is Mode.DELETE:
            self._selected = None
            if vid is not None:
                self._mutate(lambda: self.graph.remove_vertex(vid))
            elif eid is not None:
                self._mutate(lambda: self.graph.remove_edge(eid))
        elif self.mode is Mode.MOVE:
            if vid is not None:
                self._selected = ("v", vid)
                vertex = self.graph.vertex(vid)
                self._drag_vid = vid
                self._drag_offset = QPointF(vertex.x - pos.x(), vertex.y - pos.y())
                self._drag_snapshot = self.graph.to_dict()
                self._drag_moved = False
            else:
                self._selected = ("e", eid) if eid is not None else None
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_vid is None:
            return
        target = event.position() + self._drag_offset
        x, y = self._clamp(target.x(), target.y())
        self.graph.set_position(self._drag_vid, x, y)
        self._drag_moved = True
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_vid is not None and self._drag_moved and self._drag_snapshot is not None:
            self.history.push_snapshot(self._drag_snapshot)
            self.graphChanged.emit()
        self._drag_vid = None
        self._drag_snapshot = None
        self._drag_moved = False

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_selected()
        else:
            super().keyPressEvent(event)

    # ---------------------------------------------------------------- painting
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), COLOR_BG)
        graph = self.graph

        if graph.n == 0:
            painter.setPen(COLOR_HINT)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Режим «Вершина»: кликните по холсту, чтобы добавить вершину")
            return

        info = self._edge_groups()
        small = QFont(self.font())
        small.setPointSize(9)
        label_font = QFont(self.font())
        label_font.setPointSize(9)
        label_font.setItalic(True)

        # --- edges
        for index, e in enumerate(graph.edges, start=1):
            pts = self._edge_points(e, *info[e.id])
            if not pts:
                continue
            if e.id in self._highlight:
                color, width = COLOR_EDGE_HIGHLIGHT, 4.0
            elif self._selected == ("e", e.id):
                color, width = COLOR_EDGE_SELECTED, 3.5
            else:
                color, width = COLOR_EDGE, 2.0
            painter.setPen(QPen(color, width))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolyline(QPolygonF(pts))

            if graph.directed:
                self._draw_arrow_head(painter, pts, color)

            # label e<k> at the middle of the edge
            mid = pts[len(pts) // 2]
            painter.setFont(label_font)
            text = f"e{index}"
            rect = QRectF(0, 0, painter.fontMetrics().horizontalAdvance(text) + 6,
                          painter.fontMetrics().height() + 2)
            rect.moveCenter(mid)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 255, 255, 220))
            painter.drawRoundedRect(rect, 3, 3)
            painter.setPen(color)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

        # --- vertices
        deg = graph.degrees()
        out, inn = (graph.out_degrees(), graph.in_degrees()) if graph.directed else ({}, {})
        bold = QFont(self.font())
        bold.setBold(True)
        bold.setPointSize(11)
        for v in graph.vertices:
            border = COLOR_EDGE_SELECTED if self._selected == ("v", v.id) else COLOR_VERTEX_BORDER
            fill = COLOR_VERTEX_START if self._edge_start == v.id else COLOR_VERTEX_FILL
            painter.setPen(QPen(border, 3 if self._selected == ("v", v.id) else 2))
            painter.setBrush(fill)
            painter.drawEllipse(QPointF(v.x, v.y), VERTEX_RADIUS, VERTEX_RADIUS)
            painter.setFont(bold)
            painter.setPen(COLOR_TEXT)
            painter.drawText(QRectF(v.x - VERTEX_RADIUS, v.y - VERTEX_RADIUS,
                                    2 * VERTEX_RADIUS, 2 * VERTEX_RADIUS),
                             Qt.AlignmentFlag.AlignCenter, str(v.id))
            # degree label next to the vertex
            painter.setFont(small)
            painter.setPen(QColor("#455a64"))
            text = f"d+={out[v.id]} d-={inn[v.id]}" if graph.directed else f"d={deg[v.id]}"
            painter.drawText(QPointF(v.x + VERTEX_RADIUS * 0.6, v.y + VERTEX_RADIUS + 13), text)

    @staticmethod
    def _draw_arrow_head(painter: QPainter, pts: list[QPointF], color: QColor) -> None:
        tip = pts[-1]
        prev = pts[max(len(pts) - 4, 0)]
        dx, dy = tip.x() - prev.x(), tip.y() - prev.y()
        length = math.hypot(dx, dy)
        if length == 0:
            return
        dx, dy = dx / length, dy / length
        size, half = 12.0, 5.0
        base = QPointF(tip.x() - dx * size, tip.y() - dy * size)
        left = QPointF(base.x() - dy * half, base.y() + dx * half)
        right = QPointF(base.x() + dy * half, base.y() - dx * half)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawPolygon(QPolygonF([tip, left, right]))
