"""Tests for the graph model: degrees, handshake lemma, matrices, deletion."""
import random

import pytest

from model import (
    MAX_VERTICES,
    Graph,
    GraphLimitError,
    History,
    InvalidDataError,
    InvalidEdgeError,
    matrix_to_csv,
)


def build(edges, n, directed=False, allow_loops_multi=False) -> Graph:
    g = Graph(directed=directed, allow_loops_multi=allow_loops_multi)
    for i in range(n):
        g.add_vertex(10.0 * i, 5.0 * i)
    for u, v in edges:
        g.add_edge(u, v)
    return g


def g1() -> Graph:
    """Acceptance graph G1 from the specification."""
    return build([(1, 2), (1, 3), (2, 3), (3, 4), (4, 5)], 5)


def digraph() -> Graph:
    """Acceptance digraph: 1->2, 2->3, 3->1, 3->4, 4->2."""
    return build([(1, 2), (2, 3), (3, 1), (3, 4), (4, 2)], 4, directed=True)


# ---------------------------------------------------------- acceptance: G1
def test_g1_counts_and_degrees():
    g = g1()
    assert (g.n, g.m) == (5, 5)
    assert g.degrees() == {1: 2, 2: 2, 3: 3, 4: 2, 5: 1}


def test_g1_lemma_and_odd_vertices():
    report = g1().lemma_report()
    assert report.sum_deg == 10 == 2 * report.m
    assert report.holds
    assert report.odd_vertices == (3, 5)
    assert report.odd_count_is_even


def test_g1_adjacency_matrix_symmetric():
    a = g1().adjacency_matrix()
    assert a == [
        [0, 1, 1, 0, 0],
        [1, 0, 1, 0, 0],
        [1, 1, 0, 1, 0],
        [0, 0, 1, 0, 1],
        [0, 0, 0, 1, 0],
    ]
    assert all(a[i][j] == a[j][i] for i in range(5) for j in range(5))


def test_g1_incidence_matrix_two_ones_per_column():
    g = g1()
    b = g.incidence_matrix()
    assert len(b) == 5 and all(len(row) == 5 for row in b)
    for k in range(g.m):
        column = [row[k] for row in b]
        assert sorted(column) == [0, 0, 0, 1, 1]
    # e1 = {1,2}, e5 = {4,5}
    assert [row[0] for row in b] == [1, 1, 0, 0, 0]
    assert [row[4] for row in b] == [0, 0, 0, 1, 1]
    assert g.edge_labels() == ["e1", "e2", "e3", "e4", "e5"]


# ------------------------------------------------------ acceptance: digraph
def test_digraph_degrees_and_lemma():
    g = digraph()
    assert g.out_degrees() == {1: 1, 2: 1, 3: 2, 4: 1}
    assert g.in_degrees() == {1: 1, 2: 2, 3: 1, 4: 1}
    report = g.lemma_report()
    assert report.sum_out == report.sum_in == report.m == 5
    assert report.holds


def test_digraph_adjacency_matrix():
    assert digraph().adjacency_matrix() == [
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [1, 0, 0, 1],
        [0, 1, 0, 0],
    ]


def test_digraph_incidence_one_plus_one_minus_per_column():
    g = digraph()
    b = g.incidence_matrix()
    for k in range(g.m):
        column = [row[k] for row in b]
        assert column.count(1) == 1 and column.count(-1) == 1
        assert sum(column) == 0
    # arc 1 -> 2 is column e1: +1 at vertex 1, -1 at vertex 2
    assert [row[0] for row in b] == [1, -1, 0, 0]


# ------------------------------------------------------------ vertex removal
def test_remove_vertex_undirected_recomputes_everything():
    g = g1()
    removed = g.remove_vertex(3)
    assert removed == 3  # edges 13, 23, 34 disappear
    assert (g.n, g.m) == (4, 2)
    assert g.vertex_ids() == [1, 2, 4, 5]
    assert g.degrees() == {1: 1, 2: 1, 4: 1, 5: 1}
    report = g.lemma_report()
    assert report.sum_deg == 4 == 2 * g.m and report.holds
    assert report.odd_vertices == (1, 2, 4, 5)
    assert g.adjacency_matrix() == [
        [0, 1, 0, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
    ]
    b = g.incidence_matrix()
    assert len(b) == 4 and all(len(row) == 2 for row in b)
    assert g.edge_labels() == ["e1", "e2"]  # labels renumbered with columns
    assert b == [[1, 0], [1, 0], [0, 1], [0, 1]]


def test_remove_vertex_directed():
    g = digraph()
    assert g.remove_vertex(3) == 3  # 2->3, 3->1, 3->4
    assert (g.n, g.m) == (3, 2)
    report = g.lemma_report()
    assert report.sum_out == report.sum_in == 2 and report.holds
    assert g.adjacency_matrix() == [[0, 1, 0], [0, 0, 0], [0, 1, 0]]


def test_vertex_number_is_smallest_free():
    g = g1()
    g.remove_vertex(3)
    assert g.add_vertex() == 3
    assert g.add_vertex() == 6


def test_remove_edge_and_unknown_objects():
    g = g1()
    first = g.edges[0]
    g.remove_edge(first.id)
    assert g.m == 4 and not g.has_edge(first.id)
    with pytest.raises(InvalidDataError):
        g.remove_edge(first.id)
    with pytest.raises(InvalidDataError):
        g.remove_vertex(99)


# --------------------------------------------------------- simple-graph rules
def test_simple_graph_rejects_loops_and_multi_edges():
    g = build([(1, 2)], 3)
    with pytest.raises(InvalidEdgeError):
        g.add_edge(1, 1)
    with pytest.raises(InvalidEdgeError):
        g.add_edge(1, 2)
    with pytest.raises(InvalidEdgeError):
        g.add_edge(2, 1)  # same undirected edge
    assert g.m == 1


def test_simple_digraph_allows_opposite_arcs_only():
    g = build([(1, 2)], 2, directed=True)
    g.add_edge(2, 1)
    with pytest.raises(InvalidEdgeError):
        g.add_edge(1, 2)
    assert g.m == 2


def test_loop_gives_degree_two_and_lemma_holds():
    g = build([(1, 1), (1, 2)], 2, allow_loops_multi=True)
    assert g.degrees() == {1: 3, 2: 1}
    assert g.adjacency_matrix() == [[2, 1], [1, 0]]
    assert g.incidence_matrix() == [[2, 1], [0, 1]]
    assert g.lemma_report().holds


def test_multi_edges_counted():
    g = build([(1, 2), (1, 2), (2, 1)], 2, allow_loops_multi=True)
    assert g.degrees() == {1: 3, 2: 3}
    assert g.adjacency_matrix() == [[0, 3], [3, 0]]
    assert g.lemma_report().holds


def test_directed_loop_counts_in_and_out():
    g = build([(1, 1), (1, 2)], 2, directed=True, allow_loops_multi=True)
    assert g.out_degrees() == {1: 2, 2: 0}
    assert g.in_degrees() == {1: 1, 2: 1}
    assert g.lemma_report().holds
    assert g.adjacency_matrix() == [[1, 1], [0, 0]]


# ----------------------------------------------------------- mode switching
def test_switching_type_keeps_vertices_and_edges():
    g = g1()
    assert g.set_directed(True) == 0
    assert g.directed and (g.n, g.m) == (5, 5)
    assert g.set_directed(False) == 0
    assert (g.n, g.m) == (5, 5)


def test_switch_to_undirected_merges_opposite_arcs_in_simple_graph():
    g = build([(1, 2), (2, 1), (2, 3)], 3, directed=True)
    assert g.preview_conflicts(directed=False) == 1
    assert g.m == 3  # preview does not change anything
    assert g.set_directed(False) == 1
    assert g.m == 2


def test_disabling_loops_and_multi_drops_offenders():
    g = build([(1, 1), (1, 2), (1, 2)], 2, allow_loops_multi=True)
    assert g.preview_conflicts(allow_loops_multi=False) == 2
    assert g.set_allow_loops_multi(False) == 2
    assert g.m == 1


# ------------------------------------------------------------------- limits
def test_vertex_limit():
    g = Graph()
    for _ in range(MAX_VERTICES):
        g.add_vertex()
    with pytest.raises(GraphLimitError):
        g.add_vertex()
    assert g.n == MAX_VERTICES


# ------------------------------------------------- property: lemma always holds
@pytest.mark.parametrize("directed", [False, True])
def test_lemma_holds_for_random_graphs(directed):
    rng = random.Random(2026)
    for _ in range(50):
        n = rng.randint(1, 12)
        g = build([], n, directed=directed, allow_loops_multi=True)
        for _ in range(rng.randint(0, 30)):
            g.add_edge(rng.randint(1, n), rng.randint(1, n))
        report = g.lemma_report()
        assert report.holds
        if not directed:
            assert report.odd_count_is_even


# ----------------------------------------------- serialization, history, misc
def test_json_roundtrip(tmp_path):
    g = build([(1, 2), (2, 3)], 3, directed=True, allow_loops_multi=True)
    g.add_edge(3, 3)
    path = tmp_path / "graph.json"
    g.save(path)
    loaded = Graph.load(path)
    assert loaded.to_dict() == g.to_dict()
    assert loaded.adjacency_matrix() == g.adjacency_matrix()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"directed": False, "allow_loops_multi": False, "vertices": [], "edges": [{"u": 1, "v": 2}]},
        {"directed": False, "allow_loops_multi": False,
         "vertices": [{"id": 1, "x": 0, "y": 0}, {"id": 1, "x": 1, "y": 1}], "edges": []},
        [],
    ],
)
def test_invalid_data_rejected(payload):
    with pytest.raises(InvalidDataError):
        Graph.from_dict(payload)


def test_load_rejects_non_json(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(InvalidDataError):
        Graph.load(path)
    with pytest.raises(InvalidDataError):
        Graph.load(tmp_path / "missing.json")


def test_history_undo_restores_state_and_mode():
    g = g1()
    history = History()
    history.push(g)
    g.remove_vertex(3)
    history.push(g)
    g.set_directed(True)
    assert history.undo(g) and not g.directed and (g.n, g.m) == (4, 2)
    assert history.undo(g) and (g.n, g.m) == (5, 5)
    assert g.degrees() == {1: 2, 2: 2, 3: 3, 4: 2, 5: 1}
    assert not history.undo(g)


def test_circular_layout_inside_area():
    g = build([], 8)
    g.apply_circular_layout(600, 400)
    points = {(round(v.x, 3), round(v.y, 3)) for v in g.vertices}
    assert len(points) == 8
    assert all(0 <= x <= 600 and 0 <= y <= 400 for x, y in points)


def test_clear_keeps_mode():
    g = digraph()
    g.clear()
    assert (g.n, g.m) == (0, 0) and g.directed
    assert g.adjacency_matrix() == [] and g.incidence_matrix() == []
    assert g.lemma_report().holds


def test_matrix_to_csv():
    text = matrix_to_csv([[0, 1], [1, 0]], ["1", "2"], ["1", "2"])
    assert text == ",1,2\n1,0,1\n2,1,0\n"
