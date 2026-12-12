import numpy as np
import pandas as pd
import pytest

from creditai_ml.graph.build import build_graph, connected_components, lookup_neighbours
from creditai_ml.graph.sage import SAGEInference, degree_vector, messages, node_inputs


def _frame():
    return pd.DataFrame({
        "SK_ID_CURR": [1, 2, 3, 4, 5],
        "DEVICE_ID": ["d1", "d1", "d2", "d3", "d1"],
        "PHONE_HASH": ["p1", "p2", "p2", "p4", "p5"],
        "ADDRESS_HASH": ["a1", "a2", "a3", "a4", "a5"],
        "CO_BORROWER_ID": [0, 0, 0, 3, 0],
    })


def test_edges_from_shared_identifiers_and_coborrowers():
    g = build_graph(_frame(), max_group_size=25)
    assert g.neighbours(0) == {1: {"device"}, 4: {"device"}}
    assert g.neighbours(2) == {1: {"phone"}, 3: {"coborrower"}}
    # stored in both directions
    assert len(g.src) == 2 * g.stats()["edges"]


def test_hub_identifiers_are_ignored():
    g = build_graph(_frame(), max_group_size=2)
    assert "device" not in {t for nb in g.neighbours(0).values() for t in nb}


def test_connected_components():
    comp = connected_components(4, np.array([0, 1]), np.array([1, 0]))
    assert comp[0] == comp[1] and comp[2] != comp[3]


def test_inductive_lookup_excludes_self_and_hubs():
    g = build_graph(_frame(), max_group_size=25)
    nb = lookup_neighbours(g, {"device": "d1", "phone": None, "address": None}, None, exclude_id=1)
    assert set(nb) == {1, 4}
    g2 = build_graph(_frame(), max_group_size=3)
    assert lookup_neighbours(g2, {"device": "d1"}, None) == {}  # 3 existing + new applicant > cap


def test_messages_only_expose_known_labels():
    x = np.ones((4, 2), dtype=np.float32)
    y = np.array([1, 0, 1, 1])
    m = messages(x, y, np.array([0, 1]))
    assert m[:, -1].tolist() == [1, 1, 0, 0]  # known mask
    assert m[:, -2].tolist() == [1, 0, 0, 0]  # label only where known


def test_numpy_inference_matches_manual_forward():
    rng = np.random.default_rng(0)
    W = {"self1.weight": rng.normal(size=(4, 5)), "self1.bias": rng.normal(size=4), "nb1.weight": rng.normal(size=(4, 7)),
         "self2.weight": rng.normal(size=(3, 4)), "self2.bias": rng.normal(size=3), "nb2.weight": rng.normal(size=(3, 4))}
    store_m, store_h1 = rng.normal(size=(6, 7)), np.abs(rng.normal(size=(6, 4)))
    inf = SAGEInference(W, store_m, store_h1)
    x_self = rng.normal(size=5)
    nb = [1, 4]
    relu = lambda a: np.maximum(a, 0)  # noqa: E731
    h1 = relu(W["self1.weight"] @ x_self + W["self1.bias"] + W["nb1.weight"] @ store_m[nb].mean(0))
    h2 = relu(W["self2.weight"] @ h1 + W["self2.bias"] + W["nb2.weight"] @ store_h1[nb].mean(0))
    assert inf.embed_new(x_self, nb) == pytest.approx(h2, rel=1e-5)


def test_self_path_is_structural_only():
    dense = np.random.default_rng(0).normal(size=(3, 6)).astype(np.float32)
    deg = np.array([[0, 0, 0, 0], [2, 1, 0, 0], [0, 0, 1, 1]], dtype=np.float32)
    x_self, x_msg = node_inputs(dense, deg)
    assert x_self.shape[1] == 5  # 4 log-degrees + has_neighbours flag
    assert x_msg.shape[1] == 6 + 5
    assert degree_vector({7: {"device", "phone"}, 9: {"device"}}).tolist() == [2, 1, 0, 0]
