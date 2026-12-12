"""Applicant graph construction (paper, Section III-D).

Nodes are applicants. An undirected edge joins two applicants who share a
device, phone number or address, or who are named as each other's
co-borrower. Identifier groups larger than ``max_group_size`` are treated as
hubs (a shared office Wi-Fi device, a call-centre number) and skipped, which is
standard practice to stop a handful of tokens from linking thousands of people.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..schema import CO_BORROWER, EDGE_TYPES, ID, IDENTIFIERS


@dataclass
class ApplicantGraph:
    node_ids: np.ndarray  # SK_ID_CURR per node index
    src: np.ndarray  # directed edge list (both directions stored)
    dst: np.ndarray
    etype: np.ndarray  # index into EDGE_TYPES
    max_group_size: int
    # token -> node indices, for inductive lookup of new applicants
    index: dict[str, dict[str, list[int]]] = field(default_factory=dict)
    id_to_idx: dict[int, int] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.node_ids)

    def degree_by_type(self) -> np.ndarray:
        deg = np.zeros((self.n, len(EDGE_TYPES)), dtype=np.float32)
        np.add.at(deg, (self.src, self.etype), 1.0)
        return deg

    def neighbours(self, i: int) -> dict[int, set[str]]:
        m = self.src == i
        out: dict[int, set[str]] = {}
        for j, t in zip(self.dst[m], self.etype[m], strict=True):
            out.setdefault(int(j), set()).add(EDGE_TYPES[int(t)])
        return out

    def stats(self, ring_ids: np.ndarray | None = None) -> dict:
        undirected = len(self.src) // 2
        by_type = {t: int((self.etype == k).sum() // 2) for k, t in enumerate(EDGE_TYPES)}
        deg = np.bincount(self.src, minlength=self.n)
        comp = connected_components(self.n, self.src, self.dst)
        sizes = np.bincount(comp)
        non_trivial = sizes[sizes > 1]
        hist_edges = [0, 1, 2, 3, 4, 6, 9, 13, 1000]
        hist = np.histogram(deg, bins=hist_edges)[0]
        out = {
            "nodes": int(self.n),
            "edges": int(undirected),
            "edges_by_type": by_type,
            "isolated_nodes": int((deg == 0).sum()),
            "connected_share": round(float((deg > 0).mean()), 4),
            "mean_degree": round(float(deg.mean()), 3),
            "max_degree": int(deg.max()) if self.n else 0,
            "components": int(len(non_trivial)),
            "largest_component": int(non_trivial.max()) if len(non_trivial) else 0,
            "degree_histogram": [
                {"bucket": label, "count": int(c)}
                for label, c in zip(["0", "1", "2", "3", "4-5", "6-8", "9-12", "13+"], hist, strict=True)
            ],
        }
        if ring_ids is not None:
            out["planted_rings"] = int(len(np.unique(ring_ids[ring_ids >= 0])))
            out["planted_ring_members"] = int((ring_ids >= 0).sum())
        return out


def connected_components(n: int, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(src, dst, strict=True):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(n)])


def build_graph(df: pd.DataFrame, max_group_size: int = 25) -> ApplicantGraph:
    node_ids = df[ID].to_numpy()
    id_to_idx = {int(v): i for i, v in enumerate(node_ids)}
    pairs = []
    index: dict[str, dict[str, list[int]]] = {}
    for t, col in IDENTIFIERS.items():
        groups = df.groupby(col, sort=False).indices
        index[t] = {str(tok): [int(i) for i in ix] for tok, ix in groups.items()}
        k = EDGE_TYPES.index(t)
        for ix in groups.values():
            if 2 <= len(ix) <= max_group_size:
                a, b = np.triu_indices(len(ix), 1)
                pairs.append(np.stack([ix[a], ix[b], np.full(len(a), k)], axis=1))
    co = df[CO_BORROWER].to_numpy()
    k = EDGE_TYPES.index("coborrower")
    co_pairs = [(i, id_to_idx[int(c)], k) for i, c in enumerate(co) if c and int(c) in id_to_idx]
    if co_pairs:
        pairs.append(np.array(co_pairs))
    e = np.concatenate(pairs) if pairs else np.zeros((0, 3), dtype=int)
    e = e[e[:, 0] != e[:, 1]]
    # keep one edge per (pair, type), both directions
    e = np.unique(np.concatenate([e, e[:, [1, 0, 2]]]), axis=0)
    return ApplicantGraph(node_ids=node_ids, src=e[:, 0], dst=e[:, 1], etype=e[:, 2],
                          max_group_size=max_group_size, index=index, id_to_idx=id_to_idx)


def lookup_neighbours(graph: ApplicantGraph, identifiers: dict[str, str | None], co_borrower_id: int | None,
                      exclude_id: int | None = None) -> dict[int, set[str]]:
    """Find existing nodes linked to a *new* applicant through shared identifiers."""
    found: dict[int, set[str]] = {}
    exclude = graph.id_to_idx.get(int(exclude_id)) if exclude_id else None
    for t, token in identifiers.items():
        if not token:
            continue
        members = graph.index.get(t, {}).get(str(token), [])
        members = [m for m in members if m != exclude]
        if len(members) + 1 > graph.max_group_size:
            continue  # hub token
        for m in members:
            found.setdefault(m, set()).add(t)
    if co_borrower_id and int(co_borrower_id) in graph.id_to_idx:
        m = graph.id_to_idx[int(co_borrower_id)]
        if m != exclude:
            found.setdefault(m, set()).add("coborrower")
    return found
