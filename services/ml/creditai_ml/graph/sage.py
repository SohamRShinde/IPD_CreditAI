"""GraphSAGE applicant embeddings (paper, Eq. 3) with leakage-safe training.

    h_v^k = sigma( W_self^k h_v^{k-1} + W_nb^k * MEAN{ m_u^{k-1} : u in N(v) } )

Two mean-aggregator layers produce a 16-dimensional embedding that is
concatenated with the tabular features passed to the boosted ensemble.

Relational risk only shows up if a node can see what happened to its
neighbours, so first-layer messages carry each neighbour's *known* repayment
outcome (label-as-feature). Three safeguards keep that from leaking the target:

1. Only training-split outcomes are ever "known"; validation, calibration and
   test applicants are scored exactly as a brand-new applicant would be.
2. Label trick: each epoch a random half of the training labels is hidden and
   the loss is computed only on those nodes, so a node never sees its own
   outcome reflected back through a two-hop path.
4. The self path sees only link counts, not the applicant's own profile, so
   the embedding carries relational signal only (see ``node_inputs``).
3. Embeddings for training rows are produced out-of-fold (K folds, the fold's
   own labels hidden), so the downstream ensemble never trains on leaked
   embeddings.

Training uses PyTorch; inference is plain NumPy so the scoring service does not
need torch at runtime. New applicants are embedded inductively from the stored
first-layer states of their neighbours.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from ..schema import EDGE_TYPES
from .build import ApplicantGraph


def structural_features(deg_by_type: np.ndarray) -> np.ndarray:
    deg = np.asarray(deg_by_type, dtype=np.float32)
    if deg.ndim == 1:
        deg = deg[None, :]
    return np.hstack([np.log1p(deg), (deg.sum(1, keepdims=True) > 0).astype(np.float32)])


def node_inputs(dense_tabular: np.ndarray, deg_by_type: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (self inputs, message inputs).

    The self path sees only structural features (how many links of each type),
    never the applicant's own tabular profile. The embedding therefore encodes
    *relational* information only - what the neighbourhood looks like and how
    linked applicants repaid - and stays complementary to the tabular features
    the ensemble already has. Isolated applicants get a constant embedding.
    """
    struct = structural_features(deg_by_type)
    return struct, np.hstack([dense_tabular.astype(np.float32), struct])


def messages(x: np.ndarray, y: np.ndarray, known_idx: np.ndarray) -> np.ndarray:
    lab = np.zeros((len(x), 2), dtype=np.float32)
    lab[known_idx, 0] = y[known_idx]
    lab[known_idx, 1] = 1.0
    return np.hstack([x, lab])


# =========================================================================== training (torch)
def _torch():
    import torch  # noqa: PLC0415  (optional dependency)

    return torch


def _norm_adj(graph: ApplicantGraph, torch):
    pairs = np.unique(np.stack([graph.src, graph.dst], 1), axis=0)
    deg = np.bincount(pairs[:, 0], minlength=graph.n).astype(np.float32)
    vals = 1.0 / np.maximum(deg[pairs[:, 0]], 1.0)
    idx = torch.tensor(pairs.T, dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(vals), (graph.n, graph.n), check_invariants=False).coalesce()


def _build_net(torch, d_self: int, d_msg: int, hidden: int, emb: int, dropout: float):
    nn = torch.nn

    class SAGENet(nn.Module):
        def __init__(self):
            super().__init__()
            self.self1 = nn.Linear(d_self, hidden)
            self.nb1 = nn.Linear(d_msg + 2, hidden, bias=False)
            self.self2 = nn.Linear(hidden, emb)
            self.nb2 = nn.Linear(hidden, emb, bias=False)
            self.head = nn.Linear(emb, 1)
            self.drop = nn.Dropout(dropout)

        def forward(self, x, m, A):
            h1 = torch.relu(self.self1(x) + self.nb1(torch.sparse.mm(A, m)))
            h1d = self.drop(h1)
            h2 = torch.relu(self.self2(h1d) + self.nb2(torch.sparse.mm(A, h1d)))
            return self.head(self.drop(h2)).squeeze(-1), h2, h1

    return SAGENet()


@dataclass
class SAGEResult:
    embeddings: np.ndarray  # [n, emb] leakage-safe embeddings for every node
    weights: dict[str, np.ndarray]
    store_messages: np.ndarray  # [n, d_x+2] first-layer messages with all training labels known
    store_h1: np.ndarray  # [n, hidden] first-layer states (eval mode)
    history: list[dict]
    best_epoch: int
    best_val_auc: float


def train_graphsage(x_self: np.ndarray, x_msg: np.ndarray, graph: ApplicantGraph, y: np.ndarray,
                    train_idx: np.ndarray, val_idx: np.ndarray, cfg: dict, log=print, seed: int = 7) -> SAGEResult:
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    g = cfg["graph"]
    A = _norm_adj(graph, torch)
    X = torch.tensor(x_self, dtype=torch.float32)
    Y = torch.tensor(y, dtype=torch.float32)
    net = _build_net(torch, x_self.shape[1], x_msg.shape[1], g["hidden_dim"], g["embedding_dim"], g["dropout"])
    opt = torch.optim.Adam(net.parameters(), lr=g["lr"], weight_decay=g["weight_decay"])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    m_eval = torch.tensor(messages(x_msg, y, train_idx))

    best_auc, best_state, best_epoch, bad_epochs, history = -1.0, None, 0, 0, []
    for epoch in range(1, g["epochs"] + 1):
        net.train()
        perm = rng.permutation(train_idx)
        k = int(len(perm) * g["label_mask_rate"])
        loss_nodes, known = perm[:k], perm[k:]
        m = torch.tensor(messages(x_msg, y, known))
        logit, _, _ = net(X, m, A)
        loss = loss_fn(logit[loss_nodes], Y[loss_nodes])
        opt.zero_grad()
        loss.backward()
        opt.step()

        net.eval()
        with torch.no_grad():
            logit, _, _ = net(X, m_eval, A)
            p = torch.sigmoid(logit).numpy()
        val_auc = float(roc_auc_score(y[val_idx], p[val_idx]))
        history.append({"epoch": epoch, "loss": round(float(loss.item()), 5), "val_auc": round(val_auc, 5)})
        if val_auc > best_auc + 1e-5:
            best_auc, best_epoch, bad_epochs = val_auc, epoch, 0
            best_state = {k_: v.detach().clone() for k_, v in net.state_dict().items()}
        else:
            bad_epochs += 1
        if epoch % 25 == 0:
            log(f"  epoch {epoch:3d}  loss {loss.item():.4f}  val AUC {val_auc:.4f}")
        if bad_epochs >= g["patience"]:
            log(f"  early stop at epoch {epoch}; best epoch {best_epoch} (val AUC {best_auc:.4f})")
            break
    net.load_state_dict(best_state)
    net.eval()

    def embed(known_idx):
        with torch.no_grad():
            _, h2, h1 = net(X, torch.tensor(messages(x_msg, y, known_idx)), A)
        return h2.numpy(), h1.numpy()

    emb = np.zeros((graph.n, g["embedding_dim"]), dtype=np.float32)
    folds = np.array_split(rng.permutation(train_idx), g["oof_folds"])
    for f in folds:
        known = np.setdiff1d(train_idx, f, assume_unique=True)
        h2, _ = embed(known)
        emb[f] = h2[f]
    h2_all, h1_all = embed(train_idx)
    holdout = np.setdiff1d(np.arange(graph.n), train_idx, assume_unique=True)
    emb[holdout] = h2_all[holdout]

    weights = {k_: v.numpy().copy() for k_, v in net.state_dict().items()}
    return SAGEResult(emb, weights, messages(x_msg, y, train_idx), h1_all.astype(np.float32), history,
                      best_epoch, best_auc)


# =========================================================================== inference (numpy)
@dataclass
class SAGEInference:
    weights: dict[str, np.ndarray]
    store_messages: np.ndarray
    store_h1: np.ndarray

    def embed_new(self, x_self: np.ndarray, neighbour_idx: list[int]) -> np.ndarray:
        W = self.weights
        relu = lambda a: np.maximum(a, 0.0)  # noqa: E731
        if neighbour_idx:
            m_mean = self.store_messages[neighbour_idx].mean(0)
            h1_mean = self.store_h1[neighbour_idx].mean(0)
        else:
            m_mean = np.zeros(self.store_messages.shape[1], dtype=np.float32)
            h1_mean = np.zeros(self.store_h1.shape[1], dtype=np.float32)
        h1 = relu(x_self @ W["self1.weight"].T + W["self1.bias"] + m_mean @ W["nb1.weight"].T)
        h2 = relu(h1 @ W["self2.weight"].T + W["self2.bias"] + h1_mean @ W["nb2.weight"].T)
        return h2.astype(np.float32)

    def save(self, path: Path) -> None:
        np.savez_compressed(path, store_messages=self.store_messages, store_h1=self.store_h1,
                            **{f"w__{k}": v for k, v in self.weights.items()})

    @classmethod
    def load(cls, path: Path) -> SAGEInference:
        z = np.load(path)
        weights = {k[3:]: z[k] for k in z.files if k.startswith("w__")}
        return cls(weights, z["store_messages"], z["store_h1"])


def degree_vector(neighbours: dict[int, set[str]]) -> np.ndarray:
    deg = np.zeros(len(EDGE_TYPES), dtype=np.float32)
    for types in neighbours.values():
        for t in types:
            deg[EDGE_TYPES.index(t)] += 1
    return deg
