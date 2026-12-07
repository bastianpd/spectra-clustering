"""Spectral clustering from scratch (NumPy only). Arrays are row-wise: X is (N, d)."""
import numpy as np
from sklearn.datasets import make_moons, make_circles
from sklearn.metrics import adjusted_rand_score as ARI, adjusted_mutual_info_score as AMI

EPS = 1e-12

# ---------- data ----------
def dataset_A(seed=404):
    rng = np.random.default_rng(seed)
    means = np.array([[-2, 0], [2, 0], [0, 3]], float)
    X = np.vstack([rng.normal(m, np.sqrt(0.45), (100, 2)) for m in means])   # (300, 2)
    return X, np.repeat(np.arange(3), 100), 3
def dataset_moons():   X, y = make_moons(300, noise=0.08, random_state=404);              return X, y, 2
def dataset_circles(): X, y = make_circles(300, factor=0.45, noise=0.05, random_state=404); return X, y, 2
def standardize(X):    return (X - X.mean(0)) / X.std(0)   # uses the unlabeled set only

# ---------- graph ----------
def sq_dists(X):                                           # (N, N)
    s = (X ** 2).sum(1)
    D2 = np.maximum(s[:, None] + s[None, :] - 2 * X @ X.T, 0.0)
    np.fill_diagonal(D2, 0.0)
    return D2

def sigma0(X, k=7):
    """median over points of the distance to the k-th nearest OTHER point (zero distances ignored)."""
    D = np.sqrt(sq_dists(X)); np.fill_diagonal(D, np.inf); D[D <= EPS] = np.inf
    return float(np.median(np.sort(D, axis=1)[:, k - 1]))

def affinity(X, sigma):
    W = np.exp(-sq_dists(X) / (2 * sigma ** 2)); np.fill_diagonal(W, 0.0)   # W_ii = 0
    return W

def laplacians(W):
    d = W.sum(1)
    zero = int((d <= EPS).sum())
    if zero: print(f"[warning] {zero} node(s) with zero degree -> inverse sqrt set to 0")
    dis = np.where(d > EPS, 1 / np.sqrt(np.maximum(d, EPS)), 0.0)
    L = np.diag(d) - W
    Lsym = np.eye(len(d)) - dis[:, None] * W * dis[None, :]
    return L, Lsym, d, zero

# ---------- k-means (NumPy, k-means++ init, fixed seeds) ----------
def kmeans(Z, K, seeds=range(10), iters=200):
    best = (np.inf, None)
    for s in seeds:
        rng = np.random.default_rng(s)
        C = [Z[rng.integers(len(Z))]]
        for _ in range(K - 1):
            d2 = np.min([((Z - c) ** 2).sum(1) for c in C], axis=0)
            C.append(Z[rng.choice(len(Z), p=d2 / d2.sum())] if d2.sum() > 0 else Z[rng.integers(len(Z))])
        C = np.array(C)
        for _ in range(iters):
            lab = ((Z[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
            Cn = np.array([Z[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(K)])
            if np.allclose(Cn, C): break
            C = Cn
        inertia = ((Z - C[lab]) ** 2).sum()
        if inertia < best[0]: best = (inertia, lab)
    return best[1]

# ---------- spectral clustering ----------
def spectral_embedding(X, sigma, K, kind):
    """kind: 'unnorm' (L) or 'sym' (Lsym, rows normalised). Returns eigvals (N,), U (N, K)."""
    W = affinity(X, sigma)
    L, Lsym, _, _ = laplacians(W)
    vals, vecs = np.linalg.eigh(L if kind == "unnorm" else Lsym)   # ascending
    U = vecs[:, :K]                                                 # includes trivial eigenvector
    if kind == "sym":
        n = np.linalg.norm(U, axis=1, keepdims=True)
        U = U / np.where(n > EPS, n, 1.0)                           # guard zero norms
    return vals, U

def spectral_clustering(X, K, sigma, kind, seeds=range(10)):
    vals, U = spectral_embedding(X, sigma, K, kind)
    return kmeans(U, K, seeds), vals, U

def gmm_labels(X, K):
    from sklearn.mixture import GaussianMixture   # previously studied baseline
    return GaussianMixture(K, covariance_type="full", n_init=10, random_state=404).fit_predict(X)
