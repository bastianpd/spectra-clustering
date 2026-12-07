"""Numerical verification on a tiny graph (target < 1e-8)."""
import numpy as np
from spectral_core import *
def verify(seed=404):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(8, 2)); W = affinity(X, 1.0); L, Lsym, d, _ = laplacians(W)
    u = rng.normal(size=8)
    quad = u @ L @ u; half = 0.5 * (W * (u[:, None] - u[None, :]) ** 2).sum()
    vals, U = np.linalg.eigh(L); K = 3; UK = U[:, :K]
    y = np.array([0, 0, 0, 1, 1, 2, 2, 2]); H = np.zeros((8, 3))
    for c in range(3): H[y == c, c] = 1 / np.sqrt((y == c).sum())
    cutsum = sum(W[np.ix_(y == c, y != c)].sum() / (y == c).sum() for c in range(3))
    return {
     "|u'Lu - 1/2 sum Wij(ui-uj)^2|": abs(quad - half),
     "||L - L'||_max": np.abs(L - L.T).max(),
     "||L 1||_inf": np.abs(L @ np.ones(8)).max(),
     "min eigenvalue (should be >= -1e-10)": vals.min(),
     "||U'U - I||_max": np.abs(UK.T @ UK - np.eye(K)).max(),
     "eigenpair residual ||L U - U Lambda||_max": np.abs(L @ UK - UK * vals[:K]).max(),
     "||H'H - I||_max": np.abs(H.T @ H - np.eye(3)).max(),
     "|tr(H'LH) - sum cut(Cc)/|Cc||": abs(np.trace(H.T @ L @ H) - cutsum)}
if __name__ == "__main__":
    for k, v in verify().items(): print(f"{k:45s} {v: .3e}")
