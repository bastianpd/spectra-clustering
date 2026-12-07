"""Runs all experiments and writes docs/data.json for the interactive page."""
import json, time, tracemalloc, numpy as np
from spectral_core import *
def costs(sizes=(250, 500, 1000, 2000, 3000)):
    """Dense-matrix cost: measured wall time and peak NumPy memory of build (W, L, Lsym) and eigh."""
    out = []
    for N in sizes:
        X = np.random.default_rng(0).normal(size=(N, 2))
        tracemalloc.start(); t = time.perf_counter()
        L, Ls, d, _ = laplacians(affinity(X, 1.0)); t1 = time.perf_counter() - t
        t = time.perf_counter(); np.linalg.eigh(Ls); t2 = time.perf_counter() - t
        peak = tracemalloc.get_traced_memory()[1] / 1e6; tracemalloc.stop()
        out.append({"N": N, "build": t1, "eigh": t2, "mem_W": N * N * 8 / 1e6, "peak": peak})
        print(f"N={N:5d} W={N*N*8/1e6:7.1f} MB peak={peak:7.1f} MB build={t1:.3f}s eigh={t2:.2f}s")
    return out
RATIOS = [0.5, 1, 2, 4]
r = lambda a: np.round(np.asarray(a, float), 4).tolist()
def stability(Z, K):   # unlabeled diagnostic: agreement of k-means across disjoint seed sets
    return float(ARI(kmeans(Z, K, range(0, 5)), kmeans(Z, K, range(100, 105))))
def run(name, loader):
    X, y, K = loader(); Xs = standardize(X); s0 = sigma0(Xs)
    out = {"name": name, "K": K, "sigma0": s0, "X": r(Xs), "y": y.tolist(), "sweep": []}
    for nm, lab in [("kmeans", kmeans(Xs, K)), ("gmm", gmm_labels(Xs, K))]:
        out[nm] = {"labels": lab.tolist(), "ari": ARI(y, lab), "ami": AMI(y, lab)}
    for q in RATIOS:
        e = {"ratio": q}
        for kind in ("unnorm", "sym"):
            lab, vals, U = spectral_clustering(Xs, K, q * s0, kind)
            W = affinity(Xs, q * s0); _, _, d, z = laplacians(W)
            cols = [1, 2] if K == 3 else [0, 1]
            e[kind] = {"labels": lab.tolist(), "emb": r(U[:, cols]), "eig": r(vals[:10]),
                       "ari": ARI(y, lab), "ami": AMI(y, lab), "stab": stability(U, K),
                       "gap": float(vals[K] - vals[K - 1]), "dmin": float(d.min()), "dmax": float(d.max()), "zero": z}
        out["sweep"].append(e)
    return out
if __name__ == "__main__":
    D = [run("A · Spherical clusters", dataset_A), run("B · Moons", dataset_moons), run("B2 · Circles", dataset_circles)]
    C = costs()
    json.dump(D, open("docs/data.json", "w"))
    open("docs/data.js", "w").write("window.DATA=" + json.dumps(D) + ";window.COST=" + json.dumps(C) + ";")
    print(f"{'dataset':26s}{'method':22s}ARI    AMI")
    for d in D:
        print(f"{d['name']:26s}{'K-means raw':22s}{d['kmeans']['ari']:.3f}  {d['kmeans']['ami']:.3f}")
        print(f"{'':26s}{'GMM':22s}{d['gmm']['ari']:.3f}  {d['gmm']['ami']:.3f}")
        for e in d["sweep"]:
            for k in ("unnorm", "sym"):
                print(f"{'':26s}{k+' s/s0='+str(e['ratio']):22s}{e[k]['ari']:.3f}  {e[k]['ami']:.3f}  gap={e[k]['gap']:.4f} stab={e[k]['stab']:.2f}")
