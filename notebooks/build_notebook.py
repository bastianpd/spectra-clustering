import nbformat as nbf
M = lambda s: nbf.v4.new_markdown_cell(s.strip()); C = lambda s: nbf.v4.new_code_cell(s.strip())
cells = [
M(r"""
# Spectral Clustering with Graph Laplacians
Reference: U. von Luxburg (2007), *A tutorial on spectral clustering*, arXiv:0711.0189.
Implemented **from scratch** (NumPy + Matplotlib). scikit-learn is used only for data generation, metrics and the GMM baseline.
Convention: row-wise samples; `X` is `(N, d)`; `W, D, L` are `(N, N)`; `U` is `(N, K)`.
"""),
C("""
import sys, time, tracemalloc; sys.path.insert(0, '..')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from spectral_core import *
from run_checks import verify
plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': .25})
"""),
M(r"""
## 1. Derivation
Gaussian affinity $W_{ij}=e^{-\|x_i-x_j\|^2/2\sigma^2}$ ($W_{ii}=0$), $D_{ii}=\sum_j W_{ij}$, $L=D-W$.

**1.1 Quadratic form.**
$u^\top L u=\sum_i d_i u_i^2-\sum_{ij}W_{ij}u_iu_j=\tfrac12\Big(\sum_{ij}W_{ij}u_i^2+\sum_{ij}W_{ij}u_j^2-2\sum_{ij}W_{ij}u_iu_j\Big)=\tfrac12\sum_{ij}W_{ij}(u_i-u_j)^2\ge 0.$
$L$ is symmetric ($D$ diagonal, $W$ symmetric) and positive semidefinite (the form is $\ge 0$). $L\mathbf 1=D\mathbf 1-W\mathbf 1=d-d=0$, so $0$ is an eigenvalue with eigenvector $\mathbf 1$.
*Interpretation:* $u^\top Lu$ measures the **smoothness** of $u$ on the graph: it penalises differences between strongly connected nodes.

**1.2 Normalised indicators.** $H_{ic}=1/\sqrt{|C_c|}$ if $i\in C_c$. Columns have disjoint supports, so $H_c^\top H_{c'}=0$ ($c\ne c'$) and $H_c^\top H_c=|C_c|/|C_c|=1$, i.e. $H^\top H=I$. By 1.1:
$(H^\top LH)_{cc}=\tfrac12\sum_{ij}W_{ij}(H_{ic}-H_{jc})^2=\frac{1}{|C_c|}\sum_{i\in C_c,\,j\notin C_c}W_{ij}=\frac{\mathrm{cut}(C_c,\bar C_c)}{|C_c|}$
$\Rightarrow \mathrm{tr}(H^\top LH)=\sum_c \mathrm{cut}(C_c,\bar C_c)/|C_c|$ (RatioCut). Minimising over discrete $H$ is NP-hard, so we **relax** $H\to U\in\mathbb R^{N\times K}$:
$\min_U \mathrm{tr}(U^\top LU)\ \text{s.t.}\ U^\top U=I_K.$

**1.3 Lagrange multipliers.** $\mathcal L(U,\Lambda)=\mathrm{tr}(U^\top LU)-\mathrm{tr}\big(\Lambda(U^\top U-I)\big)$, $\Lambda$ symmetric. $\nabla_U\mathcal L=2LU-2U\Lambda=0\Rightarrow LU=U\Lambda$.
Diagonalising $\Lambda=Q\,\mathrm{diag}(\lambda)Q^\top$ and rotating $U$, the columns are eigenvectors and $\mathrm{tr}(U^\top LU)=\sum_{k}\lambda_k$. To **minimise** a sum of $K$ eigenvalues we take the $K$ **smallest** (Ky Fan); the largest would give the maximum.

**1.4 Degree normalisation.** Constraint $V^\top DV=I$ (clusters weighted by volume). With $V=D^{-1/2}U$: $\mathrm{tr}(V^\top LV)=\mathrm{tr}(U^\top D^{-1/2}LD^{-1/2}U)$, $U^\top U=I$, and $D^{-1/2}LD^{-1/2}=I-D^{-1/2}WD^{-1/2}=L_{sym}$. High-degree nodes no longer dominate. $K$-means on the (row-normalised, Ng–Jordan–Weiss) rows discretises: if the graph has $K$ connected components the rows of $U$ are constant per component; with weak links they are *near* that.
"""),
M("## 2. Numerical verification (tiny graph, N = 8)"),
C("""
for k, v in verify().items(): print(f'{k:45s} {v: .3e}   {"OK" if abs(v) < 1e-8 else "FAIL"}')
"""),
M("All errors are ≲ 1e-15 (tolerance 1e-8). Eigenvector signs are not compared (they are defined up to sign)."),
M("## 3. Data, standardisation and σ₀"),
C("""
sets = {'A: spherical': dataset_A(), 'B: moons': dataset_moons(), 'B2: circles': dataset_circles()}
data = {}
for n, (X, y, K) in sets.items():
    Xs = standardize(X); data[n] = (Xs, y, K, sigma0(Xs))   # labels are never used for fitting
    print(f'{n:14s} X{Xs.shape}  K={K}  sigma0={data[n][3]:.4f}')
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, (n, (Xs, y, K, s0)) in zip(ax, data.items()):
    a.scatter(*Xs.T, c=y, cmap='viridis', s=14); a.set_title(n + ' (colours = reference)')
plt.tight_layout()
"""),
M("## 4. Main comparison at σ = σ₀ (same K-means settings: 10 fixed seeds, for both embeddings)"),
C("""
rows, labs = [], {}
for n, (Xs, y, K, s0) in data.items():
    L = {'K-means (raw)': kmeans(Xs, K), 'GMM': gmm_labels(Xs, K)}
    for kind, nm in [('unnorm', 'Spectral L'), ('sym', 'Spectral Lsym')]:
        L[nm] = spectral_clustering(Xs, K, s0, kind)[0]
    labs[n] = L
    for m, l in L.items(): rows.append((n, m, ARI(y, l), AMI(y, l)))
res = pd.DataFrame(rows, columns=['dataset', 'method', 'ARI', 'AMI']); res.pivot(index='method', columns='dataset', values='ARI').round(3)
"""),
C("""
fig, ax = plt.subplots(3, 4, figsize=(15, 10))
for i, (n, (Xs, y, K, s0)) in enumerate(data.items()):
    for j, (m, l) in enumerate(labs[n].items()):
        ax[i, j].scatter(*Xs.T, c=l, cmap='viridis', s=12); ax[i, j].set_title(f'{n} | {m}\\nARI={ARI(y, l):.2f}', fontsize=9)
plt.tight_layout()
"""),
M("ARI/AMI are **external evaluation only**; labels never enter the fit."),
M("## 5. Spectral embeddings and eigengap (first ten eigenvalues of L and Lsym)"),
C("""
fig, ax = plt.subplots(3, 4, figsize=(15, 10))
for i, (n, (Xs, y, K, s0)) in enumerate(data.items()):
    for j, kind in enumerate(['unnorm', 'sym']):
        vals, U = spectral_embedding(Xs, s0, K, kind); c = [1, 2] if K == 3 else [0, 1]
        ax[i, 2*j].scatter(U[:, c[0]], U[:, c[1]], c=y, cmap='viridis', s=12); ax[i, 2*j].set_title(f'{n} | embedding {kind}', fontsize=9)
        ax[i, 2*j+1].plot(range(1, 11), vals[:10], 'o-'); ax[i, 2*j+1].axvline(K + .5, ls='--', c='r')
        ax[i, 2*j+1].set_title(f'eigenvalues {kind}; gap(K={K}) = {vals[K]-vals[K-1]:.4f}', fontsize=9)
plt.tight_layout()
"""),
M("The largest jump between $\\lambda_K$ and $\\lambda_{K+1}$ (red line) suggests $K$; this is discussed separately, K is fixed in the comparisons."),
M("## 6. Bandwidth sensitivity and unlabeled diagnostics (σ/σ₀ ∈ {0.5, 1, 2, 4})"),
C("""
rows = []
for n, (Xs, y, K, s0) in data.items():
    for q in [0.5, 1, 2, 4]:
        for kind in ['unnorm', 'sym']:
            lab, vals, U = spectral_clustering(Xs, K, q * s0, kind)
            _, _, d, z = laplacians(affinity(Xs, q * s0))
            stab = ARI(kmeans(U, K, range(5)), kmeans(U, K, range(100, 105)))
            rows.append((n, q, kind, ARI(y, lab), AMI(y, lab), vals[K]-vals[K-1], d.min(), d.max(), z, stab))
sens = pd.DataFrame(rows, columns=['dataset','σ/σ0','L','ARI (ext.)','AMI (ext.)','eigengap','min_degree','max_degree','zero_degrees','stability']); sens.round(4)
"""),
M("""
**Unlabeled diagnostics** (usable without labels): the eigengap after $\\lambda_K$, graph connectivity (minimum degree, number of isolated nodes) and k-means stability across disjoint seed sets. **External scores** (ARI/AMI) are shown for evaluation only and are never used to pick σ.

**Reading.** Small σ ⇒ nearly disconnected graph (degrees ≈ 0, isolated nodes; the unnormalised `L` suffers: on A with σ=0.5 a single outlier becomes its own cluster). Large σ ⇒ almost complete graph; moons/circles stop being separable and the embedding approaches raw K-means. The raw eigengap **grows with σ** (eigenvalues scale with degree), so it cannot choose σ alone; compare the relative gap and the graph structure.
"""),
M("## 7. Dense-matrix time and memory costs"),
C("""
rows = []
for N in [250, 500, 1000, 2000, 3000]:
    X = np.random.default_rng(0).normal(size=(N, 2))
    tracemalloc.start(); t = time.perf_counter()
    L, Ls, d, _ = laplacians(affinity(X, 1.0)); t1 = time.perf_counter() - t
    t = time.perf_counter(); np.linalg.eigh(Ls); t2 = time.perf_counter() - t
    peak = tracemalloc.get_traced_memory()[1] / 1e6; tracemalloc.stop()
    rows.append((N, N*N*8/1e6, peak, t1, t2))
cost = pd.DataFrame(rows, columns=['N', 'one NxN matrix (MB)', 'peak build+eigh (MB)', 'build W,L,Lsym (s)', 'eigh (s)']); cost.round(3)
"""),
M("""
Memory is $O(N^2)$ (one float64 matrix = $8N^2$ bytes; the pipeline holds about six such matrices at peak: $W$, $D$, $L$, $L_{sym}$ and temporaries). Building $W$ is $O(N^2 d)$; the dense `eigh` is $O(N^3)$. Doubling N multiplies memory by ~4 and eigh time by ~8. Beyond a few thousand points use sparse kNN graphs and Lanczos (`scipy.sparse.linalg.eigsh`).
"""),
M("""
## 8. Oral-defence prompts
- Swap the affinity for a symmetric kNN or ε-neighbourhood graph: only `affinity()` changes.
- Swap $L_{sym}$ for $L_{rw}=I-D^{-1}W$: eigenvectors $v=D^{-1/2}u$ (no row normalisation).
- Why the *smallest* eigenvalues? See 1.3. Why row normalisation? See 1.4.
"""),
]
nb = nbf.v4.new_notebook(); nb.cells = cells
nbf.write(nb, 'spectral_clustering.ipynb')
