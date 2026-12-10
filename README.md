# Spectral Clustering with Graph Laplacians

From-scratch NumPy implementation of spectral clustering (L and L_sym), a notebook with the derivation, numerical checks and experiments, and an **interactive animated page** (GitHub Pages) that explains the method.
Reference: U. von Luxburg, *A tutorial on spectral clustering*, 2007 — https://arxiv.org/abs/0711.0189


<p align="center">
  <a href="https://bastianpd.github.io/spectra-clustering/">
    <img src="https://img.shields.io/badge/Launch%20Simulator-Visit%20Spectral-Clustering-1769AA?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Launch Spectral-clustering">
  </a>
</p>


## Structure
| File | Content |
|---|---|
| `spectral_core.py` | Affinity, Laplacians, eigh, NumPy K-means, spectral clustering |
| `run_checks.py` | Numerical verification on a tiny graph (errors < 1e-8) |
| `export_results.py` | Runs datasets A, moons, circles + dense-matrix cost benchmark; writes `docs/data.json` and `docs/data.js` |
| `notebooks/spectral_clustering.ipynb` | The requested notebook (already executed) |
| `notebooks/build_notebook.py` | Regenerates the notebook |
| `docs/index.html` (+ `data.js`) | Interactive page: K-means failing, editable graph + W/D/L matrices, spectral morph, bandwidth sensitivity & unlabeled diagnostics, dense-matrix time/memory costs. Plain HTML/JS, no build |

## Run locally
```bash
pip install -r requirements.txt
python run_checks.py
python export_results.py          # regenerates docs/data.json and docs/data.js
cd notebooks && jupyter notebook spectral_clustering.ipynb
```
Page: open `docs/index.html` in a browser.

## Publish on GitHub
```bash
cd spectral-clustering-project
git init && git add . && git commit -m "Spectral clustering: notebook + interactive page"
git branch -M main
git remote add origin https://github.com/<user>/<repo>.git
git push -u origin main
```
**Settings → Pages → Source: Deploy from a branch → Branch `main`, folder `/docs` → Save**.
The page will be at `https://<user>.github.io/<repo>/`.

## Methodological notes
- Transductive: labels are used **only** for ARI/AMI; standardisation and σ₀ use X only.
- σ₀ = median distance to the 7th nearest other point (zero distances ignored). Sweep σ/σ₀ ∈ {0.5, 1, 2, 4}.
- Safeguards: zero degrees detected and reported, `D^(-1/2)` and row norms guarded, K-means with 10 fixed seeds for both embeddings.
- scikit-learn: only data generation, metrics and the GMM baseline.
- Timings and memory in the page and notebook are measured on the machine that ran them; they will differ on yours (the N² / N³ scaling will not).
