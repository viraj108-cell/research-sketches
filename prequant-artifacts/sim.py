"""Staircase artifacts from pre-quantization, a quantization-aware fix, and what the fix costs.

Motivation: Jiao, Di, Tian, Xia, Wu, Zhang, Liang, and Cappello, "Mitigating Artifacts in
Pre-quantization Based Scientific Data Compressors with Quantization-aware Interpolation" (IEEE
IPDPS 2026). Pre-quantization rounds every value to a multiple of 2*eb before prediction, which
removes sequential dependencies (good for parallel throughput) but, at medium and large error
bounds, turns smooth regions into flat plateaus with steps between them. The paper uses the
relationship between the quantization index and the error to interpolate better values during
decompression. I only had the abstract, so the correction below is MY OWN simple version of that
idea, on synthetic data.

The correction follows the paper's quantization-aware interpolation (its Algorithm 4), which I
re-implemented in 2D from the paper's description:
  A. quantization boundaries: points whose index differs from a neighbor; their error sign follows
     the forward index difference (positive where the index rises), set to 0 where the index changes
     by one or more per pixel ("fast-varying")
  B. a Euclidean distance transform to the nearest boundary (with the nearest boundary's location)
  C. every point takes the sign of its nearest boundary; where the sign map flips is a second
     boundary set, where the error is assumed to be 0
  D. a second distance transform to the nearest sign-flip boundary
  E. compensation by inverse-distance weighting: C = (1/k1) / (1/k1 + 1/k2) * S * eta * eb, with
     eta = 0.9, so the error stays within (1 + eta) * eb = 1.9 eb
To keep the original bound eb instead, one can quantize at eb / 1.9; that costs bits, estimated as
the entropy of the Lorenzo-predicted quantization indices (interior points only).

Data: 2D synthetic fields (Gaussian random fields with power-law spectra, smoother and rougher, and
a field with sharp fronts). Error bounds relative to the value range: 1e-4 to 1e-2.
Metrics: PSNR, maximum error (must stay <= eb), and the wall-clock time of each stage.
"""
import json, os, time
import numpy as np
from scipy import ndimage

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

def field(kind, n, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "fronts":
        y, x = np.mgrid[0:n, 0:n] / n
        f = np.tanh((np.sin(6 * x) + np.cos(5 * y) - 0.3) * 8) + 0.3 * np.sin(14 * x * y)
        return f
    slope = {"smooth": 4.0, "rough": 2.5}[kind]
    k = np.fft.fftfreq(n)[:, None] ** 2 + np.fft.fftfreq(n)[None, :] ** 2
    k[0, 0] = 1
    spec = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * k ** (-slope / 4)
    spec[0, 0] = 0
    return np.real(np.fft.ifft2(spec))

def psnr(a, b):
    rng_ = a.max() - a.min()
    return float(20 * np.log10(rng_) - 10 * np.log10(np.mean((a - b) ** 2)))

def boundaries(Q):
    """Points whose value differs from any of their 4 neighbors (no wraparound)."""
    b = np.zeros(Q.shape, bool)
    b[1:, :] |= Q[1:, :] != Q[:-1, :]; b[:-1, :] |= Q[:-1, :] != Q[1:, :]
    b[:, 1:] |= Q[:, 1:] != Q[:, :-1]; b[:, :-1] |= Q[:, :-1] != Q[:, 1:]
    return b

def compress_decompress(x, eb, eta=0.9):
    """Pre-quantize, then the paper's quantization-aware interpolation (Algorithm 4), in 2D."""
    times = {}
    t = time.perf_counter(); q = np.round(x / (2 * eb)).astype(np.int64); times["quantize"] = time.perf_counter() - t
    t = time.perf_counter(); base = q * (2 * eb); times["dequantize"] = time.perf_counter() - t
    # A. quantization boundaries and their error signs (sign of the forward index difference; points
    #    where the index changes by >= 1 per pixel along an axis in central difference are excluded)
    t = time.perf_counter()
    b1 = boundaries(q)
    fwd = np.zeros(q.shape); fwd[:-1, :] += q[1:, :] - q[:-1, :]; fwd[:, :-1] += q[:, 1:] - q[:, :-1]
    sign_b = np.sign(fwd) * b1
    cd0 = np.zeros(q.shape); cd0[1:-1, :] = (q[2:, :] - q[:-2, :]) / 2
    cd1 = np.zeros(q.shape); cd1[:, 1:-1] = (q[:, 2:] - q[:, :-2]) / 2
    sign_b[(np.abs(cd0) >= 1) | (np.abs(cd1) >= 1)] = 0
    times["A: boundaries and signs"] = time.perf_counter() - t
    if not b1.any():                                   # no steps at all: nothing to correct
        return base, base.copy(), times, q
    # B. first EDT: distance to, and index of, the nearest quantization boundary
    t = time.perf_counter()
    dist1, idx = ndimage.distance_transform_edt(~b1, return_indices=True)
    times["B: first distance transform"] = time.perf_counter() - t
    # C. every point takes the sign of its nearest boundary; sign-flipping boundaries
    t = time.perf_counter()
    S = sign_b[idx[0], idx[1]]
    b2 = boundaries(S)
    times["C: sign map and flip boundaries"] = time.perf_counter() - t
    # D. second EDT: distance to the nearest sign-flipping boundary
    t = time.perf_counter()
    dist2 = ndimage.distance_transform_edt(~b2) if b2.any() else np.full(q.shape, np.inf)
    times["D: second distance transform"] = time.perf_counter() - t
    # E. compensation by inverse-distance weighting: C = (1/k1)/(1/k1 + 1/k2) * S * eta * eb
    t = time.perf_counter()
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(dist1 == 0, 1.0, (1 / dist1) / (1 / dist1 + 1 / dist2))
    corr = base + w * S * eta * eb
    times["E: compensation"] = time.perf_counter() - t
    return base, corr, times, q

def bits_per_value(q):
    """Entropy of the 2D Lorenzo prediction residual of the quantization indices."""
    r = q[1:, 1:] - q[:-1, 1:] - q[1:, :-1] + q[:-1, :-1]
    _, counts = np.unique(r, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())

def ssim(a, b):
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, data_range=a.max() - a.min()))

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    kinds = ["smooth", "rough", "fronts"]
    rel_ebs = [1e-4, 1e-3, 3e-3, 1e-2]
    seeds = {"smooth": [0, 1, 2], "rough": [0, 1, 2], "fronts": [0]}      # the fronts field is not random
    res = {}
    for kind in kinds:
        for r in rel_ebs:
            rows = []
            for sd in seeds[kind]:
                x = field(kind, 1024, seed=sd); eb = r * (x.max() - x.min())
                base, corr, times, q = compress_decompress(x, eb)
                gauss = ndimage.gaussian_filter(base, 1.0)
                base2, corr2, _, q2 = compress_decompress(x, eb / 1.9)      # strict-bound variant
                rows.append(dict(psnr_plain=psnr(x, base), psnr_corrected=psnr(x, corr), psnr_gaussian=psnr(x, gauss),
                                 ssim_plain=ssim(x, base), ssim_corrected=ssim(x, corr), ssim_gaussian=ssim(x, gauss),
                                 maxerr_corrected_over_eb=float(np.abs(x - corr).max() / eb),
                                 maxerr_gaussian_over_eb=float(np.abs(x - gauss).max() / eb),
                                 bits_plain=bits_per_value(q), bits_strict=bits_per_value(q2),
                                 psnr_strict_corrected=psnr(x, corr2), ssim_strict_corrected=ssim(x, corr2),
                                 maxerr_strict_over_eb=float(np.abs(x - corr2).max() / eb)))
            res[f"{kind}|{r}"] = {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}
            res[f"{kind}|{r}"]["maxerr_corrected_over_eb"] = max(row["maxerr_corrected_over_eb"] for row in rows)
            res[f"{kind}|{r}"]["maxerr_strict_over_eb"] = max(row["maxerr_strict_over_eb"] for row in rows)
            print(kind, r, {k: round(v, 3) for k, v in res[f"{kind}|{r}"].items()}, flush=True)
    # stage timing by size (smooth field, rel eb 1e-3): one warm-up call, then median of 3
    sizes = [256, 512, 1024, 2048, 4096]
    scale = {}
    for n in sizes:
        x = field("smooth", n); eb = 1e-3 * (x.max() - x.min())
        compress_decompress(x, eb)
        ts = [compress_decompress(x, eb)[2] for _ in range(3)]
        scale[n] = {k: float(np.median([t[k] for t in ts])) for k in ts[0]}
        print("size", n, {k: round(1000 * v, 1) for k, v in scale[n].items()}, flush=True)
    json.dump(dict(quality=res, stage_times_by_size=scale), open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
    cols = {"smooth": "#2b6cb0", "rough": "#2f855a", "fronts": "#c05621"}
    for kind in kinds:
        axes[0].plot(rel_ebs, [res[f"{kind}|{r}"]["ssim_plain"] for r in rel_ebs], "o--", color=cols[kind], label=f"{kind}: plain")
        axes[0].plot(rel_ebs, [res[f"{kind}|{r}"]["ssim_corrected"] for r in rel_ebs], "o-", color=cols[kind], label=f"{kind}: corrected")
    axes[0].set_xscale("log"); axes[0].set_xlabel("Error bound (relative to value range)"); axes[0].set_ylabel("SSIM"); axes[0].legend(fontsize=7)
    stages = list(scale[sizes[0]].keys()); bottom = np.zeros(len(sizes))
    palette = ["#e2e8f0", "#a0aec0", "#d69e2e", "#c53030", "#805ad5", "#e53e3e", "#2b6cb0"]
    for st, c in zip(stages, palette):
        vals = np.array([scale[n][st] / (n * n) * 1e9 for n in sizes])
        axes[1].bar([str(n) for n in sizes], vals, bottom=bottom, color=c, label=st); bottom += vals
    axes[1].set_xlabel("Grid size (n x n)"); axes[1].set_ylabel("Time per value (ns)"); axes[1].legend(fontsize=6)
    axes[1].set_title("Where the time goes (serial NumPy/SciPy; CPU affinity not enforced)", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "prequant.png"), dpi=150); plt.close()

    x = field("smooth", 512); eb = 3e-3 * (x.max() - x.min()); base, corr, _, _ = compress_decompress(x, eb)
    vmin, vmax = x[:128, :128].min(), x[:128, :128].max()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, img, t in zip(axes, [x, base, corr], ["original", f"pre-quantized (SSIM {ssim(x, base):.3f})", f"corrected (SSIM {ssim(x, corr):.3f})"]):
        ax.imshow(img[:128, :128], cmap="viridis", vmin=vmin, vmax=vmax); ax.set_title(t, fontsize=9); ax.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "example.png"), dpi=150); plt.close()
