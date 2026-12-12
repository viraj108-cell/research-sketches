"""What does it cost to compute per-token persistent homology descriptors, and where can it be cut?

Builds on Gu, Li, Meng, Zheng, Tang, Fu, and Chen, "TRiST: Topology-Reinforced Swin Transformer for
Medical Image Analysis" (arXiv 2611.07431). TRiST computes 2D persistent homology (H0 and H1) for
every token at each of Swin's four stages: on a 224 x 224 image, each token gets its own crop
centered on it (32, 64, 128, and 192 px at stages 1 to 4, with token strides of 4, 8, 16, and 32
px, after reflect padding), converted to grayscale and divided by its maximum, with a sublevel-set
filtration on a cubical complex (Cubical Ripser), the essential H0 class removed, and each diagram
turned into a 7 x 7 persistence image. Descriptors are precomputed offline, but a new image needs
them at deployment; the paper reports about 5.5 to 7 s per image.

This reproduces that pipeline as described, times it, and tries two ways to make it cheaper:
  A. run crops in parallel across CPU cores (descriptors must come out identical)
  B. at stages 3 and 4, compute PH on a downsampled crop (block mean, factor 2 or 4); measure the
     time saved and how much the persistence images change

Images: I could not download medical datasets here, so the main test uses synthetic 224 x 224
"tissue-like" images (blurred blobs, rings, and noise). Timings are on this machine (2 CPU cores).
"""
import json, os, sys, time
import numpy as np
import cripser
from scipy import ndimage
from multiprocessing import Pool

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
STRIDES = [4, 8, 16, 32]; KS = [8, 8, 8, 6]; IMG = 224
REGIONS = [s * k for s, k in zip(STRIDES, KS)]          # 32, 64, 128, 192

def synthetic_image(seed, noise=0.05):
    rng = np.random.default_rng(seed)
    img = np.zeros((IMG, IMG))
    yy, xx = np.mgrid[0:IMG, 0:IMG]
    for _ in range(rng.integers(15, 40)):                # cell-like blobs and rings
        cy, cx, r = rng.uniform(0, IMG), rng.uniform(0, IMG), rng.uniform(4, 18)
        d = np.hypot(yy - cy, xx - cx)
        img += np.exp(-((d - (r if rng.random() < 0.4 else 0)) ** 2) / (2 * (r / 3) ** 2))
    img = ndimage.gaussian_filter(img, 1.0) + noise * rng.standard_normal((IMG, IMG))
    return (img - img.min()) / (img.max() - img.min())

def crops(img, stage):
    s, r = STRIDES[stage], REGIONS[stage]
    pad = r // 2
    padded = np.pad(img, pad, mode="reflect")
    n = IMG // s
    out = []
    for i in range(n):
        for j in range(n):
            cy, cx = i * s + s // 2 + pad, j * s + s // 2 + pad
            c = padded[cy - r // 2: cy + r // 2, cx - r // 2: cx + r // 2]
            m = c.max()
            out.append(c / m if m > 0 else np.zeros_like(c))      # paper: zeros when the max is not positive
    return out

def downsample(c, f):
    if f == 1:
        return c
    h = c.shape[0] // f * f
    return c[:h, :h].reshape(h // f, f, h // f, f).mean(axis=(1, 3))

def persistence_image(pd, res=7, sigma=0.1):
    """7 x 7 persistence image on (birth, persistence) in [0,1]^2, weighted by persistence.
    My choices (TRiST does not give these): Gaussian sigma 0.1, linear persistence weight, and the
    density sampled at cell centers rather than integrated over each cell."""
    if len(pd) == 0:
        return np.zeros(res * res)
    b, p = pd[:, 0], pd[:, 1] - pd[:, 0]
    g = (np.arange(res) + 0.5) / res
    wb = np.exp(-(b[:, None] - g[None, :]) ** 2 / (2 * sigma ** 2))
    wp = np.exp(-(p[:, None] - g[None, :]) ** 2 / (2 * sigma ** 2))
    return np.einsum("n,ni,nj->ij", p, wp, wb).ravel()

def descriptor(c, f=1):
    d = cripser.computePH(downsample(c, f), maxdim=1)
    dim, birth, death = d[:, 0], d[:, 1], d[:, 2]
    h0 = np.c_[birth[(dim == 0) & np.isfinite(death) & (death < 1e10)], death[(dim == 0) & np.isfinite(death) & (death < 1e10)]]
    h1 = np.c_[birth[dim == 1], death[dim == 1]]
    return np.concatenate([persistence_image(h0), persistence_image(h1)]), h0, h1

def downsample_then_normalize(c, f):
    d = downsample(c, f)
    m = d.max()
    return d / m if m > 0 else d

def descriptor_dn(c, f):
    """Variant: downsample first, then divide by the new maximum (separates resolution from rescaling)."""
    return descriptor(downsample_then_normalize(c, f), 1)[0]

def stage_descriptors(img, stage, f=1, renorm=False):
    if renorm:
        return np.array([descriptor_dn(c, f) for c in crops(img, stage)])
    return np.array([descriptor(c, f)[0] for c in crops(img, stage)])

def _desc_only(c):
    return descriptor(c)[0]

def all_crops(img):
    cs = []
    for st in range(4):
        cs += crops(img, st)
    return cs

def split_stages(flat):
    out, i = [], 0
    for st in range(4):
        n = (IMG // STRIDES[st]) ** 2
        out.append(np.array(flat[i:i + n])); i += n
    return out

def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))

# TRiST routes fixed row bands of each 7 x 7 persistence image to the stages: short (rows 0-1) at
# stage 1, medium (rows 2-4) at stage 2, long (rows 5-6) at stages 3 and 4. Rows here are the
# persistence axis.
def band_mask(rows):
    m = np.zeros(98, bool)
    for h in range(2):
        for r in rows:
            m[h * 49 + r * 7: h * 49 + r * 7 + 7] = True
    return m
LONG = band_mask((5, 6))

def _work(args):
    img, stage = args
    return stage_descriptors(img, stage)

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    imgs = [synthetic_image(s) for s in range(6)]
    res = {"tokens_per_stage": [(IMG // s) ** 2 for s in STRIDES], "region_px": REGIONS}
    # 1. serial cost per stage
    per_stage = np.zeros(4); descs = []
    for img in imgs:
        d_img = []
        for st in range(4):
            t = time.perf_counter(); d_img.append(stage_descriptors(img, st)); per_stage[st] += time.perf_counter() - t
        descs.append(d_img)
    per_stage /= len(imgs)
    res["serial_seconds_per_image_by_stage"] = per_stage.tolist()
    res["serial_seconds_per_image"] = float(per_stage.sum())
    print("serial s/image by stage", np.round(per_stage, 3), "total", round(per_stage.sum(), 2), flush=True)
    # 1b. share of each stage's time spent inside the persistent homology call (first image)
    ph_share = []
    for st in range(4):
        cs = crops(imgs[0], st)
        t = time.perf_counter(); [cripser.computePH(c, maxdim=1) for c in cs]; tph = time.perf_counter() - t
        t = time.perf_counter(); [descriptor(c) for c in cs]; tall = time.perf_counter() - t
        ph_share.append(tph / tall)
    res["ph_call_share_of_stage_time"] = ph_share
    print("PH call share of stage time", np.round(ph_share, 2), flush=True)
    # 2. single-image latency with crops split across 2 worker processes (persistent pool), in order
    lat_serial, lat_par = [], []
    with Pool(2) as pool:
        t = time.perf_counter(); first = pool.map(_desc_only, all_crops(imgs[0]), chunksize=64); cold = time.perf_counter() - t
        same = True
        for i, img in enumerate(imgs):
            t = time.perf_counter(); flat = pool.map(_desc_only, all_crops(img), chunksize=64); lat_par.append(time.perf_counter() - t)
            same &= all(np.array_equal(a, b) for a, b in zip(split_stages(flat), descs[i]))
    for img in imgs:
        t = time.perf_counter(); [_desc_only(c) for c in all_crops(img)]; lat_serial.append(time.perf_counter() - t)
    res["single_image_latency"] = dict(serial_median=float(np.median(lat_serial)), serial_range=[float(min(lat_serial)), float(max(lat_serial))],
                                       parallel2_median=float(np.median(lat_par)), parallel2_range=[float(min(lat_par)), float(max(lat_par))],
                                       parallel2_first_call_with_pool_start=float(cold), identical=bool(same))
    print("single-image latency", {k: (np.round(v, 2) if not isinstance(v, bool) else v) for k, v in res["single_image_latency"].items()}, flush=True)
    # 3. downsampled crops at stages 3 and 4, with and without renormalizing after downsampling
    ds = {}
    for st in (2, 3):
        for f in (2, 4):
            for renorm in (False, True):
                tt = 0.0; r_all = []; r_long = []
                for i, img in enumerate(imgs):
                    t = time.perf_counter(); d = stage_descriptors(img, st, f, renorm); tt += time.perf_counter() - t
                    ref = descs[i][st]
                    r_all.append(rel(d, ref)); r_long.append(rel(d[:, LONG], ref[:, LONG]))
                key = f"stage{st + 1}|x{f}|{'renorm' if renorm else 'plain'}"
                ds[key] = dict(seconds_per_image=tt / len(imgs), speedup=float(per_stage[st] / (tt / len(imgs))),
                               relative_PI_change=float(np.mean(r_all)), relative_long_band_change=float(np.mean(r_long)))
                print(key, {k: round(v, 3) for k, v in ds[key].items()}, flush=True)
    res["downsampled"] = ds
    for f in (2, 4):
        tot = per_stage[0] + per_stage[1] + ds[f"stage3|x{f}|plain"]["seconds_per_image"] + ds[f"stage4|x{f}|plain"]["seconds_per_image"]
        res[f"whole_pipeline_speedup_downsample_x{f}"] = float(per_stage.sum() / tot)
    # reference scale, same metric as above (relative Frobenius change over a stage): a token grid shifted by one
    # token horizontally or vertically, whole descriptor and long band
    nb, nbl = [], []
    for i in range(len(imgs)):
        for st in (2, 3):
            n = IMG // STRIDES[st]; D = descs[i][st].reshape(n, n, -1)
            for A, B in ((D[:, 1:], D[:, :-1]), (D[1:], D[:-1])):
                nb.append(rel(A, B)); nbl.append(rel(A[..., LONG], B[..., LONG]))
    res["neighbor_shift_change_stages3_4"] = float(np.mean(nb)); res["neighbor_shift_change_long_band"] = float(np.mean(nbl))
    # how much of the diagrams is short-lived (persistence < 0.1), at stages 3 and 4, with and without added pixel noise
    def short_share(img):
        sh = tot = 0.0
        for st in (2, 3):
            for c in crops(img, st)[::5]:
                _, h0, h1 = descriptor(c)
                for h in (h0, h1):
                    p = h[:, 1] - h[:, 0]; sh += p[p < 0.1].sum(); tot += p.sum()
        return sh / tot
    res["share_of_total_persistence_below_0.1"] = float(np.mean([short_share(im) for im in imgs]))
    res["share_below_0.1_without_pixel_noise"] = float(np.mean([short_share(synthetic_image(s, noise=0.0)) for s in range(6)]))
    print("share of persistence in bars below 0.1", round(res["share_of_total_persistence_below_0.1"], 3),
          "without pixel noise", round(res["share_below_0.1_without_pixel_noise"], 3))
    print("neighbor shift change", round(res["neighbor_shift_change_stages3_4"], 3), "long band", round(res["neighbor_shift_change_long_band"], 3))
    print("whole-pipeline speedup", round(res["whole_pipeline_speedup_downsample_x2"], 2), round(res["whole_pipeline_speedup_downsample_x4"], 2))
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    plot(res, per_stage)

def plot(res, per_stage):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ds = res["downsampled"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar([f"Stage {i + 1}\n{res['tokens_per_stage'][i]} crops\nof {REGIONS[i]} px" for i in range(4)], per_stage, color="#2b6cb0")
    axes[0].set_ylabel("Seconds per image (one core)"); axes[0].set_title("Where the time goes", fontsize=10)
    for k, v in ds.items():
        st, f, mode = k.split("|")
        if mode == "plain":
            axes[1].scatter(v["speedup"], 100 * v["relative_PI_change"], color="#c05621", label="whole image" if k.startswith("stage3|x2") else None)
        else:
            axes[1].scatter(v["speedup"], 100 * v["relative_long_band_change"], color="#2b6cb0", marker="s", label="long band, renormalized" if k.startswith("stage3|x2") else None)
            axes[1].annotate(f"{st}, {f}", (v["speedup"], 100 * v["relative_long_band_change"]), fontsize=8, xytext=(6, -10), textcoords="offset points")
    axes[1].axhline(100 * res["neighbor_shift_change_stages3_4"], color="#c05621", ls=":", lw=1)
    axes[1].axhline(100 * res["neighbor_shift_change_long_band"], color="#2b6cb0", ls=":", lw=1)
    axes[1].text(9.9, 100 * res["neighbor_shift_change_long_band"] + 2, "long band, one token over", color="#2b6cb0", fontsize=7, ha="right")
    axes[1].text(9.9, 100 * res["neighbor_shift_change_stages3_4"] + 2, "whole image, one token over", color="#c05621", fontsize=7, ha="right")
    axes[1].legend(fontsize=7, loc="center left"); axes[1].set_ylim(0, 105); axes[1].set_xlim(2, 10)
    axes[1].set_xlabel("Speedup for that stage"); axes[1].set_ylabel("Change in persistence images (%)")
    axes[1].set_title("Downsampled crops at stages 3 and 4\n(dotted: change from shifting one token)", fontsize=10)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "cost.png"), dpi=150); plt.close()
