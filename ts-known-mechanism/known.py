"""When the model with the lower error has learned the wrong mechanism: a time series test with a known
answer.

Builds on Li Zhang, "Evaluating Time Series Models with Knowledge Discovery" (SDM 2025 Blue Sky track,
arXiv 2503.14869), which argues that metrics such as RMSE can rank time series models in a way that
does not match whether they captured the real mechanism, and proposes evaluating models by the
knowledge they help discover.

Simulated server telemetry with a mechanism I control:
    load_t = 20 + 0.8 * arrivals_{t-1} + 0.5 * arrivals_{t-2} + 0.3 * load_{t-1}  (+ noise)
where arrivals follow a daily cycle plus random bursts. A second signal, "fan_speed", is driven by the
load itself, in one of two sensor regimes:
  lead:        fan_t = 0.9 * load_{t+1} + noise (a timestamp skew: the log leaks the next load, noise
               included, so this regime is a deliberate leakage case)
  concurrent:  fan_t = 0.9 * load_t + noise (no leakage; fan only repeats what lagged load already says)

Two models forecast load one step ahead from lagged features:
  A. ridge regression on lagged arrivals and lagged load only (the mechanism's inputs)
  B. gradient-boosted trees on everything, including fan_speed
Evaluation:
  1. RMSE on held-out data from the same process
  2. RMSE after a firmware change puts the fan on a timer, on the SAME arrivals and load as test 1
     (paired, so only the fan changes)
  3. intervention: double the arrivals for one hour. Two versions:
     a. teacher-forced one-step response (realized post-intervention load lags given, fan frozen at its
        baseline log: a frozen-proxy stress test, not a forecast)
     b. prospective: from the state just before the intervention, roll each model forward on its own
        predictions with the planned arrivals; fan held at its baseline path, since a forecaster does
        not have future fan readings. Response = rollout(doubled) - rollout(baseline).
  4. what each model relies on: joint permutation importance per signal (all lags of a signal permuted
     together)
"""
import json, os
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
T_DAY = 288                                         # 5-minute steps

def arrivals(n, rng):
    t = np.arange(n)
    base = 50 + 30 * np.sin(2 * np.pi * (t % T_DAY) / T_DAY - np.pi / 2)
    bursts = np.zeros(n)
    for s in np.flatnonzero(rng.random(n) < 0.004):
        bursts[s:s + rng.integers(3, 15)] += rng.uniform(20, 60)
    return np.maximum(base + bursts + 5 * rng.standard_normal(n), 0)

def simulate(n, rng, arr=None):
    a = arrivals(n, rng) if arr is None else arr
    load = np.zeros(n)
    for t in range(2, n):
        load[t] = 20 + 0.8 * a[t - 1] + 0.5 * a[t - 2] + 0.3 * load[t - 1] + 4 * rng.standard_normal()
    return a, load

def fan_of(load, mode, rng):
    n = len(load)
    noise = 6 * rng.standard_normal(n)
    if mode == "lead":           # sensor tracks the next logged load (timestamp skew)
        return 0.9 * np.r_[load[1:], load[-1]] + noise
    if mode == "concurrent":     # sensor tracks the current load
        return 0.9 * load + noise
    t = np.arange(n)             # after a firmware change: fan follows a timer
    return 120 + 40 * np.sin(2 * np.pi * (t % T_DAY) / T_DAY) + noise

def features(a, load, fan, lags=3):
    """Row t uses values up to t-1 for arrivals and load; fan_speed at t-1 as logged."""
    n = len(load)
    X, names = [], []
    for k in range(1, lags + 1):
        X.append(np.r_[np.full(k, np.nan), a[:-k]]); names.append(f"arrivals_t-{k}")
    for k in range(1, lags + 1):
        X.append(np.r_[np.full(k, np.nan), load[:-k]]); names.append(f"load_t-{k}")
    for k in range(1, lags + 1):
        X.append(np.r_[np.full(k, np.nan), fan[:-k]]); names.append(f"fan_t-{k}")
    X = np.column_stack(X)
    ok = ~np.isnan(X).any(1)
    return X[ok], load[ok], names, ok

def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))

def predict_rollout(model, cols, a, load_obs, fan, start, stop, lags=3):
    """Predict load[start:stop] recursively: arrivals known, load lags from the model's own predictions
    once they fall at or after `start`, fan taken from `fan` as given."""
    L = load_obs.astype(float).copy()
    for t in range(start, stop):
        x = [a[t - k] for k in range(1, lags + 1)] + [L[t - k] for k in range(1, lags + 1)] + [fan[t - k] for k in range(1, lags + 1)]
        L[t] = model.predict(np.array(x)[cols][None, :])[0]
    return L[start:stop]

def joint_importance(model, X, y, cols, groups, rng, reps=5):
    base = rmse(y, model.predict(X[:, cols]))
    out = {}
    for g, idx in groups.items():
        if not set(idx) & set(cols):
            continue
        d = []
        for _ in range(reps):
            Xp = X.copy(); perm = rng.permutation(len(y)); Xp[:, idx] = X[perm][:, idx]
            d.append(rmse(y, model.predict(Xp[:, cols])) - base)
        out[g] = float(np.mean(d))
    return out

def run(seed, sensor):
    rng = np.random.default_rng(seed)
    a, load = simulate(T_DAY * 30, rng)
    fan = fan_of(load, sensor, np.random.default_rng(seed + 1))
    X, y, names, _ = features(a, load, fan)
    n_tr = int(0.7 * len(y))
    mech = [i for i, nm in enumerate(names) if not nm.startswith("fan")]
    allc = list(range(len(names)))
    fan_cols = [i for i, nm in enumerate(names) if nm.startswith("fan")]
    hgb = lambda: HistGradientBoostingRegressor(max_iter=300, random_state=seed)
    models = {"A": (Ridge(alpha=1.0), mech), "B_mech": (hgb(), mech), "A_all": (Ridge(alpha=1.0), allc), "B": (hgb(), allc)}
    for m, c in models.values():
        m.fit(X[:n_tr][:, c], y[:n_tr])
    coef = dict(zip([names[i] for i in mech], models["A"][0].coef_))
    out = dict(coef_A={k: float(coef[k]) for k in ["arrivals_t-1", "arrivals_t-2", "arrivals_t-3", "load_t-1", "load_t-2", "load_t-3"]})
    out["rmse_same"] = {k: rmse(y[n_tr:], m.predict(X[n_tr:][:, c])) for k, (m, c) in models.items()}
    # paired shift: same arrivals and load, fan replaced by the timer firmware
    fan_t = fan_of(load, "timer", np.random.default_rng(seed + 1))
    Xs, _, _, _ = features(a, load, fan_t)
    out["rmse_shift"] = {k: rmse(y[n_tr:], m.predict(Xs[n_tr:][:, c])) for k, (m, c) in models.items()}
    # intervention: arrivals doubled for 12 steps from s0
    a3 = arrivals(T_DAY * 3, rng)
    a3i = a3.copy(); s0 = T_DAY * 2 + 100; a3i[s0:s0 + 12] *= 2
    _, l_base = simulate(len(a3), np.random.default_rng(seed + 99), arr=a3)
    _, l_int = simulate(len(a3), np.random.default_rng(seed + 99), arr=a3i)
    f_base = fan_of(l_base, sensor, np.random.default_rng(seed + 7))
    f_int = fan_of(l_int, sensor, np.random.default_rng(seed + 7))
    start, stop = s0 + 1, s0 + 16                        # first affected load step, 15 steps
    true_resp = (l_int - l_base)[start:stop]
    Xb, _, _, okb = features(a3, l_base, f_base)
    Xi, _, _, _ = features(a3i, l_int, f_int)
    Xi_frozen = Xi.copy(); Xi_frozen[:, fan_cols] = Xb[:, fan_cols]
    rows = np.flatnonzero(okb)
    win = slice(int(np.searchsorted(rows, start)), int(np.searchsorted(rows, stop)))
    tf, pro, oor = {}, {}, {}
    hi = X[:n_tr][:, mech].max(0)
    oor["share_rows_outside_training_range"] = float(np.mean((Xi[win][:, mech] > hi).any(1)))
    for k, (m, c) in models.items():
        tf[k] = (m.predict(Xi_frozen[win][:, c]) - m.predict(Xb[win][:, c]))
        pro[k] = (predict_rollout(m, c, a3i, l_base, f_base, start, stop) - predict_rollout(m, c, a3, l_base, f_base, start, stop))
    out["intervention_true_mean"] = {"true": float(true_resp.mean())}
    out["teacher_forced_mean"] = {k: float(v.mean()) for k, v in tf.items()}
    out["teacher_forced_err"] = {k: rmse(true_resp, v) for k, v in tf.items()}
    out["prospective_mean"] = {k: float(v.mean()) for k, v in pro.items()}
    out["prospective_err"] = {k: rmse(true_resp, v) for k, v in pro.items()}
    out["inputs"] = oor
    groups = {"arrivals": [i for i, nm in enumerate(names) if nm.startswith("arr")],
              "load": [i for i, nm in enumerate(names) if nm.startswith("load")], "fan": fan_cols}
    out["importance_B"] = joint_importance(models["B"][0], X[n_tr:], y[n_tr:], allc, groups, np.random.default_rng(seed))
    out["importance_A_all"] = joint_importance(models["A_all"][0], X[n_tr:], y[n_tr:], allc, groups, np.random.default_rng(seed))
    return out

if __name__ == "__main__":
    summ = {}
    keys_out = ["coef_A", "rmse_same", "rmse_shift", "intervention_true_mean", "teacher_forced_mean", "teacher_forced_err",
                "prospective_mean", "prospective_err", "inputs", "importance_B", "importance_A_all"]
    for sensor in ["lead", "concurrent"]:
        runs = [run(s_, sensor) for s_ in range(10)]
        summ[sensor] = {}
        for key in keys_out:
            summ[sensor][key] = {k: [r[key][k] for r in runs] for k in runs[0][key]}
            print(sensor, key, {k: (round(float(np.mean(v)), 2), round(float(np.std(v)), 2)) for k, v in summ[sensor][key].items()}, flush=True)
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.2))
    keys = ["A", "B_mech", "A_all", "B"]
    lab = ["ridge,\nmechanism", "trees,\nmechanism", "ridge,\nall signals", "trees,\nall signals"]
    col = ["#2f855a", "#68d391", "#f6ad55", "#c05621"]
    for r, sensor in enumerate(["lead", "concurrent"]):
        S = summ[sensor]
        m = lambda k, s: float(np.mean(S[k][s])); e = lambda k, s: float(np.std(S[k][s]))
        for i, (k, title) in enumerate([("rmse_same", "Error, same conditions"), ("rmse_shift", "Error after fan firmware change")]):
            ax[r, i].bar(range(4), [m(k, s) for s in keys], yerr=[e(k, s) for s in keys], color=col, capsize=3)
            ax[r, i].set_xticks(range(4)); ax[r, i].set_xticklabels(lab, fontsize=7); ax[r, i].set_ylabel("RMSE, one step ahead")
            ax[r, i].set_title(f"{title} ({sensor} sensor)", fontsize=9)
        ax[r, 2].bar(range(5), [m("intervention_true_mean", "true")] + [m("prospective_mean", s) for s in keys],
                     yerr=[0] + [e("prospective_mean", s) for s in keys], color=["#2d3748"] + col, capsize=3)
        ax[r, 2].set_xticks(range(5)); ax[r, 2].set_xticklabels(["true"] + lab, fontsize=7); ax[r, 2].set_ylabel("Added load per step")
        ax[r, 2].set_title(f"Arrivals double for an hour: prospective forecast ({sensor})", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "known.png"), dpi=150); plt.close()
