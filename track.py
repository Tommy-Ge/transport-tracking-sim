"""Detect, link and classify particles in simulated movies, and score everything against ground truth.

For every condition folder made by simulate.py (data/fps*_bg*_seed*/) this script:
  1. calibrates a detection threshold from noise-only frames (no ground truth used),
  2. detects spots with trackpy.locate and links them into tracks with trackpy.link,
  3. classifies each track as "directed" or "diffusive" from its mean-squared displacement (MSD),
  4. compares detections, tracks and classes with truth.csv.

Usage:
  python track.py                         # every condition under data/
  python track.py data/fps30_bg5_seed0    # one condition
Outputs in results/:
  metrics.csv             one row per condition (the numbers for the report)
  tracks_<condition>.csv  one row per track: true label, estimated speed, predicted label

Metric definitions (also printed in metrics.csv column names):
  recall / precision  detections matched one-to-one to true positions within MATCH_RADIUS_PX
  rmse_nm             localisation error of matched detections (both axes together), vs thompson_nm
  frac_tracks_pure    tracks with >= 80% of their matched points on one true particle
  coverage            mean over true particles of (longest pure track following it) / n_frames
  accuracy            correct directed/diffusive calls among pure tracks, at SPEED_THRESHOLD_UM_S
  auc                 threshold-free separability of the estimated speed (directed vs diffusive)
  speed_err_um_s      median |v_est - v_true| over pure tracks of directed particles
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import trackpy as tp
from scipy.optimize import linear_sum_assignment, nnls

tp.quiet()
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="No maxima survived")   # expected when photons are too few

DIAMETER_PX = 7               # odd, a little larger than the spot (PSF sigma ~1.2 px)
NOISE_QUANTILE = 0.999        # detection threshold = this quantile of spot "mass" in pure noise
MATCH_RADIUS_PX = 2.0         # a detection within 2 px (130 nm) of a true position counts as a match
PURITY = 0.8                  # a track is "pure" if >= 80% of its matched points share one true particle
SPEED_THRESHOLD_UM_S = 0.5    # classify as directed if the MSD-estimated speed exceeds this


# --------------------------------------------------------------------------------------------
# 1. Detection
# --------------------------------------------------------------------------------------------

def calibrate_minmass(p: dict, shape: tuple[int, int], n_frames: int = 20, seed: int = 12345) -> float:
    """Detection threshold from frames that contain only background + shot noise.

    In a real experiment this would come from a cell-free region of the same movie. No ground
    truth is used: we only need the background level, which is measurable.
    """
    rng = np.random.default_rng(seed)
    noise = rng.poisson(p["background"], size=(n_frames, *shape)).astype(np.uint16)
    f = tp.batch(noise, DIAMETER_PX, minmass=0, processes=1)
    return float(np.quantile(f["mass"], NOISE_QUANTILE)) if len(f) else 0.0


def detect(movie: np.ndarray, minmass: float) -> pd.DataFrame:
    return tp.batch(movie, DIAMETER_PX, minmass=minmass, processes=1)


# --------------------------------------------------------------------------------------------
# 2. Linking
# --------------------------------------------------------------------------------------------

def search_range_px(p: dict) -> float:
    """Largest plausible displacement between frames: directed step + 4 sd of diffusion + 3 sd of
    localisation error. Uses only physical prior knowledge (typical motor speed, D, photon count)."""
    dt = 1.0 / p["fps"]
    step_dir = p["speed_um_s"] * 1e3 * dt
    step_diff = 4 * np.sqrt(2 * p["diffusion_um2_s"] * 1e6 * dt)
    loc = 3 * np.sqrt(2) * p["thompson_precision_nm"]
    return max(2.0, (step_dir + step_diff + loc) / p["pixel_nm"])


def link(features: pd.DataFrame, p: dict) -> pd.DataFrame:
    if features.empty:
        return features.assign(particle=pd.Series(dtype=int))
    tracks = tp.link(features, search_range=search_range_px(p), memory=3)
    min_len = max(5, p["n_frames"] // 4)
    return tp.filter_stubs(tracks, min_len).reset_index(drop=True)


# --------------------------------------------------------------------------------------------
# 3. Matching detections to ground truth
# --------------------------------------------------------------------------------------------

def match_to_truth(features: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """One-to-one matching per frame (Hungarian algorithm), distance <= MATCH_RADIUS_PX.

    Adds columns true_particle (-1 if unmatched), dx_px, dy_px to a copy of `features`.
    """
    out = features.copy()
    out["true_particle"] = -1
    out["dx_px"] = np.nan
    out["dy_px"] = np.nan
    if out.empty:
        return out
    for frame, det in out.groupby("frame"):
        tru = truth[truth["frame"] == frame]
        d = np.hypot(det["x"].to_numpy()[:, None] - tru["x_px"].to_numpy()[None, :],
                     det["y"].to_numpy()[:, None] - tru["y_px"].to_numpy()[None, :])
        cost = np.where(d <= MATCH_RADIUS_PX, d, 1e6)
        rows, cols = linear_sum_assignment(cost)
        ok = cost[rows, cols] < 1e6
        idx = det.index[rows[ok]]
        out.loc[idx, "true_particle"] = tru["particle"].to_numpy()[cols[ok]]
        out.loc[idx, "dx_px"] = det["x"].to_numpy()[rows[ok]] - tru["x_px"].to_numpy()[cols[ok]]
        out.loc[idx, "dy_px"] = det["y"].to_numpy()[rows[ok]] - tru["y_px"].to_numpy()[cols[ok]]
    return out


# --------------------------------------------------------------------------------------------
# 4. MSD analysis and classification
# --------------------------------------------------------------------------------------------

def msd_fit(xy_nm: np.ndarray, frames: np.ndarray, dt: float):
    """Fit MSD(tau) = c0 + 4 D tau + v^2 tau^2 with non-negative coefficients.

    c0 absorbs the localisation error (4 sigma_loc^2) and motion blur; without it, noisy tracks
    would look like fast diffusion. Lags 1 .. max(3, n/4) are used, where MSD is well estimated.
    Gaps in a track (trackpy memory) are handled by computing lags in frame units.
    Returns (D in um^2/s, v in um/s).
    """
    n_lags = max(3, len(frames) // 4)
    pos = {int(f): xy for f, xy in zip(frames, xy_nm)}
    taus, msds = [], []
    for lag in range(1, n_lags + 1):
        d2 = [np.sum((pos[f + lag] - pos[f]) ** 2) for f in pos if f + lag in pos]
        if len(d2) >= 2:
            taus.append(lag * dt)
            msds.append(np.mean(d2))
    if len(taus) < 3:
        return np.nan, np.nan
    taus, msds = np.array(taus), np.array(msds)
    A = np.c_[np.ones_like(taus), 4 * taus, taus**2]
    coef, _ = nnls(A, msds)
    D_um2_s = coef[1] / 1e6
    v_um_s = np.sqrt(coef[2]) / 1e3
    return D_um2_s, v_um_s


def auc_score(scores: np.ndarray, positive: np.ndarray) -> float:
    """Probability that a random directed track has a higher speed estimate than a random
    diffusive one (Mann-Whitney U / ROC AUC). 0.5 = no separation, 1.0 = perfect."""
    pos, neg = scores[positive], scores[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def analyse_tracks(tracks: pd.DataFrame, truth: pd.DataFrame, p: dict) -> pd.DataFrame:
    labels = truth.drop_duplicates("particle").set_index("particle")["motion"]
    rows = []
    for tid, tr in tracks.groupby("particle"):
        tr = tr.sort_values("frame")
        matched = tr[tr["true_particle"] >= 0]
        if len(matched):
            counts = matched["true_particle"].value_counts()
            true_id, purity = int(counts.index[0]), counts.iloc[0] / len(tr)
        else:
            true_id, purity = -1, 0.0
        xy_nm = tr[["x", "y"]].to_numpy() * p["pixel_nm"]
        D, v = msd_fit(xy_nm, tr["frame"].to_numpy(), 1.0 / p["fps"])
        rows.append({
            "track": tid, "length": len(tr), "true_particle": true_id, "purity": purity,
            "true_motion": labels.get(true_id, "none"), "D_est_um2_s": D, "v_est_um_s": v,
            "pred_motion": "directed" if v > SPEED_THRESHOLD_UM_S else "diffusive",
        })
    return pd.DataFrame(rows)


def coverage(tracks: pd.DataFrame, per_track: pd.DataFrame, p: dict) -> float:
    """For each true particle, the fraction of the movie followed by its longest pure track."""
    pure = per_track[per_track["purity"] >= PURITY]
    best = pure.groupby("true_particle")["length"].max()
    return float(best.reindex(range(p["n_particles"]), fill_value=0).mean() / p["n_frames"])


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------

def evaluate(cond: Path, out_dir: Path) -> dict:
    p = json.loads((cond / "params.json").read_text())
    movie = np.load(cond / "movie.npy")
    truth = pd.read_csv(cond / "truth.csv")

    minmass = calibrate_minmass(p, movie.shape[1:])
    feats = match_to_truth(detect(movie, minmass), truth)

    # matched detections with the true motion type, for the motion-blur analysis (analyze.py)
    motion = truth.drop_duplicates("particle").set_index("particle")["motion"]
    matched = feats[feats["true_particle"] >= 0]
    matched.assign(motion=matched["true_particle"].map(motion))[
        ["frame", "x", "y", "true_particle", "motion", "dx_px", "dy_px"]
    ].to_csv(out_dir / f"detections_{cond.name}.csv", index=False)

    n_true = len(truth)
    tp_count = int((feats["true_particle"] >= 0).sum())
    recall = tp_count / n_true
    precision = tp_count / len(feats) if len(feats) else np.nan
    err = feats.loc[feats["true_particle"] >= 0, ["dx_px", "dy_px"]].to_numpy() * p["pixel_nm"]
    rmse_axis = float(np.sqrt(np.mean(err**2))) if len(err) else np.nan   # per-axis, comparable to Thompson

    tracks = link(feats, p)
    per_track = analyse_tracks(tracks, truth, p) if not tracks.empty else pd.DataFrame(
        columns=["track", "length", "true_particle", "purity", "true_motion", "D_est_um2_s",
                 "v_est_um_s", "pred_motion"])
    per_track.to_csv(out_dir / f"tracks_{cond.name}.csv", index=False)

    pure = per_track[(per_track["purity"] >= PURITY) & per_track["v_est_um_s"].notna()]
    is_dir = (pure["true_motion"] == "directed").to_numpy()
    accuracy = float((pure["pred_motion"] == pure["true_motion"]).mean()) if len(pure) else np.nan
    speed_err = float(np.median(np.abs(pure.loc[is_dir, "v_est_um_s"] - p["speed_um_s"]))) \
        if is_dir.any() else np.nan

    return {
        "condition": cond.name,
        "seed": p["seed"],
        "subframes": p["subframes"],
        "fps": p["fps"],
        "background": p["background"],
        "photons_per_frame": round(p["photons_per_frame"], 1),
        "thompson_nm": round(p["thompson_precision_nm"], 1),
        "minmass": round(minmass, 1),
        "recall": round(recall, 3),
        "precision": round(precision, 3),
        "rmse_nm": round(rmse_axis, 1),
        "rmse_over_thompson": round(rmse_axis / p["thompson_precision_nm"], 2),
        "n_tracks": len(per_track),
        "frac_tracks_pure": round(float((per_track["purity"] >= PURITY).mean()), 3) if len(per_track) else np.nan,
        "coverage": round(coverage(tracks, per_track, p), 3) if len(per_track) else 0.0,
        "n_classified": len(pure),
        "accuracy": round(accuracy, 3),
        "auc": round(auc_score(pure["v_est_um_s"].to_numpy(), is_dir), 3),
        "speed_err_um_s": round(speed_err, 3),
    }


def main() -> None:
    root = Path(__file__).parent
    conds = [Path(a) for a in sys.argv[1:]] or sorted((root / "data").glob("fps*_bg*_seed*"),
                                                     key=lambda c: (json.loads((c / "params.json").read_text())["background"],
                                                                    json.loads((c / "params.json").read_text())["fps"]))
    if not conds:
        sys.exit("No conditions found. Run `python simulate.py --sweep` first.")
    out_dir = root / "results"
    out_dir.mkdir(exist_ok=True)

    rows = []
    for cond in conds:
        r = evaluate(cond, out_dir)
        rows.append(r)
        print(f"{r['condition']:>20}: recall {r['recall']:.2f}  rmse {r['rmse_nm']:.0f} nm "
              f"({r['rmse_over_thompson']}x theory)  pure tracks {r['frac_tracks_pure']}  "
              f"coverage {r['coverage']:.2f}  accuracy {r['accuracy']}  AUC {r['auc']}")
    pd.DataFrame(rows).to_csv(out_dir / "metrics.csv", index=False)
    print(f"\nSaved {out_dir / 'metrics.csv'}")


if __name__ == "__main__":
    main()
