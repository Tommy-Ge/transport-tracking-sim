"""Simulate fluorescence time-lapse movies of vesicles with known ground truth.

Each movie contains a mix of two kinds of particles:
  * diffusive  - Brownian motion with diffusion coefficient D
  * directed   - motor-driven transport at speed v along a straight track, plus the same diffusion

The total number of photons each particle emits during the whole movie is fixed (a photobleaching /
phototoxicity budget), so a higher frame rate means fewer photons per frame. This is the trade-off
the exercise studies.

Imaging model (all lengths in nm inside the code):
  * PSF: 2D Gaussian, sigma = 0.21 * wavelength / NA (approximation of the Airy disk)
  * each particle's photons are integrated over square pixels (error function), not just sampled
  * motion blur: the exposure is split into sub-steps and the photons are spread along the path
  * background: constant b photons per pixel per frame
  * noise: every pixel is an independent Poisson draw (shot noise); no camera read noise

Coordinate convention (matches trackpy / scikit-image): pixel (row i, column j) has its CENTRE at
(y, x) = (i, j) in pixel units. A position of x_nm nanometres therefore corresponds to
x_px = x_nm / pixel_size - 0.5.

Usage:
  python simulate.py --fps 30                      # one movie, default parameters
  python simulate.py --fps 100 --background 20 --preview
  python simulate.py --sweep                       # all frame rates x background levels
Outputs (per condition) in data/fps{F}_bg{B}_seed{S}/:
  movie.npy     uint16 array, shape (n_frames, size, size)
  truth.csv     one row per particle per frame (ground truth)
  params.json   every parameter used, plus derived quantities
  preview.png   (with --preview) first frame and the true trajectories
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import erf


@dataclass
class Params:
    # Optics and camera
    wavelength_nm: float = 510.0       # GFP emission
    na: float = 1.4                    # oil-immersion objective
    pixel_nm: float = 65.0             # 100x objective + 6.5 um camera pixels
    size_px: int = 256                 # field of view is size_px x size_px pixels
    background: float = 5.0            # background photons per pixel per frame

    # Particles and motion
    n_particles: int = 40
    frac_directed: float = 0.5
    diffusion_um2_s: float = 0.05      # D, for both kinds of particle
    speed_um_s: float = 1.0            # v, motor-driven transport speed

    # Acquisition and photon budget
    duration_s: float = 2.0
    fps: float = 30.0
    total_photons: float = 20000.0     # photons per particle over the whole movie
    subframes: int = 5                 # sub-steps per exposure, for motion blur
    margin_px: float = 10.0            # keep starting positions away from the edges

    seed: int = 0

    # ---- derived quantities ----
    @property
    def sigma_psf_nm(self) -> float:
        return 0.21 * self.wavelength_nm / self.na

    @property
    def n_frames(self) -> int:
        return int(round(self.duration_s * self.fps))

    @property
    def dt_s(self) -> float:
        return 1.0 / self.fps

    @property
    def photons_per_frame(self) -> float:
        return self.total_photons / self.n_frames

    @property
    def field_nm(self) -> float:
        return self.size_px * self.pixel_nm

    def thompson_precision_nm(self) -> float:
        """Theoretical localisation precision (Thompson, Larson & Webb 2002), static particle.

        In Thompson's formula b is the background noise *standard deviation* per pixel. With
        Poisson background of B photons per pixel, b^2 = B, so B (not B^2) enters below.
        """
        s, a, n, B = self.sigma_psf_nm, self.pixel_nm, self.photons_per_frame, self.background
        var = (s**2 + a**2 / 12) / n + 8 * np.pi * s**4 * B / (a**2 * n**2)
        return float(np.sqrt(var))


# --------------------------------------------------------------------------------------------
# Motion
# --------------------------------------------------------------------------------------------

def simulate_paths(p: Params, rng: np.random.Generator):
    """Return sub-step positions (n_particles, n_frames, subframes, 2) in nm, and motion labels.

    Each frame's exposure lasts the whole frame interval and is split into `subframes` steps.
    Particles that reach the edge of the field are reflected (and a directed particle turns back),
    so the number of particles stays constant.
    """
    n, T, S = p.n_particles, p.n_frames, p.subframes
    dt_sub = p.dt_s / S
    D_nm2_s = p.diffusion_um2_s * 1e6
    v_nm_s = p.speed_um_s * 1e3
    L = p.field_nm
    lo, hi = 0.5 * p.pixel_nm, L - 0.5 * p.pixel_nm   # stay inside the outer pixel centres

    n_dir = int(round(n * p.frac_directed))
    directed = np.zeros(n, dtype=bool)
    directed[rng.permutation(n)[:n_dir]] = True

    margin = p.margin_px * p.pixel_nm
    pos = rng.uniform(margin, L - margin, size=(n, 2))
    theta = rng.uniform(0, 2 * np.pi, size=n)
    vel = np.where(directed[:, None], v_nm_s * np.c_[np.cos(theta), np.sin(theta)], 0.0)

    paths = np.empty((n, T, S, 2))
    step_sd = np.sqrt(2 * D_nm2_s * dt_sub)            # per axis
    for t in range(T):
        for s in range(S):
            pos = pos + vel * dt_sub + rng.normal(0.0, step_sd, size=(n, 2))
            # reflect at the walls; a directed particle reverses that velocity component
            below, above = pos < lo, pos > hi
            pos = np.where(below, 2 * lo - pos, pos)
            pos = np.where(above, 2 * hi - pos, pos)
            vel = np.where(below | above, -vel, vel)
            paths[:, t, s] = pos
    return paths, directed


# --------------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------------

def pixel_fractions(centre_nm: float, sigma_nm: float, pixel_nm: float, size: int, half: int):
    """Fraction of a 1D Gaussian that falls into each pixel of a small window around its centre.

    Returns (first_pixel_index, fractions). Pixel k covers [k*a, (k+1)*a) in nm.
    """
    k0 = int(np.floor(centre_nm / pixel_nm)) - half
    k0 = max(0, min(k0, size - (2 * half + 1)))
    edges = (k0 + np.arange(2 * half + 2)) * pixel_nm
    cdf = 0.5 * (1 + erf((edges - centre_nm) / (np.sqrt(2) * sigma_nm)))
    return k0, np.diff(cdf)


def render_movie(p: Params, paths: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Expected photon image for every frame, then Poisson noise. Returns uint16 (T, H, W)."""
    n, T, S, _ = paths.shape
    size, a, sigma = p.size_px, p.pixel_nm, p.sigma_psf_nm
    half = int(np.ceil(4 * sigma / a)) + 1          # window covers +-4 sigma plus motion within a sub-step
    w = 2 * half + 1
    photons_per_sub = p.photons_per_frame / S

    movie = np.empty((T, size, size), dtype=np.uint16)
    for t in range(T):
        expected = np.full((size, size), p.background, dtype=np.float64)
        for i in range(n):
            for s in range(S):
                x, y = paths[i, t, s]
                kx, fx = pixel_fractions(x, sigma, a, size, half)
                ky, fy = pixel_fractions(y, sigma, a, size, half)
                expected[ky:ky + w, kx:kx + w] += photons_per_sub * np.outer(fy, fx)
        movie[t] = np.minimum(rng.poisson(expected), np.iinfo(np.uint16).max)
    return movie


# --------------------------------------------------------------------------------------------
# Ground truth and output
# --------------------------------------------------------------------------------------------

def truth_table(p: Params, paths: np.ndarray, directed: np.ndarray) -> pd.DataFrame:
    """One row per particle per frame. The true position of a frame is the mean position during the
    exposure, i.e. the centre of the (motion-blurred) spot, which is what a detector should find."""
    n, T, S, _ = paths.shape
    mean_pos = paths.mean(axis=2)                       # (n, T, 2) in nm
    frame, particle = np.meshgrid(np.arange(T), np.arange(n))
    df = pd.DataFrame({
        "frame": frame.ravel(),
        "particle": particle.ravel(),
        "x_nm": mean_pos[..., 0].ravel(),
        "y_nm": mean_pos[..., 1].ravel(),
    })
    df["x_px"] = df["x_nm"] / p.pixel_nm - 0.5          # trackpy convention: pixel centre = integer
    df["y_px"] = df["y_nm"] / p.pixel_nm - 0.5
    df["motion"] = np.where(directed[df["particle"]], "directed", "diffusive")
    df["photons"] = p.photons_per_frame
    return df.sort_values(["frame", "particle"]).reset_index(drop=True)


def save_preview(out: Path, movie: np.ndarray, truth: pd.DataFrame, p: Params) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    axes[0].imshow(movie[0], cmap="gray")
    axes[0].set_title(f"Frame 0 ({p.fps:g} Hz, {p.photons_per_frame:.0f} photons/particle/frame, "
                      f"bg {p.background:g})", fontsize=9)
    axes[1].imshow(movie.max(axis=0), cmap="gray")
    for motion, colour in [("directed", "tab:orange"), ("diffusive", "tab:cyan")]:
        for _, tr in truth[truth["motion"] == motion].groupby("particle"):
            axes[1].plot(tr["x_px"], tr["y_px"], color=colour, lw=0.8)
    axes[1].set_title("Max projection + true tracks (orange = directed, cyan = diffusive)", fontsize=9)
    for ax in axes:
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(out / "preview.png", dpi=130)
    plt.close(fig)


def run(p: Params, out_root: Path, preview: bool) -> Path:
    rng = np.random.default_rng(p.seed)
    paths, directed = simulate_paths(p, rng)
    movie = render_movie(p, paths, rng)
    truth = truth_table(p, paths, directed)

    name = f"fps{p.fps:g}_bg{p.background:g}_seed{p.seed}"
    if p.subframes != 5:                       # non-default motion blur setting (e.g. the no-blur control)
        name += f"_sub{p.subframes}"
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "movie.npy", movie)
    truth.to_csv(out / "truth.csv", index=False)
    info = asdict(p) | {
        "sigma_psf_nm": p.sigma_psf_nm,
        "n_frames": p.n_frames,
        "photons_per_frame": p.photons_per_frame,
        "thompson_precision_nm": p.thompson_precision_nm(),
        "directed_step_per_frame_nm": p.speed_um_s * 1e3 * p.dt_s,
        "diffusion_rms_step_per_frame_nm": float(np.sqrt(4 * p.diffusion_um2_s * 1e6 * p.dt_s)),
    }
    (out / "params.json").write_text(json.dumps(info, indent=2))
    if preview:
        save_preview(out, movie, truth, p)

    print(f"{out.name}: {p.n_frames} frames, {p.photons_per_frame:.0f} photons/particle/frame, "
          f"theoretical precision {p.thompson_precision_nm():.1f} nm, "
          f"directed step {info['directed_step_per_frame_nm']:.0f} nm/frame")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--background", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total-photons", type=float, default=20000.0)
    ap.add_argument("--subframes", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--preview", action="store_true", help="also save preview.png")
    ap.add_argument("--sweep", action="store_true",
                    help="run every combination of fps (10, 30, 100, 300) and background (5, 20)")
    args = ap.parse_args()

    if args.sweep:
        for bg in (5.0, 20.0):
            for fps in (10.0, 30.0, 100.0, 300.0):
                p = Params(fps=fps, background=bg, seed=args.seed,
                           total_photons=args.total_photons, subframes=args.subframes)
                run(p, args.out, preview=args.preview)
    else:
        p = Params(fps=args.fps, background=args.background, seed=args.seed,
                   total_photons=args.total_photons, subframes=args.subframes)
        run(p, args.out, preview=args.preview)


if __name__ == "__main__":
    main()
