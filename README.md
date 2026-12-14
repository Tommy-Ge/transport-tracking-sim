# transport-tracking-sim

How fast can you image before you lose track of what a vesicle is doing?

This project simulates fluorescence time-lapse movies of intracellular transport with known ground truth,
then detects, tracks and classifies the particles (motor-driven vs diffusive) to see what fails first as the
frame rate rises under a fixed photon budget.

![Main figure](figures/main.png)

**Main findings** (5 random seeds per condition; details in [REPORT.md](REPORT.md)):

- **The analysis fails before the physics does.** At 100 photons per frame on a bright background,
  localisation is within 1.25× of the theoretical limit, but only half the spots are detected, tracks
  break (coverage 0.06), and directed/diffusive classification drops from about 0.9 to 0.65.
- **10 Hz and 30 Hz classify equally well** (0.89–0.93 accuracy).
- **Motion blur explains about half of the excess localisation error at 10 Hz** (3.7× → 2.2× the
  theoretical limit in a no-blur control) but does not affect classification.

## Files

| File | What it does |
|---|---|
| `simulate.py` | Movies with a Gaussian PSF (λ = 510 nm, NA = 1.4), 65 nm pixels, Poisson noise, motion blur and a fixed photon budget; writes the true positions |
| `track.py` | trackpy detection (threshold calibrated on noise-only frames), linking, MSD-based classification, and scoring against ground truth |
| `analyze.py` | Aggregates seeds, runs the motion-blur check, draws `figures/main.png`, writes `results/summary.md` |
| `REPORT.md` | One-page write-up: question, setup, results, limitations, next steps |

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
for s in 0 1 2 3 4; do
  .venv/bin/python simulate.py --sweep --seed $s                 # with motion blur
  .venv/bin/python simulate.py --sweep --seed $s --subframes 1   # no-blur control
done
.venv/bin/python track.py      # about 4 minutes
.venv/bin/python analyze.py
```

The simulated movies (about 2.2 GB) are not stored in the repository; the commands above regenerate them
exactly (fixed seeds).

## License

MIT
