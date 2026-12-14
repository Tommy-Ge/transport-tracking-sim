# Fast imaging versus reliable tracking: a simulation study of intracellular transport

Ruiyang Ge · December 2026

## Question

Fast live-cell microscopy, such as spinning-disk super-resolution microscopy at around 100 frames per second
(Hayashi & Okada, *Mol. Biol. Cell* 2015), makes it possible to follow vesicles as they move. But a fluorophore
can emit only a limited number of photons before it bleaches or damages the cell. If that budget is fixed,
imaging faster means fewer photons per frame. **At which frame rate can we still tell motor-driven
transport from diffusion, and what fails first when we image too fast?**

## Setup

- **Simulated movies with known ground truth** (`simulate.py`): 40 particles in a 16.6 µm field;
  half diffuse (D = 0.05 µm²/s), half move along straight tracks at 1 µm/s plus the same diffusion.
- **Realistic optics**: Gaussian PSF with σ = 0.21λ/NA = 76 nm (λ = 510 nm, NA = 1.4), 65 nm pixels,
  photons integrated over pixels, Poisson shot noise, uniform background of 5 or 20 photons per pixel,
  and motion blur during each exposure.
- **Fixed photon budget**: 20,000 photons per particle over 2 s, so 10, 30, 100 and 300 Hz give 1000, 333,
  100 and 33 photons per frame.
- **Analysis** (`track.py`): trackpy detection, with the threshold calibrated on noise-only frames (no ground
  truth used); linking with a search radius from physical priors; MSD fit
  MSD = c₀ + 4Dτ + v²τ² (c₀ absorbs localisation error), and a track is called directed if v > 0.5 µm/s.
- **Evaluation**: one-to-one matching to the true positions within 130 nm; 5 random seeds per condition,
  reported as mean ± SD. A control repeats every condition without motion blur.

## Results

![Main figure](figures/main.png)

| Background | Frame rate | Photons/frame | Recall | Error / theory | Coverage | Classification |
|---|---|---|---|---|---|---|
| 5 | 10 Hz | 1000 | 0.94 | 3.67 ± 0.17 | 0.87 | 0.89 ± 0.07 |
| 5 | 30 Hz | 333 | 0.94 | 1.64 ± 0.10 | 0.88 | 0.91 ± 0.04 |
| 5 | 100 Hz | 100 | 0.91 | 1.36 ± 0.03 | 0.83 | 0.86 ± 0.05 |
| 20 | 30 Hz | 333 | 0.94 | 1.47 ± 0.06 | 0.88 | 0.93 ± 0.04 |
| 20 | 100 Hz | 100 | **0.49** | 1.25 ± 0.02 | **0.06** | **0.65 ± 0.17** |
| 5 / 20 | 300 Hz | 33 | **0.04 / 0.01** | – | 0 | no tracks |

"Error / theory" is the measured localisation error divided by the Thompson et al. (2002) limit.
"Coverage" is the average fraction of the movie for which a particle is followed by one correct track.
Full tables: `results/summary.md`.

## Findings

1. **The analysis fails before the physics does.** At 100 photons per frame on the brighter background,
   localisation is still close to its theoretical limit (1.25×), yet only half of the spots are detected
   and almost no particle is followed for long (coverage 0.06). Classification then drops to 0.65 ± 0.17.
   At 33 photons per frame, almost nothing is detected. The bottleneck of fast imaging here is detection and
   linking, not localisation precision.
2. **Slower is not worse, and faster is not better, for classification.** Between 10 and 30 Hz the accuracy
   is the same within seed-to-seed variation (0.89 to 0.93). A single seed had suggested that 10 Hz was best;
   five seeds showed that this was noise.
3. **Motion blur explains about half of the excess error at 10 Hz.** Measured error at 10 Hz is 3.7× the
   theoretical limit, against 1.3 to 1.6× at 30 and 100 Hz. Removing blur lowers it to 2.2×, and directed
   particles, which move 100 nm per frame, are affected most (4.1× → 2.4×). Blur does not change
   classification (0.89 vs 0.90), because classification depends on displacements over longer times.
4. **The remaining factor of about 2 at high photon counts is unexplained.** A likely cause is the centroid
   estimator itself, for example bias towards pixel centres ("pixel locking").

## Limitations

The simulation is far cleaner than a cell: tracks are straight, particles stay in focus, there is no
photobleaching or camera read noise, particles are sparse, and motors never pause or reverse. Fast imaging
is most useful for exactly those short events, so this study cannot show its benefits. The classifier uses a
fixed speed threshold that relies on knowing the typical motor speed.

## Next steps

- Replace the centroid with a Gaussian maximum-likelihood fit and test whether the error reaches the limit.
- Add pauses and reversals, and measure how well each frame rate detects them.
- Improve detection at low photon counts (temporal filtering across frames, or a learned denoiser) and check
  whether it moves the cliff, using the same ground-truth evaluation.
- Run the same pipeline on a public particle-tracking benchmark to see which conclusions survive real data.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
for s in 0 1 2 3 4; do
  .venv/bin/python simulate.py --sweep --seed $s
  .venv/bin/python simulate.py --sweep --seed $s --subframes 1
done
.venv/bin/python track.py && .venv/bin/python analyze.py
```

## References

- Hayashi S, Okada Y. Ultrafast superresolution fluorescence imaging with spinning disk confocal microscope
  optics. *Mol. Biol. Cell* 26, 1743–1751 (2015).
- Thompson RE, Larson DR, Webb WW. Precise nanometer localization analysis for individual fluorescent probes.
  *Biophys. J.* 82, 2775–2783 (2002).
- Allan DB, Caswell T, Keim NC, van der Wel CM, Verweij RW. trackpy: fast, flexible particle-tracking toolkit.
  Zenodo.

## Acknowledgement

The code was written with the help of an AI coding assistant; the study design, parameter choices,
checks and interpretation were reviewed and run by me.
