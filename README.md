# Trident AUV: Adaptive Inspection Planner Simulation

Simulation code for **The Trident Underwater Search and Recovery AUV** (MEC 491 Marine Robotics Final Design Project, Group 4, Stony Brook University, Fall 2026).

Trident runs a side-scan sonar lawnmower survey. When it detects a contact, it decides whether to take another close look with the magnetometer, forward-looking sonar (FLS), camera, or a second side-scan pass. Each contact holds a Bayesian belief over four classes: target, debris, rock and false alarm. Two planners decide whether another look is worth taking:

- **Energy-based:** expected information gain per kJ, with cutoff λ.
- **Deadline-aware:** expected information gain per minute. The bar rises as spare time before the surfacing deadline shrinks. Unresolved contacts can be revisited after the survey.

The two-hour single-target mission experiment compares these planners against rule-based, fixed-order and survey-then-inspect baselines. All policies fly the same simulated worlds.

## Files

| File | Purpose |
|---|---|
| `trident_adaptive_sim.py` | Core simulator (v5.3): vehicle and energy model, sensor likelihoods, detector score model, world generation, Bayesian belief update, information gain, and all policies |
| `trident_mission_2h.py` | Two-hour single-target mission: the Trident vehicle (`TRIDENT`), mission settings (`MISSION`), policy list (`POLICIES`), paired bootstrap, sweeps |
| `make_data.py` | Runs the report's evaluation (seed 7) and writes `stage_counts_seed7.json` |
| `figures.py` | Draws report Figs. 1–5 as PDF and PNG (Fig. 5 also SVG) |
| `stage_counts_seed7.json` | Outcome and stage counts from `make_data.py`, used by Figs. 2–3 |
| `test_score_model.py`, `test_mission_2h.py` | Tests: energy and time accounting, paired observations, deadlines, recovery rules, revisits |

## Requirements

- Python 3.10 or newer (tested on 3.13)
- NumPy, Matplotlib, pytest
- [Graphviz](https://graphviz.org/download/) (`dot` on the PATH), for Fig. 5 only

```
pip install -r requirements.txt
```

## Reproducing the report

**1. Run the tests** (about a minute):

```
python -m pytest -q
```

**2. Regenerate the evaluation data for Figs. 2–3** (several minutes):

```
python make_data.py
```

This runs six policies at inspection speeds of 0.6 and 1.2 m/s on 400 paired worlds each. Settings: low clutter, evaluation seed 7, recovery threshold 0.90, λ = 0.001 bits/kJ, μ0 = 0.001 bits/min (deadline-aware) and 0.0025 bits/min (deadline-aware, fixed order).

**3. Draw the figures:**

```
python figures.py
```

- **Fig. 1:** detector score distributions, from the measured U-Net results.
- **Figs. 2–3:** read from `stage_counts_seed7.json`.
- **Fig. 4:** the paired-difference values from Section IV-D are entered in `figures.py`.
- **Fig. 5:** schematic state diagram.

**Other runs:**

```
python trident_mission_2h.py --runs 400 --seed 7 --no-sweeps
```

This prints outcomes, where the target is lost (detected / logged / inspected / confident / home) and paired bootstrap confidence intervals for both clutter levels. Note:
- **Default seed:** without `--seed 7` the script uses seed 0, so the numbers won't match the report.
- **Default speed:** the inspection speed is 0.6 m/s. For 1.2 m/s, change `v_inspect` in `TRIDENT` or pass `replace(TRIDENT, v_inspect=1.2)`.

`python trident_adaptive_sim.py` runs the earlier full-survey study (multiple targets, no deadline) and writes its figures to the current folder.

## Seeds

| Seed | Use |
|---|---|
| 101 (`DEV_SEED`) | Tuning λ and μ0 |
| 7 (`EVAL_SEED`) | Reported results (held out) |

Each sortie gets its own world: object positions, clutter and detections. Sensor observations come from random streams keyed by world, contact, sensor and look number. So every policy sees the same draws for the same look, and differences between policies come from their decisions, not luck.

## What is measured and what is assumed

| Input | Source |
|---|---|
| Detector score distributions, wreck detection rate (68.1%), false-contact density (135.1 / 693.6 per km²) | Measured: U-Net trained on [AI4Shipwrecks](https://umfieldrobotics.github.io/ai4shipwrecks/) |
| Drag area (0.031 m²), net buoyancy (+4 N), dimensions | CAD model |
| Battery, sensor and thruster power | Datasheets and estimates |
| Close-look likelihoods (magnetometer, FLS, camera, side-scan re-pass) | **Assumed** |
| Debris and rock score distributions, repeat-look correlation (ρ = 0.6), dead-reckoning drift (1% of distance) | **Assumed** |
| Grasp success | Assumed to always succeed |

Absolute success rates depend on the assumed close-look likelihoods. Comparisons between policies are more reliable, because every policy flies the same worlds under the same assumptions. See the report's limitations section.

## Main results (low clutter, 400 sorties per condition)

Correct / wrong returns:

| Inspection speed | Threshold | Energy-based | Deadline-aware |
|---|---|---|---|
| 0.6 m/s | 0.90 | 0 / 0 | 15 / 0 |
| 0.6 m/s | 0.80 | 1 / 0 | 23 / 4 |
| 1.2 m/s | 0.90 | 39 / 3 | 38 / 1 |
| 1.2 m/s | 0.80 | 76 / 16 | 61 / 8 |

## Authors

Adam Joseph Perillo, Dylan Sosa, Ankush Chanda, Thomas P. DeAngelis, Stony Brook University.

## Citation

If you use this code, please cite the project report:

> A. J. Perillo, D. Sosa, A. Chanda, and T. P. DeAngelis, "The Trident Underwater Search and Recovery AUV," MEC 491 Final Design Project, Stony Brook Univ., Stony Brook, NY, USA, Dec. 2026.
