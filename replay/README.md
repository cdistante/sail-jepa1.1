# Numerical replay

The replay compares SAIL-JEPA v1.1 with earlier models and isolates the roles of the learned metric, the two ranking heads and supervision through the projected cost. It also checks the navigation summaries using the archived simulation records. Python 3.10 or later and NumPy are sufficient. We verified the release with Python 3.12.14 and NumPy 2.3.5 on Linux.

## Run all 19 checks

Download `SAIL-JEPA-v1.1-data.zip` from the Zenodo record linked in the [repository README](../README.md). Run these commands from the root of the repository. Replace the sample path with the location of your download.

```sh
python -m pip install numpy==2.3.5
python replay/run.py --data /path/to/SAIL-JEPA-v1.1-data.zip
```

The example pin is for Python 3.12. On Python 3.10, install a NumPy version compatible with that interpreter. The program accepts the ZIP, the extracted folder or its `reproducibility/` subdirectory. Keep both nested ZIP files intact. When given a ZIP, the program uses a temporary directory. It only runs verification programs in this repository. Leave Python assertions enabled. No GPU, network, pickle deserialization or model checkpoint is required.

To run a subset or display the numerical detail, use the same path with an optional suite and verbosity setting.

```sh
python replay/run.py --data /path/to/SAIL-JEPA-v1.1-data.zip --suite offline --verbose
python replay/run.py --data /path/to/SAIL-JEPA-v1.1-data.zip --suite navigation --verbose
```

A successful full run ends with `19 checks passed.` A missing record, inconsistent numerical result or failed comparison produces a nonzero exit status. Check the SHA256SUMS file in the data package independently if an input was modified.

## What the checks cover

| Group | Recomputed quantities |
| --- | --- |
| Discrete control | Centered quadratic fits, positive semidefinite projection, residual screen, coefficient budget, first-stage command and second-stage flap choice at the selected rudder |
| Support | The pairwise bound and the stored coefficient witnesses or exclusion vectors for all 10,386 command stages |
| Model comparisons | Three fits of v1, the released v1 checkpoint, validation-selected and matched-update identity metrics, a capacity-matched single head and both J-PAR settings |
| Factorial experiment | 45 conditional refits across three parent seeds, two factors and the deployed training recipe, including whole-date resampling and multiplicity adjustment |
| Forecasts | 384 endpoints at 20 seconds, grouped into 192 maneuver pairs, with roll and position errors and their between-maneuver contrasts |
| Voyages | 180 simulated trajectories summarized over six-way common windows, plus waypoint and roll reconstruction for the paired 60-trajectory J-PAR study |
| Historical transfer | Depth-only and vector-screened routes, basin transits, constant-course ferry encounters and their sensitivity analyses |

## Reading the results

The 36 original and 360 December states use three seeds each. The 181 coastal states each use their recorded source seed. The released v1 checkpoint contributes one choice per state. The December grid has 785 optimal selections in 1,080 decisions for v1.1 and 742 for the three v1 refits. The corresponding mean regrets are 0.124139 and 0.159890. These choices precede any continuous optimization. Several model evaluations share each weather state.

In the six-way voyage comparison, v1.1 completes 25 of 30 attempts and visits 174 of 234 targets. The v1 refits complete 24 attempts and visit 162 targets. Elapsed time sums the 24 voyages completed by all six selectors. Roll uses the shortest observation window per matched group, including interrupted attempts. The separate two-way J-PAR analysis uses the shorter window within each pair, so its roll estimates differ. Its records overlap the six-way comparison.

The final v1.1 selector is called `off` in the voyage records and stored in `v11.npz` for the grid tests. The older `psd` selector in `commands.npz` and the harbor study includes J-PAR. In the final factorial study, `historical` identifies the deployed loss recipe refitted on parents trained without J-PAR. See the data dictionary for identifiers and units.

The replay checks numerical reductions of saved outputs. It does not retrain the models, reproduce the weather or chart products, integrate the vessel dynamics, or verify collision clearance from original map layers. Geometric checks use archived positions and interval minima. The simulation results cannot certify a navigation system for use at sea.
