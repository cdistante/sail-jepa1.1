# SAIL-JEPA v1.1

**Learning bounded maneuver costs for autonomous sailing with dissipative latent dynamics**  
Cosimo Distante · Research software · [Simulation data and checkpoints](https://doi.org/10.5281/zenodo.25834284) · [MIT license](LICENSE)

How much can a learned cost change a physical controller's choice of maneuver? SAIL-JEPA v1.1 predicts the response of a simulated I-BOAT to nine rudder and wingsail-flap commands. The physical controller supplies the feasible commands and their nominal costs. A learned model ranks the alternatives within a fixed correction budget.

![I-BOAT simulation loop with a frozen encoder, a port-Hamiltonian predictor, two bounded quadratic cost heads and a rudder-then-flap decision.](docs/architecture.png)

The primary model is **PH PSD without J-PAR**. Its learned positive metric draws inspiration from Enrico Jannelli's work on symmetrization. A port-Hamiltonian transition models rotation and dissipation. The energy estimate applies to a homogeneous step with its coefficients held fixed. The separate J-PAR ablation tests explicit penalties during representation learning.

## Verify the numerical results

The quickest check needs only NumPy and one [Zenodo file](https://doi.org/10.5281/zenodo.25834284), `SAIL-JEPA-v1.1-data.zip`. Save it in a directory called `datasets` under the repository root. The following commands use Python 3.12.

```sh
git clone https://github.com/cdistante/sail-jepa1.1.git
cd sail-jepa1.1
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.2.6
mkdir -p datasets
# Place SAIL-JEPA-v1.1-data.zip in datasets/ before running this command.
python replay/run.py --data datasets/SAIL-JEPA-v1.1-data.zip
```

The [numerical replay](replay/README.md) runs 19 checks. It recomputes command decisions, support bounds, paired comparisons, ordered waypoint captures and matched roll integrals. It reads recorded outcomes and runs on a CPU.

## Run the model and refit the final stages

Download `PH_PSD_JPAR_Weights.zip` and `PH_PSD_Latent_Replay.zip` from the same record into `datasets/`. Extract them into separate directories to preserve both inventories.

```sh
python -m pip install -r requirements.txt
python -m zipfile -e datasets/PH_PSD_JPAR_Weights.zip datasets/models
python -m zipfile -e datasets/PH_PSD_Latent_Replay.zip datasets/features
export SAIL_JEPA_WEIGHTS=datasets/models/runs/sail-jpar-full-20261231/off
python -m unittest discover -s tests
python -m sail_jepa_ph.replay --weights "$SAIL_JEPA_WEIGHTS" --data datasets/features/latent --refit
```

The final command fits both ranking heads and updates the drift from 1,200 development grids for seeds 42, 43 and 44. Remove `--refit` to evaluate the supplied checkpoints directly. Add `--strict` to check bitwise equality on a compatible build. The [model guide](sail_jepa_ph/README.md) defines inputs, units and the command interface.

## How a decision is made

1. Encode 75 seconds of causal telemetry and local environmental observations.
2. Roll each held command forward in latent space for four five-second steps.
3. Fit two local quadratic corrections. Project the curvature onto the positive semidefinite cone and bound the nonconstant coefficient norm by 0.12. Training includes the correction actually applied at decision time.
4. Choose the rudder using the full grid, then select the flap within its three-command row. The [support checks](replay/checks/certificates.py) identify maneuvers that a permitted correction cannot select.

The selector expects a complete grid that has already passed external feasibility checks. The host controller handles incomplete grids and safety interventions. This research release is for simulation and numerical verification. It does not include an onboard autopilot, the complete vessel simulator, external weather or chart products, or training from raw sensor streams.

## Results to reproduce

An optimum is a command whose simulated cost is within 0.000001 of the best on its grid. Mean regret is the average excess cost of the selected command. The first two panels count three fitted models per state. The coastal panel counts only the recorded source seed.

| Command panel | States | Optima | Mean regret |
| --- | ---: | ---: | ---: |
| Initial offshore | 36 | 78 / 108 | 0.286444 |
| December offshore | 360 | 785 / 1,080 | 0.124139 |
| Coastal | 181 | 180 / 181 | 0.000039 |

On the December grids, three [SAIL-JEPA v1](https://github.com/cdistante/sail-jepa) refits attained 742 optima and 0.159890 mean regret. The 22.36% reduction in discrete regret did not imply faster navigation. In the archived six-controller comparison, v1.1 completed 25 of 30 simulated voyages and the v1 refits completed 24. Across the 24 shared finishes, v1.1 took 3.15% longer. The identity-metric and single-head comparisons were offline. No sea trials are included.

## Archive guide

| File on [Zenodo](https://doi.org/10.5281/zenodo.25834284) | Purpose |
| --- | --- |
| `SAIL-JEPA-v1.1-data.zip` | Simulation outcomes, uncertainty and sensitivity analyses, motion endpoints, certificates, and navigation records |
| `PH_PSD_JPAR_Weights.zip` | Primary model under `off`, J-PAR under `on`, and the matched-step sensitivity |
| `PH_PSD_Latent_Replay.zip` | Training, validation and evaluation features for the final model |
| `Final-Control-Weights.zip` | Offline identity, one-head and conditional drift controls |
| `Historical-Refit-Inputs.zip` | Inputs for the [earlier 45 drift fits with J-PAR](historical_refit/README.md) |

To verify all five downloads on Linux, run `(cd datasets && sha256sum -c ../docs/zenodo.sha256)`. The checksums cover the complete ZIP files. Individual archives also include inventories.

## Citation and licensing

Please cite [this software](CITATION.cff) and the associated data when using the implementation or reporting results. The [original SAIL-JEPA preprint](https://doi.org/10.48550/arXiv.2612.39384) describes v1. The v1.1 study is titled *Learning bounded maneuver costs for autonomous sailing with dissipative latent dynamics*.

Distante, C. (2026). *SAIL-JEPA v1.1: Simulated maneuver costs, voyage records and model checkpoints for autonomous sailing* (Version 1.1.0). Zenodo. [doi:10.5281/zenodo.25834284](https://doi.org/10.5281/zenodo.25834284).

The software in this repository is licensed under the [MIT License](LICENSE). The simulation data and trained parameters on Zenodo are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
