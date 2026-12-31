# Historical PH PSD + J-PAR conditional training replay

This directory contains a separate historical experiment on the representation with J-PAR. The primary SAIL-JEPA v1.1 model is described in the [main README](../README.md).

This replay reproduces the 45 final drift fits in the supplementary factorial experiment. It starts with cached training observations, three PH metric parent checkpoints and their frozen motion and ranking readouts. It contains no evaluation grids. The separate numerical supplement supplies decision outcomes.

## Run

From this directory, extract only the runs/ folder from Historical-Refit-Inputs.zip. For example, run `unzip /path/to/Historical-Refit-Inputs.zip 'runs/*'`. Keep the README.md and SHA256SUMS files that came with the repository. The tested environment used Linux x86-64, Python 3.12.3, NumPy 2.2.6 and PyTorch 2.7.1+cu126. Computation runs on the CPU, one thread per worker. No GPU is required. With these dependencies installed, the replay works offline.

```sh
python -B verify_refits.py
```

Use `python -B verify_refits.py --workers 1` to reduce peak memory. Keep Python assertions enabled. A clean environment can be provisioned with the following commands on a compatible Linux system with network access.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.2.6
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
```

The CUDA-enabled wheel identifies the original build. CPU-only builds, different processors or different numerical libraries may produce small floating-point differences. The verifier uses zero relative and absolute tolerance and reports such differences as failures. It checks all listed package files before and after the replay and leaves the reference weights intact.

## What is repeated

For each parent (42, 43 or 44), the initial probe and batch sequence use the parent seed plus 0, 100 or 200. Each of five treatments starts from the same parent drift and uses 50 updates of 24 grids. These 45 fits share three parent models. They are conditional repeats of the last training stage.

| Arm | Auxiliary loss | Additional projected loss |
| --- | --- | --- |
| base | Original pairs | Off |
| extra | Original pairs | Original pairs |
| filter | Eligible pairs | Off |
| both | Eligible pairs | Eligible pairs |
| historical | Original pairs | Eligible pairs |

The last row is the original PH PSD treatment. From 1,200 training grids, 499 contain 2,309 competitive comparisons. The tighter eligibility rule retains 2,120 comparisons. The original implementation in `scripts/sail_revision_factorial.py` reconstructs the motion features and trains the 20,608 drift parameters alongside the probe and detached diagnostic control. At offset zero it also checks the drift, probe and control against the six archived PH Asymmetric and PH PSD fits. The verifier checks all 45 fitted drifts against the stored tensor dictionaries. Success ends with `PASS`.

## Boundaries

The package omits pretraining, weather archives, navigation, held-out labels and decision replay. The original source includes separate `decide` and `--export` paths for the full research workspace. Those paths require external files and are outside this archive. Use the verifier above. Historical design files retain relative identifiers for upstream artifacts to document provenance. Only the files needed for fitting and verification are packaged.
