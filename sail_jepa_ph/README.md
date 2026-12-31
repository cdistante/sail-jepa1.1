# PH PSD model and replay

The default selector uses SAIL-JEPA v1.1 without the two J-PAR pretraining penalties. Its positive metric is learned in the conditional port-Hamiltonian predictor. The energy estimate applies to the homogeneous map with frozen coefficients. Neither global stability nor collision avoidance follows from this property.

## Reproduce the final decisions

Use Python 3.10 or later, NumPy and CPU PyTorch. The results here were verified with Python 3.12.3, PyTorch 2.7.1 and NumPy 2.2.6. Run from the repository root after unpacking the two archives. Set the paths to their extracted directories as appropriate.

    python -m unittest discover -s tests
    SAIL_JEPA_WEIGHTS=runs/sail-jpar-full-20261231/off python -m unittest discover -s tests
    python -m sail_jepa_ph.replay --weights runs/sail-jpar-full-20261231/off --data latent
    python -m sail_jepa_ph.replay --weights runs/sail-jpar-full-20261231/off --data latent --refit --strict

The first command requires no data. The optional checkpoint test uses PH_PSD_JPAR_Weights.zip. The replay additionally requires the latent archive containing train_42.npz and eval_42.npz and the corresponding seed 43 and 44 files. Supply --seed 42 for a single fit. The default compares both action indices exactly and allows small numeric differences in scores. The stricter command verifies all score and fitted tensor values with zero tolerance, which may depend on the machine and library builds. Training uses 1,200 development grids and reads no evaluation outcomes. The refit reproduces the two heads at 600 updates each and the 50-step drift adaptation, starting from the supplied encoder and PH predictor. It leaves the original files unchanged.

| Panel | Optima | Mean regret |
| --- | ---: | ---: |
| Initial offshore | 78/108 | 0.286444307 |
| December offshore | 785/1,080 | 0.124139472 |
| Matched coastal | 180/181 | 0.000038732 |

All 577 grids are checked for each seed. Only the matching source seed enters the coastal count. The other coastal predictions are verification controls.

## Select a command

    from sail_jepa_ph import load_selector
    policy = load_selector("runs/sail-jpar-full-20261231/off/42")
    index, diagnostics = policy.select(case)
    rudder_rad, flap_rad = case["commands"][index]

The caller supplies a single normalized ObservationBatch in case["observation"], a unit north/east guide vector in direction, a complete Cartesian 9 by 2 array of rudder and flap angles in radians in commands, the corresponding normalized local coordinates in [-1, 1], nine finite physical_cost values, and a nine-element Boolean valid mask. Both actuators have a 15 degree absolute normalization scale. The nine commands must already pass the external map, dynamics and safety checks. Incomplete grids raise ValueError. An external controller must handle those cases. See tests/test_checkpoint.py for a synthetic interface example.

The observation consists of 16 telemetry packets spanning 75 seconds, a 9-channel 9 by 9 weather raster at 5 km spacing, a 3-channel 9 by 9 terrain raster at 250 m spacing, and 12 contact slots of width 8 with a validity mask. Each tensor has a leading batch dimension of one. A missing traffic feed uses ais_available=False. The paper describes these normalized inputs. The numerical replay starts after encoding and requires no raw weather products.

## Implementation guide

- sail_jepa.py defines shared encoders, physical channels, temporal targets and the observation interface. sail_slow_svreg.py implements the Lite representation stage.
- sail_port_hamiltonian.py implements the weighted Cayley map, low-rank metric, covariance propagation and both likelihoods. sail_ph_model.py uses the metric likelihood. training.py provides the PH transfer loss on normalized batches.
- sail_ph_residual.py constructs the 199 candidate features. sail_ph_pairrank.py contains the differentiable constrained fit. sail_ph_psd.py applies differential supervision through frozen readouts. refit.py fits the two heads and the final drift update.
- projection.py implements an independent eigenvalue-based deployment fit. sail_ph_sequential.py fixes the first selected rudder, then minimizes the second score over that row. selector_base.py and checkpoint.py assemble the CPU interface.

The release reproduces the last training stages and the discrete selection experiment. It does not include raw environmental archives, upstream dataset generation, the vessel simulator, global guidance or a marine safety controller. The recorded outcomes are simulated.

## Refit the 45 conditional drift controls

Keep PH_PSD_JPAR_Weights.zip, PH_PSD_Latent_Replay.zip and Final-Control-Weights.zip together in one directory. The following command reads them directly and verifies the fitted tensors without replacing any weights.

    python -m sail_jepa_ph.factorial --archives /path/to/archives --strict

Each of three frozen J-PAR-free parent models uses three matched minibatch streams and five training recipes. The four factorial cells vary supervision through the deployed quadratic projection and the narrower pair eligibility rule. The fifth recipe, internally named historical, applies the narrower rule only to the added projected term. It is the deployed v1.1 recipe. All fits share the 499 informative development grids, baseline scales, pretrained heads and anchoring loss. The archived final tensors are loaded only after training. The program checks 45 drifts plus the two training probes for each deployed seed. It reads no evaluation cases. These are conditional refits of the drift, not 45 independent full-model fits. Supply --seed 42 to verify just one parent or omit --strict to allow small floating-point differences.
