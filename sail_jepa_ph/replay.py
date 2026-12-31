"""Reproduce the published PH PSD selection and optionally refit the final stages."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_parent, load_selector
from .projection import project, quadratic_basis
from .refit import fit_heads, fit_drift
from .sail_ph_latentcost import decode
from .sail_ph_sequential import select


def check_refit(seed, folder, data, reference, strict):
    """Only the 1,200 development grids enter the fit. Compare parameters afterwards."""
    net = load_parent(folder)
    with np.load(data / f"train_{seed}.npz", allow_pickle=False) as z:
        x, u, p, y, d = (torch.from_numpy(z["train_" + k]) for k in
                          ("x", "commands", "physical_cost", "realized_cost", "direction"))
    if x.shape != (1200, 9, 199):
        raise ValueError("Unexpected development feature shape")
    heads = fit_heads(seed, x, u, p, y)
    probe, control = fit_drift(net, heads, seed, x, u, p, y, d)
    params = torch.load(folder / "drift.pt", map_location="cpu", weights_only=True)
    tol = {"rtol": 0., "atol": 0.} if strict else {"rtol": 1.e-4, "atol": 1.e-5}
    for actual, expected in zip(heads, reference.heads, strict=True):
        torch.testing.assert_close(actual.state_dict(), expected.state_dict(), **tol)
    for k, module in (("drift", net.low_predictor.core.head_drift),
                      ("probe", probe), ("control", control)):
        torch.testing.assert_close(module.state_dict(), params[k], **tol)
    print(f"Seed {seed} verified both 600-step heads, 50-step drift and both probes", flush=True)


@torch.inference_mode()
def score(selector, x, direction, commands, coordinates, physical):
    """Rescore one observation from its saved 135-channel latent and action inputs."""
    z = x[0, :, :128].contiguous()
    actions = x[0, :, 130:132].contiguous().unsqueeze(1).expand(-1, 4, -1)
    mu = selector.model.dynamics(z, actions).reshape(1, 9, 4, 128)
    feature = decode(selector.model.model, x, direction, mu)
    basis = quadratic_basis(coordinates)
    raw = [head(feature)[0].numpy() for head in selector.heads]
    coefficients = [project(coordinates, scores)[0] for scores in raw]
    applied = [(physical + basis @ beta) - physical for beta in coefficients]
    first, final = select(commands, physical, *applied)
    return int(first), int(final), raw, applied


def evaluate(selector, seed, data, strict):
    with np.load(data / f"eval_{seed}.npz", allow_pickle=False) as z:
        for panel, n in (("branches", 36), ("supplement", 360), ("coastal", 181)):
            def get(name):
                return z[panel + "_" + name]
            x = torch.from_numpy(get("x"))
            directions = torch.from_numpy(get("direction"))
            u, xy, p = get("commands"), get("coordinates"), get("physical_cost")
            if x.shape != (n, 9, 135):
                raise ValueError("Unexpected replay feature shape")
            results = [score(selector, x[i:i+1], directions[i:i+1], u[i], xy[i], p[i])
                       for i in range(n)]
            first, final, raw, applied = map(np.asarray, zip(*results))
            np.testing.assert_array_equal(first, get("expected_first"))
            np.testing.assert_array_equal(final, get("expected_final"))
            for k, values in (("raw", raw), ("applied", applied)):
                for j, stage in enumerate(("r", "f")):
                    ref = get(f"expected_{stage}_{k}")
                    tol = 0. if strict else 1.e-6
                    np.testing.assert_allclose(values[:, j], ref, atol=tol, rtol=0.)
            truth = get("realized_cost")
            regret = truth[np.arange(n), final] - truth.min(axis=1)
            if panel == "coastal":
                regret = regret[get("source_seed") == seed]
            yield panel, regret


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="directory with off/42 etc., ending at off")
    parser.add_argument("--data", type=Path, required=True, help="directory with train_42.npz and eval_42.npz etc.")
    parser.add_argument("--refit", action="store_true", help="also fit and compare the last two stages")
    parser.add_argument("--strict", action="store_true", help="require bit-identical scores and weights")
    parser.add_argument("--seed", type=int, choices=[42, 43, 44], help="default runs all three seeds")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    panels = {}
    seeds = [args.seed] if args.seed else [42, 43, 44]
    for seed in seeds:
        folder = args.weights / str(seed)
        selector = load_selector(folder)
        if args.refit:
            check_refit(seed, folder, args.data, selector, args.strict)
        for panel, regret in evaluate(selector, seed, args.data, args.strict):
            panels.setdefault(panel, []).append(regret)
        print(f"Seed {seed} verified 577 grids, including all coastal controls", flush=True)
    for name, rows in panels.items():
        values = np.concatenate(rows)
        print(f"{name:<12} {int((values <= 1.e-6).sum())}/{len(values)} optima, "
              f"mean regret {values.mean():.9f}")


if __name__ == "__main__":
    main()
