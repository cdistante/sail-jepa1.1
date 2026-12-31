"""Refit the 45 conditional PH PSD drift controls using the three published ZIPs.

Only the training arrays are read. The final drifts and probes are used solely
as references after fitting. No held-out commands or outcomes are needed.
"""
import argparse
import copy
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

from .checkpoint import load_parent, tensor_digest
from .refit import replay
from .sail_ph_asym import asymmetric_loss, downside, regret_scale
from .sail_ph_latentcost import ContrastProbe, anchor, decode, means
from .sail_ph_pairrank import I, J, PairReadout, correction, normalized, prepare
from .sail_ph_psd import frozen_readout, geometry, projected_loss


ARMS = ("base", "extra", "filter", "both", "historical")
OFFSETS = (0, 100, 200)


def broad_extra(net, heads, x, direction, mu, batch, truth, scale, q75):
    """Apply the projected score loss with the original, broader pair weights."""
    feature = decode(net, x, direction, mu)
    u, v = (correction(frozen_readout(h, feature), batch) for h in heads)
    flap, limit, _ = geometry(batch)
    delta = torch.where(flap, v[:, I] - v[:, J], u[:, I] - u[:, J])
    base = batch.physical[:, I] - batch.physical[:, J]
    actual = truth[:, I] - truth[:, J]
    target = (actual - base).clamp(-limit, limit)
    penalty = F.smooth_l1_loss(delta/scale, target/scale, reduction="none")
    penalty = penalty + downside(base + delta, actual, scale, q75)
    return (batch.weight * penalty).sum(1).mean()


def train_factorial(seed, net, heads, training):
    """Fit 5 recipes for 3 matched streams conditional on one unchanged parent."""
    x = torch.from_numpy(training["train_x"])
    d = torch.from_numpy(training["train_direction"])
    actions, p, t = (torch.from_numpy(training["train_" + k]).double()
                     for k in ("commands", "physical_cost", "realized_cost"))
    if x.shape != (1200, 9, 199):
        raise ValueError("Unexpected development feature shape")
    config = prepare(normalized(actions), p, t)
    w = config.weight
    keep = (w > 0).any(1)
    scale = float(((t-p)[:, I] - (t-p)[:, J]).abs()[w > 0].quantile(.5))
    q75 = regret_scale(t, w)
    batch = config.rows(keep)
    x, p, t, w, d = [v[keep] for v in (x, p, t, w, d)]
    _, _, narrow = geometry(batch)
    if (len(x), int((w > 0).sum()), int((narrow > 0).sum())) != (499, 2309, 2120):
        raise ValueError("Unexpected sampling frame or comparison counts")
    core = net.low_predictor.core
    h, a, base = replay(core, x)
    drift = core.head_drift.requires_grad_(True)
    original = copy.deepcopy(drift.state_dict())
    checkpoints = {}
    for offset in OFFSETS:
        rng = seed + offset
        ids = torch.randint(len(x), (300, 24), generator=torch.Generator().manual_seed(rng + 1))[:50]
        for arm in ARMS:
            drift.load_state_dict(original)
            torch.manual_seed(rng)
            probe = ContrastProbe(x, base)
            control = copy.deepcopy(probe)
            opt = torch.optim.AdamW([{"params": drift.parameters(), "lr": 1.e-4},
                                     {"params": probe.parameters()},
                                     {"params": control.parameters()}], lr=1.e-3, weight_decay=.001)
            pairs = narrow if arm in ("filter", "both") else w
            for ix in ids:
                opt.zero_grad(set_to_none=True)
                mu = means(core, x[ix, :, :128].reshape(-1, 128).contiguous(),
                           h[ix].reshape(-1, 160), a[ix].reshape(-1, 128, 128))
                loss = asymmetric_loss(probe(x[ix], mu), p[ix], t[ix], pairs[ix], scale, q75)
                loss = loss + anchor(mu, base[ix], probe.unit)
                loss = loss + asymmetric_loss(control(x[ix], base[ix]), p[ix], t[ix], w[ix], scale, q75)
                if arm in ("both", "historical", "extra"):
                    fn = broad_extra if arm == "extra" else projected_loss
                    loss = loss + fn(net, heads, x[ix], d[ix], mu, batch.rows(ix), t[ix], scale, q75)
                loss.backward()
                for module in (drift, probe, control):
                    torch.nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            checkpoints[f"{rng}_{arm}"] = copy.deepcopy(drift.state_dict())
            if offset == 0 and arm == "historical":
                primary = {"probe": copy.deepcopy(probe.state_dict()),
                           "control": copy.deepcopy(control.state_dict()),
                           "drift": checkpoints[f"{rng}_{arm}"]}
        print(f"Seed {seed}, stream {rng} completed five conditional fits", flush=True)
    return checkpoints, primary


def check_seed(archives, seed, strict):
    """Read only explicitly named members of each archive. Leave the archives intact."""
    weights = archives / "PH_PSD_JPAR_Weights.zip"
    data = archives / "PH_PSD_Latent_Replay.zip"
    controls = archives / "Final-Control-Weights.zip"
    prefix = f"runs/sail-jpar-full-20261231/off/{seed}/"
    with TemporaryDirectory() as tmp, ZipFile(weights) as z:
        folder = Path(tmp)
        for key in ("model.pt", "predictor.pt"):
            (folder / key).write_bytes(z.read(prefix + key))
        net = load_parent(folder)
        parent = tensor_digest(net)
        predictor = hashlib.sha256((folder / "predictor.pt").read_bytes()).hexdigest()
        heads = []
        for axis in ("r", "f"):
            ck = torch.load(BytesIO(z.read(prefix + f"head_{axis}.pt")), map_location="cpu", weights_only=True)
            if (ck["axis"], ck["seed"], ck["parent"], ck["predictor_sha"]) != (axis, seed, parent, predictor):
                raise ValueError("Mismatched conditional ranking head")
            head = PairReadout()
            head.load_state_dict(ck["state_dict"], strict=True)
            heads.append(head.eval().requires_grad_(False))
    with ZipFile(data) as z, np.load(BytesIO(z.read(f"latent/train_{seed}.npz")), allow_pickle=False) as train:
        actual, primary = train_factorial(seed, net, heads, train)
    with ZipFile(controls) as z:
        ref = torch.load(BytesIO(z.read(f"factorial/drifts_{seed}.pt")), map_location="cpu", weights_only=True)
    with ZipFile(weights) as z:
        deployed = torch.load(BytesIO(z.read(prefix + "drift.pt")), map_location="cpu", weights_only=True)
    tol = {"rtol": 0., "atol": 0.} if strict else {"rtol": 1.e-4, "atol": 1.e-5}
    torch.testing.assert_close(actual, ref, **tol)
    torch.testing.assert_close(primary, {k: deployed[k] for k in primary}, **tol)
    print(f"Seed {seed} verified {len(actual)} drifts and the deployed recipe's two probes", flush=True)
    return len(actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True, help="directory containing the three ZIP files")
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), help="default runs all three parents")
    parser.add_argument("--strict", action="store_true", help="require zero numerical tolerance")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds = [args.seed] if args.seed else [42, 43, 44]
    verified = sum(check_seed(args.archives, seed, args.strict) for seed in seeds)
    print(f"Verified {verified} conditional drift fits for {len(seeds)} parent models")


if __name__ == "__main__":
    main()
