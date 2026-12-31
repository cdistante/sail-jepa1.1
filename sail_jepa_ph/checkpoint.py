"""Load the final CPU model from a single seed directory in the weights archive."""
from pathlib import Path
import hashlib

import torch

from .sail_jepa import SailJEPAConfig
from .sail_ph_model import PortHamiltonianSailJEPA
from .sail_ph_pairrank import PairReadout
from .selector_base import Selector


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_digest(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def build_predictor(seed):
    """Instantiate the studied transfer architecture before loading shared weights."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        cfg = SailJEPAConfig(min_std=.08, variance_weight=8., tactical_weight=0.)
        return PortHamiltonianSailJEPA(cfg, seed, rank=16, likelihood="metric",
                                       sigreg_weight=.1, slices=256)


def load_parent(folder):
    """Use the frozen Lite representation and the validation-selected PH predictor."""
    folder = Path(folder)
    base = _load(folder / "model.pt")
    pred = _load(folder / "predictor.pt")
    seed = base["seed"]
    if (base["training_arm"] != "slow_lite" or pred["seed"] != seed or
            pred["arm"] != "metric" or pred["parent"] != _digest(folder / "model.pt")):
        raise ValueError("Expected matched Lite and PH checkpoints without J-PAR")
    model = build_predictor(seed)
    state = {k: v for k, v in base["state_dict"].items() if not k.startswith("low_predictor.")}
    state.update({"low_predictor." + k: v for k, v in pred["state_dict"].items()})
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def load_selector(folder):
    """Load a frozen PH PSD selector. The expected folder ends in off/<seed>."""
    folder = Path(folder)
    net = load_parent(folder)
    seed = _load(folder / "model.pt")["seed"]
    parent = tensor_digest(net)
    drift = _load(folder / "drift.pt")
    if (drift["arm"], drift["seed"], drift["parent"], drift["step"]) != ("off", seed, parent, 50):
        raise ValueError("The drift update belongs to a different representation or training arm")
    heads = []
    for axis in ("r", "f"):
        ck = _load(folder / f"head_{axis}.pt")
        if ((ck["axis"], ck["seed"], ck["step"], ck["parent"]) != (axis, seed, 600, parent)
                or ck["predictor_sha"] != _digest(folder / "predictor.pt")):
            raise ValueError("Ranking head does not match the predictor")
        with torch.random.fork_rng(devices=[]):
            head = PairReadout()
        head.load_state_dict(ck["state_dict"], strict=True)
        heads.append(head.eval().requires_grad_(False))
    net.low_predictor.core.head_drift.load_state_dict(drift["drift"], strict=True)
    return Selector(net, heads)
