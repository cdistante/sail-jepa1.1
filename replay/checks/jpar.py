"""Recompute the J-PAR ablation at validation-selected and matched update counts."""

from io import BytesIO, StringIO
from pathlib import PurePosixPath
import csv
import zipfile

import numpy as np


SEEDS = (42, 43, 44)
PANELS = ("branches", "supplement", "coastal")


def replay(archive, commands, main):
    # The secondary study is self-contained. Locate the common prefix by its
    # matched-step choices rather than assuming a source-tree layout.
    prefix, = [PurePosixPath(n).parent for n in archive.namelist()
               if PurePosixPath(n).name == "fixed_picks.npz"]

    def arrays(path):
        return np.load(BytesIO(archive.read(str(prefix / path))), allow_pickle=False)

    def table(path):
        return list(csv.DictReader(StringIO(archive.read(str(prefix / path)).decode("utf-8-sig"))))

    for variant, folder in (("validation", ""), ("matched", "fixed/")):
        report = table("analysis/" + folder + "metrics.csv")
        with arrays("fixed_picks.npz" if folder else "picks.npz") as picks:
            for panel in PANELS:
                loss = commands[panel + "_realized_cost"].astype(float)
                source = commands[panel + "_source_seed"]
                keep = (source == 0) | (source == np.array(SEEDS)[:, None])
                for arm in ("off", "on"):
                    chosen = picks[panel + "_" + arm]
                    if arm == "on":
                        np.testing.assert_array_equal(chosen, commands[panel + "_psd"])
                    elif not folder:
                        np.testing.assert_array_equal(chosen, main[panel + "_final"])
                    regret = (loss[np.arange(len(loss)), chosen] - loss.min(axis=-1))[keep]
                    row, = [r for r in report if r["panel"] == panel and r["scope"] == "full"
                            and r["arm"] == arm and r["seed"] == "all"]
                    assert int(row["decisions"]) == len(regret)
                    assert int(row["hits"]) == (regret <= 1e-6).sum()
                    assert abs(float(row["regret"]) - regret.mean()) < 1e-12
                    print(variant, panel, arm, len(regret), row["hits"], regret.mean())

        report = table("s5/" + folder + "s5.csv")
        with arrays("s5/" + folder + "endpoints.npz") as forecast:
            left, right = forecast["pairs"].T
            np.testing.assert_array_equal(np.sort(np.r_[left, right]), np.arange(384))
            for stage in ("metric", "psd"):
                for arm in ("on", "off_fixed" if folder else "off"):
                    values = []
                    for seed in SEEDS:
                        name = f"{arm}_{stage}_{seed}_"
                        assert np.all(forecast[name + "kappa"] <= 10.0001)
                        errors = forecast[name + "mean"].astype(float) - forecast["truth"].astype(float)
                        metrics = []
                        for e in (errors, errors[right] - errors[left]):
                            metrics.extend([np.rad2deg(np.sqrt(np.mean(e[:, 3] ** 2))),
                                            32 * np.sqrt(np.mean(np.sum(e[:, :2] ** 2, axis=1)))])
                        row, = [r for r in report if r["arm"] == arm and r["stage"] == stage
                                and r["seed"] == str(seed) and r["day"] == "all"]
                        fields = ("roll_deg", "position_m", "delta_roll_deg", "delta_position_m")
                        np.testing.assert_allclose(metrics, [float(row[k]) for k in fields],
                                                   rtol=0, atol=1e-8)
                        values.append(metrics)
                    print(variant, stage, arm, "S5 mean errors", np.mean(values, axis=0))


if __name__ == "__main__":
    with zipfile.ZipFile("PH_PSD_JPAR_Numerical.zip") as archive, \
            np.load("commands.npz", allow_pickle=False) as commands, \
            np.load("v11.npz", allow_pickle=False) as main:
        replay(archive, commands, main)
