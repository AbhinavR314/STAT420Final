"""Counterfactual quantities for both team DAGs.

DAG 1 adjusts for promotion and approval. The catalog is a cause of order
channel only, so it is not in the adjustment set.

DAG 2 also lets financial stability cause the catalog, so the catalog is a
confounder and enters the adjustment set.

The effect on the treated follows the lecture formula. Natural effects use a
cleared down payment as the mediator between order channel and shipping, and
the lecture's reverse indirect effect, so ATE = NDE - NIE_rev.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "journeys.parquet"
OUT = Path(__file__).resolve().parent
JOINT = ["V1", "V2", "V3", "X", "M", "Y"]


def load_sample() -> pd.DataFrame:
    cols = [
        "start_ts",
        "last_ts",
        "n_order_shipped",
        "step_place_order_web",
        "step_place_order_phone",
        "step_application_web_approved",
        "step_application_phone_approved",
        "step_promotion_created",
        "step_catalog_mail",
        "step_catalog_email_experian",
        "step_account_downpaymentcleared",
    ]
    df = pd.read_parquet(PARQUET, columns=cols)
    web = df["step_place_order_web"]
    phone = df["step_place_order_phone"]
    ordered = web.notna() | phone.notna()
    both_order = web.notna() & phone.notna()
    order_step = np.where(
        web.notna() & phone.notna(),
        np.minimum(web, phone),
        np.where(web.notna(), web, phone),
    )
    ordering = np.where(web.notna() & (phone.isna() | (web < phone)), 1, 0)

    aw = df["step_application_web_approved"]
    ap = df["step_application_phone_approved"]
    both_approval = aw.notna() & ap.notna()
    approval_step = np.where(
        aw.notna() & ap.notna(),
        np.minimum(aw, ap),
        np.where(aw.notna(), aw, ap),
    )
    approval = np.where(aw.notna() & (ap.isna() | (aw < ap)), 1, 0)

    catalog_step = np.fmin(
        df["step_catalog_mail"].to_numpy(),
        df["step_catalog_email_experian"].to_numpy(),
    )
    data_end = df["last_ts"].max()
    days_inactive = (data_end - df["last_ts"]).dt.total_seconds() / 86400
    shipped = df["n_order_shipped"].to_numpy() > 0
    ongoing = (~shipped) & (days_inactive.to_numpy() < 60)

    out = pd.DataFrame(
        {
            "start_ts": df["start_ts"],
            "X": ordering.astype(int),
            "Y": shipped.astype(int),
            "V1": (
                df["step_promotion_created"].notna()
                & (df["step_promotion_created"].to_numpy() < order_step)
            ).astype(int),
            "V2": approval.astype(int),
            "V3": (pd.notna(catalog_step) & (catalog_step < order_step)).astype(int),
            "M": (
                df["step_account_downpaymentcleared"].notna()
                & (df["step_account_downpaymentcleared"].to_numpy() > order_step)
            ).astype(int),
            "ordered": ordered.to_numpy(),
            "both_order": both_order.to_numpy(),
            "both_approval": both_approval.to_numpy(),
            "has_approval": (aw.notna() | ap.notna()).to_numpy(),
            "approval_before": pd.notna(approval_step) & (approval_step < order_step),
            "ongoing": ongoing,
        }
    )
    keep = (
        out["ordered"]
        & ~out["both_order"]
        & ~out["ongoing"]
        & out["has_approval"]
        & out["approval_before"]
        & ~out["both_approval"]
        & (out["start_ts"] < "2023-07-01")
    )
    return out.loc[keep, ["X", "Y", "V1", "V2", "V3", "M"]].reset_index(drop=True)


def joint_counts(sample: pd.DataFrame) -> pd.Series:
    return sample.groupby(JOINT, observed=True).size()


def _frame(counts: pd.Series) -> pd.DataFrame:
    return counts.rename("n").reset_index()


def _key(key):
    return key if isinstance(key, tuple) else (key,)


def effect_on_groups(counts: pd.Series, z_cols: list[str]) -> dict[str, float]:
    """TV, ATE, ETT among web orders, and the effect among phone orders."""
    frame = _frame(counts)
    grouped = frame.groupby(z_cols + ["X"], observed=True)
    rows = []
    for key, part in grouped:
        key = _key(key)
        rows.append(
            {
                **dict(zip(z_cols + ["X"], key)),
                "n": int(part["n"].sum()),
                "ship": float(np.average(part["Y"], weights=part["n"])),
            }
        )
    cell = pd.DataFrame(rows)
    wide_n = cell.pivot_table(index=z_cols, columns="X", values="n", fill_value=0, observed=True)
    wide_y = cell.pivot_table(index=z_cols, columns="X", values="ship", observed=True)
    n_z = wide_n.sum(axis=1)
    pz = n_z / n_z.sum()
    pz_web = wide_n[1] / wide_n[1].sum()
    pz_phone = wide_n[0] / wide_n[0].sum()
    gap = wide_y[1] - wide_y[0]

    def wmean(values: pd.Series, weights: pd.Series) -> float:
        return float(np.average(values.to_numpy(), weights=weights.to_numpy()))

    n_web = int(wide_n[1].sum())
    n_phone = int(wide_n[0].sum())
    ey1_web = float(np.average(wide_y[1], weights=wide_n[1]))
    ey0_phone = float(np.average(wide_y[0], weights=wide_n[0]))
    return {
        "tv": ey1_web - ey0_phone,
        "ate": wmean(gap, pz),
        "ett": wmean(gap, pz_web),
        "etu": wmean(gap, pz_phone),
        "ey1": wmean(wide_y[1], pz),
        "ey0": wmean(wide_y[0], pz),
        "ey1_phone": wmean(wide_y[1], pz_phone),
        "ey0_phone": ey0_phone,
        "ey0_web": wmean(wide_y[0], pz_web),
        "ey1_web": ey1_web,
        "p_web": n_web / (n_web + n_phone),
        "n": n_web + n_phone,
        "n_phone": n_phone,
        "n_web": n_web,
    }


def _outcome_cells(counts: pd.Series, z_cols: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    frame = _frame(counts)
    rows = []
    for key, part in frame.groupby(z_cols + ["X", "M"], observed=True):
        key = _key(key)
        rows.append(
            {
                **dict(zip(z_cols + ["X", "M"], key)),
                "n": int(part["n"].sum()),
                "ship": float(np.average(part["Y"], weights=part["n"])),
            }
        )
    cell = pd.DataFrame(rows).set_index(z_cols + ["X", "M"])
    n_z = frame.groupby(z_cols, observed=True)["n"].sum()
    pz = n_z / n_z.sum()
    return cell, pz


def nested_mean(counts: pd.Series, z_cols: list[str], x_prime: int, x_med: int) -> dict[str, float]:
    """Nested counterfactual mean, with bounds where a cross-world cell is empty.

    An empty (X=x_prime, M=m, Z=z) cell contributes its probability weight times
    an unknown shipment rate in [0, 1]. The point estimate fills that rate with
    the shipment rate at the same mediator value on the channel that supplies
    the mediator distribution, which is the nearest observed comparison.
    """
    cell, pz = _outcome_cells(counts, z_cols)
    known = 0.0
    missing_weight = 0.0
    filled = 0.0
    holes = []
    for key, w in pz.items():
        key = _key(key)
        med = []
        for m in (0, 1):
            loc = key + (x_med, m)
            if loc in cell.index:
                med.append((m, float(cell.loc[loc, "n"])))
        mass = sum(n for _, n in med)
        if mass == 0:
            holes.append({"z": key, "reason": "no mediator source"})
            continue
        for m, n_med in med:
            p = n_med / mass
            weight = float(w) * p
            loc = key + (x_prime, m)
            if loc in cell.index:
                known += weight * float(cell.loc[loc, "ship"])
                filled += weight * float(cell.loc[loc, "ship"])
                continue
            source = key + (x_med, m)
            fill = float(cell.loc[source, "ship"])
            filled += weight * fill
            missing_weight += weight
            holes.append(
                {
                    "z": key,
                    "x_prime": x_prime,
                    "x_med": x_med,
                    "m": m,
                    "weight": weight,
                    "fill": fill,
                }
            )
    return {
        "low": known,
        "high": known + missing_weight,
        "filled": filled,
        "missing_weight": missing_weight,
        "holes": holes,
    }


def natural_effects(counts: pd.Series, z_cols: list[str]) -> dict[str, float | list]:
    pieces = {
        "0m0": nested_mean(counts, z_cols, 0, 0),
        "1m0": nested_mean(counts, z_cols, 1, 0),
        "1m1": nested_mean(counts, z_cols, 1, 1),
        "0m1": nested_mean(counts, z_cols, 0, 1),
    }
    mu = {name: part["filled"] for name, part in pieces.items()}
    nde = mu["1m0"] - mu["0m0"]
    nie_rev = mu["1m0"] - mu["1m1"]
    frame = _frame(counts)
    m_x = frame.groupby("X").apply(lambda d: np.average(d["M"], weights=d["n"]), include_groups=False)
    holes = [hole for part in pieces.values() for hole in part["holes"]]
    return {
        "mu_0m0": mu["0m0"],
        "mu_1m0": mu["1m0"],
        "mu_1m1": mu["1m1"],
        "mu_0m1": mu["0m1"],
        "nde": nde,
        "nie_rev": nie_rev,
        "nie_forward": -nie_rev,
        "ate_from_paths": nde - nie_rev,
        "nde_low": pieces["1m0"]["low"] - pieces["0m0"]["high"],
        "nde_high": pieces["1m0"]["high"] - pieces["0m0"]["low"],
        "nie_rev_low": pieces["1m0"]["low"] - pieces["1m1"]["high"],
        "nie_rev_high": pieces["1m0"]["high"] - pieces["1m1"]["low"],
        "missing_weight": float(sum(part["missing_weight"] for part in pieces.values())),
        "n_holes": len(holes),
        "p_m_phone": float(m_x.loc[0]),
        "p_m_web": float(m_x.loc[1]),
        "holes": holes,
    }


def stratum_table(counts: pd.Series, z_cols: list[str]) -> pd.DataFrame:
    frame = _frame(counts)
    rows = []
    for key, part in frame.groupby(z_cols + ["X"], observed=True):
        key = _key(key)
        rows.append(
            {
                **dict(zip(z_cols + ["X"], key)),
                "n": int(part["n"].sum()),
                "ship": float(np.average(part["Y"], weights=part["n"])),
                "cleared": float(np.average(part["M"], weights=part["n"])),
            }
        )
    return pd.DataFrame(rows).sort_values(z_cols + ["X"])


def mediator_cells(counts: pd.Series, z_cols: list[str]) -> pd.DataFrame:
    frame = _frame(counts)
    g = frame.groupby(z_cols + ["X", "M"], observed=True)["n"].sum().rename("n").reset_index()
    return g.sort_values(z_cols + ["X", "M"])


def bootstrap(counts: pd.Series, z_cols: list[str], B: int = 400, seed: int = 420) -> pd.DataFrame:
    n = int(counts.sum())
    p = counts.to_numpy() / n
    index = counts.index
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(B):
        draw = pd.Series(rng.multinomial(n, p), index=index)
        draw = draw[draw > 0]
        nat = natural_effects(draw, z_cols)
        nat.pop("holes", None)
        rows.append({**effect_on_groups(draw, z_cols), **nat})
    return pd.DataFrame(rows)


def summarize(point: dict, boot: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    rows = []
    for name in names:
        draws = boot[name].to_numpy()
        est = float(point[name])
        lo, hi = np.quantile(draws, [0.025, 0.975])
        rows.append(
            {
                "quantity": name,
                "estimate": est,
                "ci_low": float(2 * est - hi),
                "ci_high": float(2 * est - lo),
                "boot_se": float(draws.std(ddof=1)),
            }
        )
    return pd.DataFrame(rows)


QUANTITIES = [
    "tv",
    "ate",
    "ett",
    "etu",
    "ey1",
    "ey0",
    "ey1_phone",
    "ey0_phone",
    "ey0_web",
    "ey1_web",
    "nde",
    "nie_rev",
    "nie_forward",
    "ate_from_paths",
    "mu_0m0",
    "mu_1m0",
    "mu_1m1",
    "mu_0m1",
    "p_m_phone",
    "p_m_web",
    "nde_low",
    "nde_high",
    "nie_rev_low",
    "nie_rev_high",
    "missing_weight",
    "n_holes",
]


def main() -> None:
    sample = load_sample()
    counts = joint_counts(sample)
    specs = {"dag1": ["V1", "V2"], "dag2": ["V1", "V2", "V3"]}
    payload = {
        "n": int(len(sample)),
        "means": {k: float(v) for k, v in sample.mean(numeric_only=True).items()},
    }
    frames = []
    for name, z_cols in specs.items():
        point = {**effect_on_groups(counts, z_cols), **natural_effects(counts, z_cols)}
        holes = point.pop("holes")
        boot = bootstrap(counts, z_cols)
        table = summarize(point, boot, QUANTITIES)
        table.insert(0, "dag", name)
        frames.append(table)
        stratum_table(counts, z_cols).to_csv(OUT / f"strata_{name}.csv", index=False)
        mediator_cells(counts, z_cols).to_csv(OUT / f"cells_{name}.csv", index=False)
        payload[name] = {k: float(v) for k, v in point.items()}
        payload[name + "_holes"] = [
            {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in hole.items()} for hole in holes
        ]
    results = pd.concat(frames, ignore_index=True)
    results.to_csv(OUT / "results.csv", index=False)
    (OUT / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    text = f"n = {len(sample)}\n{sample.mean(numeric_only=True).round(4).to_string()}\n\n"
    text += results.round(4).to_string(index=False) + "\n"
    (OUT / "results.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
