"""Recovery test of fit.py: known constants -> the model's level of every microbenchmark arm and variant (plus a
fixed floor per dispatch) -> fitted constants, which must equal the known ones.

  test_fit.py <data>   (reads the microbenchmarks' events)
"""

import sys

import fit
import inputs
import model
import predict

TRUE = {
    "cmd": {"W": 0.055, "MW": 0.10, "BW": 0.06, "PATCH": 0.035},
    "cword": 0.0042,
    "R": 2.3,
    "wait": 0.3,
    "stream": 0.0008,
    "load": {str(w): 30.0 + 2 * w for w in fit.WIDTHS},
    "lrec": {"data": 1.2, "write": 0.6, "masked": 1.5, "nop": 0.15},
    "lword": 0.001,
    "full_array": {"1": 0.0, "2": 0.0, "3": 8.0, "4": 11.5},  # none at fit.DELTA_ROWS
    "delta": 2.5,
    "entry": 6.0,
    "dist": {
        "W": {"col": 0.001, "row": 0.0022, "x": 0.0},
        "MW": {"col": 0.001, "row": 0.004, "x": 0.0001},
        "BW": {"col": 0.001, "row": 0.0023, "x": -0.00005},
    },
}
FLOOR = 50.0  # a dispatch's fixed cost outside the model (the nop); cancels in every derivation


def synthetic_levels(name):
    if name == "tile-distance":  # the corner differences fit.distance reads
        return {
            f"{part}_{kind.lower()}": TRUE["dist"][kind][c] * n * fit.TILE_DISTANCE_COMMANDS
            for kind in model.DIST_KINDS
            for part, c, n in (("col_r2", "col", 7), ("row_c0", "row", 3), ("inter", "x", 21))
        }
    doc = fit.bench_events(name)
    out = {}
    for lab, arm in doc["arms"].items():
        w = predict.width(f"microbench/{name}", lab)
        variants = sorted({d.get("variant") for d in arm["dispatch"]}, key=str)
        if len(variants) == 1:  # one variant: the level carries the arm's name, as the analysis names it
            out[lab] = predict.level(doc, lab, TRUE, w, variants[0]) + FLOOR
        else:
            for v in variants:
                out[f"{lab}:{v}"] = predict.level(doc, lab, TRUE, w, v) + FLOOR
    if name == "overlay-load":
        for w in (1, 8):
            out[f"overlay_minus_empty_w{w}"] = (out[f"ovl_w{w}:o"] - out[f"ovl_w{w}:e"]) - (
                out[f"ebase_w{w}:o"] - out[f"ebase_w{w}:e"]
            )
    return out


def pairs(got, true):
    """(derived, true) per constant, by key at every level."""
    return [p for x in true for p in pairs(got[x], true[x])] if isinstance(true, dict) else [(got, true)]


def worst_error(steps, docs, measured, verbose):
    k = fit.zero_constants()
    for step in steps:
        step(k, docs, measured)
    worst = 0.0
    for key, v in TRUE.items():
        # relative error, or absolute where |true| < 1
        errors = [abs(got - true) / max(abs(true), 1.0) for got, true in pairs(k[key], v)]
        if verbose:
            print(f"{key:10s} max relative |derived - true| = {max(errors):.2e}")
        worst = max(worst, max(errors))
    return worst


def main():
    inputs.set_folders(sys.argv[1], None)
    docs = {n: fit.bench_events(n) for n in fit.MICROBENCHMARKS}
    measured = {n: synthetic_levels(n) for n in fit.MICROBENCHMARKS}
    worst = worst_error(fit.STEPS, docs, measured, True)
    assert worst < 1e-6, worst
    # without the distance step, the other constants absorb the distances and come out wrong
    without_distance = worst_error([s for s in fit.STEPS if s is not fit.step_distance], docs, measured, False)
    assert without_distance > 1e-3, without_distance
    print(f"recovered (without the distance step: max relative error {without_distance:.2e})")


if __name__ == "__main__":
    main()
