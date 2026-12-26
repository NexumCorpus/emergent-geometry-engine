"""Exercise the Phase 4 timing rule on synthetic traces. No training or measured runs."""
import numpy as np

from experiments.grokking.run import _first_cross, _half_step, _lead_time_summary, _smooth


def check():
    steps = np.arange(60) * 50
    delta = np.ones(len(steps))
    delta[12:20] = 0        # a transient dip that survives seven-point smoothing
    delta[40:] = 0          # a lasting change
    flat = np.ones_like(delta)
    trace = {
        "step": steps, "gromov_delta": delta, "test_acc": (steps >= 1500).astype(float),
        "train_acc": flat, "shc_test": (steps == 1100).astype(float),
        "var_forman": flat, "mean_forman": flat, "grad_norm": flat,
    }
    first = _first_cross(steps, _smooth(delta), 0.5, rising=False)
    result = _lead_time_summary(trace)
    early = _lead_time_summary({**trace, "test_acc": (steps >= 2500).astype(float)})
    stalled = _lead_time_summary({**trace, "test_acc": np.zeros_like(delta)})
    unchanged = _lead_time_summary({**trace, "gromov_delta": flat})
    # Two runs look identical through step 950. The first rebounds after
    # that point. The other stays low. A retrospective marker can move.
    persistent = delta.copy()
    persistent[20:] = 0
    def knee(values, end=len(delta)):
        return _half_step(steps[:end], values[:end], rising=False)

    cases = [
        ("same observations through step 950", np.array_equal(delta[:20], persistent[:20]), True),
        ("rebound run through step 950", knee(delta, 20), 600),
        ("persistent run through step 950", knee(persistent, 20), 600),
        ("persistent run at completion", knee(persistent), 600),
        ("first crossing", first, 600),
        ("rebound run at completion", result["delta_knee_step"], 2000),
        ("lead vs accuracy", result["delta_lead_over_grok"], -500),
        ("lead vs loss-spectrum peak", result["delta_lead_over_shc_peak"], -900),
        ("lead when accuracy rises later", early["delta_lead_over_grok"], 500),
        ("lead when accuracy never reaches threshold", stalled["delta_lead_over_grok"], None),
        ("lead vs peak in that stalled run", stalled["delta_lead_over_shc_peak"], -900),
        ("sustained change on a flat trace", unchanged["delta_knee_step"], None),
    ]
    print("Synthetic traces only. Positive lead means geometry moved earlier.")
    for name, actual, expected in cases:
        print("PASS" if actual == expected else "FAIL", name, "=", actual)
    return all(actual == expected for _, actual, expected in cases)


if __name__ == "__main__":
    raise SystemExit(0 if check() else 1)
