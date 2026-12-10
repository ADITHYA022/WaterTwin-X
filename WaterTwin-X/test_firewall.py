"""The AI must never read the hidden truth. Two identical runs; in one we scramble every truth-like array the twin object holds.
If the AI used them, the predictions would differ."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from pipeline import Pipeline, PollutionSource

def run(scramble):
    np.random.seed(0)          # the GP optimiser and the engine's exploration draw from numpy's global RNG: fix it so the two runs are comparable
    p = Pipeline(seed=5, weather={"wind_ms": 3, "wind_dir_deg": 80}, sources=[PollutionSource("x", "acid", 0.08, 0.3, start_min=40, end_min=300)], policy="forecast")
    if scramble:
        r = np.random.default_rng(0)
        for k in p.twin.true_fields: p.twin.true_fields[k] = r.normal(0, 99, p.twin.true_fields[k].shape)
        for k in p.twin.base_fields: p.twin.base_fields[k] = r.normal(0, 99, p.twin.base_fields[k].shape)
    for _ in range(6): p.tick()
    return p.twin.pred["do"], p.picks

a, pa = run(False); b, pb = run(True)
assert np.allclose(a, b) and pa == pb, "the AI is reading the hidden truth!"
print("firewall test passed: predictions and picks are identical with the twin's truth arrays scrambled")
