"""Offline checks of noiseegra/pcd.py against the paper's closed forms."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from noiseegra.pcd import mgda_direction, pcd_direction  # noqa: E402

ok = True


def check(name, cond):
    global ok
    print(("[PASS] " if cond else "[FAIL] ") + name)
    ok &= bool(cond)


rng = np.random.default_rng(0)
# K=2 closed form (Cor. 4.6)
for _ in range(50):
    g1, g2 = rng.normal(size=5), rng.normal(size=5)
    tau = rng.uniform(0, 1)
    d, _ = pcd_direction([g1, g2], tau)
    want = g1 if g2 @ g1 >= tau * (g2 @ g2) else g1 + (tau - (g2 @ g1) / (g2 @ g2)) * g2
    if not np.allclose(d, want):
        check("K=2 matches the closed form", False)
        break
else:
    check("K=2 matches the closed form (50 random cases)", True)

# K=3: feasibility and minimality against the Cramer closed form when both bind
g1 = np.array([1.0, 0.0, 0.0])
g2 = np.array([-1.0, 1.0, 0.0])
g3 = np.array([-1.0, 0.0, 1.0])
tau = 0.5
d, info = pcd_direction([g1, g2, g3], tau)
check("K=3 secondary constraints hold", all(g @ d >= tau * (g @ g) - 1e-9 for g in (g2, g3)))
n2, n3, c = g2 @ g2, g3 @ g3, g2 @ g3
D = n2 * n3 - c * c
m2 = (n3 * (tau * n2 - g2 @ g1) - c * (tau * n3 - g3 @ g1)) / D
m3 = (n2 * (tau * n3 - g3 @ g1) - c * (tau * n2 - g2 @ g1)) / D
check("K=3 both-active case equals the Cramer closed form (Cor. B.5)",
      info["active"] == (0, 1) and np.allclose(d, g1 + m2 * g2 + m3 * g3))
d, info = pcd_direction([g1, np.array([1.0, 0, 0]), np.array([0.5, 0, 0])], 0.3)
check("inactive regime returns the primary gradient", np.allclose(d, g1) and info["active"] == ())
d, info = pcd_direction([g1, np.array([0, 1.0, 0]), np.array([0, -1.0, 0])], 0.5)
check("anti-parallel secondaries fall back to the primary step", info["fallback"] and np.allclose(d, g1))
d, _ = mgda_direction([np.array([1.0, 0]), np.array([0, 1.0])])
check("MGDA min-norm of two orthogonal unit vectors is their midpoint", np.allclose(d, [0.5, 0.5], atol=1e-3))
print("all passed" if ok else "FAILURES")
sys.exit(0 if ok else 1)
