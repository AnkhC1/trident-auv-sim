"""Stage counts and outcomes for Figs. 2-3: same tuned held-out evaluation as Fig. 4 and report Section IV-D
(seed 7, low clutter, recovery threshold 0.90, lam 0.001, deadline mu0 0.001 / 0.0025)."""
import json
from pathlib import Path
import trident_adaptive_sim as sim, trident_mission_2h as m
from dataclasses import replace
KEYS = ["adaptive", "deadline-aware", "fixed_order (gain)", "deadline-aware fixed", "rule_based", "survey, then inspect"]
rows = []
for v in (0.6, 1.2):
    out = m.run_policies(sim.with_clutter(m.MISSION, "low"), replace(m.TRIDENT, v_inspect=v), 400, m.EVAL_SEED,
                         {k: m.POLICIES[k] for k in KEYS})
    for i, k in enumerate(KEYS):
        rs = out[k]
        st = [sum(f[j] for f in (m.funnel(r, 0.9) for r in rs)) for j in range(5)]
        rows.append(dict(index=i, speed=v, policy=m.POLICIES[k][0], label=k,
                         correct=sum(r["outcome"] == "target" for r in rs), wrong=sum(r["outcome"] == "wrong" for r in rs),
                         none=sum(r["outcome"] == "none" for r in rs), stages=[int(x) for x in st]))
        print(rows[-1], flush=True)
json.dump(rows, open(Path(__file__).resolve().parent / 'stage_counts_seed7.json', 'w'), indent=1)
