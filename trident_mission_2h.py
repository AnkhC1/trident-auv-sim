"""
Trident AUV - two-hour single-target mission experiment
MEC 491 Marine Robotics, Fall 2026

One specified object (0.25-0.5 m) somewhere in the 500 x 500 m box. A sortie succeeds when the
vehicle recovers that object and surfaces at the launch point within 120 min, with the 20%
battery reserve intact. The sortie ends at the first recovery (right or wrong object), or when
time or energy says go home. Every policy flies the same worlds with the same keyed observation
draws (paired comparison).

Vehicle: final faired configuration (CAD, 2026-11-26), see claude/mission_experiment_spec.md.
Run:  python trident_mission_2h.py [--runs N] [--seed S]
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace
import trident_adaptive_sim as sim

RHO, G = 1025.0, 9.81

# ----------------------------------------------------------------------------
# Thrusters (Blue Robotics). 5S pack, 18.5 V nominal; T200s throttle-capped to behave as at 16 V.
# ----------------------------------------------------------------------------
def t200_W(thrust_N, tunnel_loss=1.15):
    """Electrical power of one tunnel T200 for a given thrust. Power law through two points:
    full throttle 5.25 kgf / 390 W at 16 V (datasheet) and ~22.5 g/W at 0.65 kgf (estimate from
    the low-throttle efficiency). Tunnel losses: 15% more thrust needed. Placeholder fit; replace
    with the Blue Robotics T200 performance data when available."""
    kgf = abs(thrust_N) * tunnel_loss / G
    n = np.log(390 / (0.65 / 0.0225)) / np.log(5.25 / 0.65)
    return float((0.65 / 0.0225) * (kgf / 0.65) ** n) if kgf > 0 else 0.0

NET_BUOY_N = 4.0          # trimmed in CAD (foam cut), payload released on power loss
PAYLOAD_WET_N = 20.0      # Table II maximum target (3 kg, <= 20 N in water); conservative for every object
V_VERT = 0.3              # m/s powered descent/ascent
PLAN_AREA, CD_HEAVE = 0.61, 0.8   # CAD plan area; finite cylinder in cross-flow
heave_drag = 0.5 * RHO * CD_HEAVE * PLAN_AREA * V_VERT ** 2

def vertical_pair_W(net_down_N):
    """Two vertical tunnel T200s sharing a vertical force."""
    return 2 * t200_W(net_down_N / 2)

hold_W = vertical_pair_W(NET_BUOY_N)                       # push down against +4 N
carry_W = vertical_pair_W(PAYLOAD_WET_N - NET_BUOY_N)      # push up: object makes it 16 N heavy

TRIDENT = sim.AUV(
    length=2.0, diameter=0.32,
    CdA=0.031, eta=0.35,              # CAD drag build-up; in-line stern T500
    hotel_W=20.0,                     # nav/MCU/IMU/pressure/comms 6 + DVL 4 + Orin NX base 10
    hover_W=10.0,                     # surge thrust holding station into the current (~4 N)
    battery_Wh=2520.0, reserve=0.20,  # two 1.26 kWh packs
    v_survey=1.5, v_inspect=0.6, turn_rate_deg=10.0,
    sensor_W={"sss": 15.0, "fls": 20.0, "mag": 1.5, "camera": 32.0,   # camera 2 W + two 15 W lights
              "gpu_light": 5.0, "gpu_heavy": 15.0},                   # Orin NX 15 / 25 W modes above base
    hold_W=hold_W,
    v_vert=V_VERT,
    descend_W=vertical_pair_W(heave_drag + NET_BUOY_N),
    ascend_W=vertical_pair_W(max(heave_drag - NET_BUOY_N, 0.0)),
    payload_W=carry_W - hold_W,
    ascend_payload_W=vertical_pair_W(heave_drag + PAYLOAD_WET_N - NET_BUOY_N),
)

MISSION = replace(
    sim.Config(),
    counts=(1, 6, 10),               # one specified object; debris and rocks as before
    obj_L_range=(0.25, 0.50),        # Table II target size, drawn per contact (all classes)
    altitude=10.0,                   # report Table II
    current=(0.0, 0.5),              # design current along the lanes
    depth=40.0,                      # 50 m site, survey at 10 m altitude
    settle_s=60.0,                   # DVL power-on and lock
    deadline_s=120 * 60.0,           # launch to surface
    time_reserve_s=10 * 60.0,        # Table I operational contingency
    end_on_recover=True,
    recover_s=600.0,                 # grasp + verify (assumed to succeed)
    recover_extra_W=10.0 + 32.0 + 15.0,  # gripper + camera/lights + heavy inference
    current_on_legs=True,            # detours, looks, transits and the return also fight the current
    inspect_dz=7.0,                  # survey at 10 m altitude, inspect and grasp from ~3 m
    lam=0.001,                       # tuned on dev seed 101 (0.0005 / 0.001 / 0.002), v_inspect 1.2 m/s
)
DEV_SEED, EVAL_SEED = 101, 7         # tune on DEV_SEED, report on EVAL_SEED (fresh worlds)

POLICIES = {  # label: (strategy, config changes)
    "adaptive": ("adaptive", {}),
    "fixed_order (gain)": ("fixed_order", {}),
    "fixed_order (conf.)": ("fixed_order", {"fixed_use_gain": False}),
    "rule_based": ("rule_based", {}),
    "inspect_all": ("inspect_all", {}),
    "survey, then inspect": ("survey_then_inspect", {}),
    "survey, then adaptive": ("survey_then_adaptive", {}),
    "adaptive + revisit": ("adaptive_revisit", {}),
    "fixed_order + revisit": ("fixed_revisit", {}),
    "deadline-aware": ("deadline", {"mu0": 0.001}),              # mu0 tuned on DEV_SEED
    "deadline-aware fixed": ("deadline_fixed", {"mu0": 0.0025}),
    "bits/min, flat": ("deadline", {"mu0": 0.01, "deadline_scarcity": False}),  # dev seed, low clutter only
}
COLORS = {"adaptive": "#1b9e77", "fixed_order (gain)": "#e7298a", "fixed_order (conf.)": "#f4a6c9",
          "rule_based": "#66a61e", "inspect_all": "#7570b3", "survey, then inspect": "#e6ab02",
          "survey, then adaptive": "#a6761d", "adaptive + revisit": "#0b5d48",
          "fixed_order + revisit": "#9e1764", "deadline-aware": "#1f78b4", "deadline-aware fixed": "#a6cee3",
          "bits/min, flat": "#6a3d9a"}


def run_policies(cfg, auv, n_runs, seed, policies=POLICIES):
    """Same worlds for every policy (worlds depend on cfg's world fields only)."""
    out = {p: [] for p in policies}
    for run_ss in np.random.SeedSequence(seed).spawn(n_runs):
        world_ss, _ = run_ss.spawn(2)
        world = sim.make_world(np.random.default_rng(world_ss), cfg, auv)
        detected = next(e["detected"] for e in world["events"] if e["cls"] == sim.TARGET)
        for p, (strategy, kw) in policies.items():
            r = sim.run_mission(strategy, world, auv, replace(cfg, **kw))
            r["target_detected"] = detected
            out[p].append(r)
    return out


def funnel(r, conf):
    """Where the specified object was lost: detected -> logged -> inspected -> confident -> home."""
    t = next((c for c in r["results"] if c["true"] == sim.TARGET), None)
    return (r["target_detected"], t is not None, t is not None and sum(t["used"].values()) > 0,
            t is not None and t["belief"][sim.TARGET] >= conf, r["outcome"] == "target")


def rate(runs, outcome):
    return np.mean([r["outcome"] == outcome for r in runs])


def boot_diff(a, b, B=4000, rng=np.random.default_rng(0)):
    """Paired bootstrap mean and 95% CI of a - b."""
    d = np.asarray(a, float) - np.asarray(b, float)
    i = rng.integers(0, len(d), (B, len(d)))
    return d.mean(), *np.percentile(d[i].mean(1), [2.5, 97.5])


def summarize(out, label="", m_conf=0.9):
    print(f"\n{label}")
    t_plan = (MISSION.deadline_s - MISSION.time_reserve_s) / 60
    print(f"  {'policy':<23}{'success':>8}{'wrong':>7}{'no ID':>7}{'time min':>10}{'unused min':>11}{'energy Wh':>11}"
          f"{'coverage':>10}{'t(success) min':>16}")
    for p, runs in out.items():
        ts = [r["surface_s"] / 60 for r in runs if r["outcome"] == "target"]
        t = np.mean([r['surface_s'] for r in runs]) / 60
        print(f"  {p:<23}{rate(runs, 'target'):>8.3f}{rate(runs, 'wrong'):>7.3f}{rate(runs, 'none'):>7.3f}"
              f"{t:>10.1f}{t_plan - t:>11.1f}{np.mean([r['energy_Wh'] for r in runs]):>11.0f}"
              f"{np.mean([r['coverage'] for r in runs]):>10.3f}{(np.mean(ts) if ts else np.nan):>16.1f}")
    print("  where the object is lost (fraction of sorties): detected / logged / inspected / P>=conf / home")
    for p, runs in out.items():
        f = np.mean([funnel(r, m_conf) for r in runs], axis=0)
        print(f"    {p:<23}" + " / ".join(f"{x:.3f}" for x in f))
    ref = out["adaptive"]
    print("  adaptive minus each policy (paired bootstrap 95% CI): success | wrong-object")
    for p, runs in out.items():
        if p == "adaptive":
            continue
        s = boot_diff([r["outcome"] == "target" for r in ref], [r["outcome"] == "target" for r in runs])
        w = boot_diff([r["outcome"] == "wrong" for r in ref], [r["outcome"] == "wrong" for r in runs])
        print(f"    vs {p:<22} {s[0]:+.3f} [{s[1]:+.3f},{s[2]:+.3f}] | {w[0]:+.3f} [{w[1]:+.3f},{w[2]:+.3f}]")


def plot_outcomes(res, fname="fig_mission_2h_outcomes.png"):
    """Stacked outcome fractions per policy, one panel per clutter scenario."""
    fig, axes = plt.subplots(1, len(res), figsize=(6.5 * len(res), 3.8), sharey=True)
    for ax, (clutter, out) in zip(np.atleast_1d(axes), res.items()):
        pols = list(out)
        y = np.arange(len(pols))
        succ = np.array([rate(out[p], "target") for p in pols])
        wrong = np.array([rate(out[p], "wrong") for p in pols])
        none = np.array([rate(out[p], "none") for p in pols])
        ax.barh(y, succ, color=[COLORS[p] for p in pols], label="right object home in time")
        ax.barh(y, wrong, left=succ, color="#d62728", label="wrong object")
        ax.barh(y, none, left=succ + wrong, color="#dddddd", label="nothing identified")
        for yi, s_ in zip(y, succ):
            ax.text(0.99, yi, f"success {s_:.3f}", va="center", ha="right", fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels(pols, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(f"{clutter} clutter", fontsize=10)
        ax.set_xlabel("Fraction of sorties")
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Two-hour single-target sortie (one 0.25-0.5 m object, 500 x 500 m box)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)


SWEEPS = {  # name: (config field, values); main-case values marked in the printout
    "target detection P": ("p_detect", [(p, 0.7, 0.8) for p in (0.3, 0.5, sim.P_DETECT_GATE)]),
    "conf_target": ("conf_target", [0.8, 0.9, 0.95]),
    "adaptive stop lam (bits/kJ)": ("lam", [0.001, 0.002, 0.004]),
    "current (m/s)": ("current", [(0.0, 0.0), (0.0, 0.25), (0.0, 0.5)]),
    "nav drift (fraction of distance)": ("dr_drift", [0.0, 0.003, 0.01]),
    "inspect speed (m/s, through water)": ("auv.v_inspect", [0.6, 0.9, 1.2]),
    "visibility": ("visibility", [0.3, 0.5, 0.7, 0.9]),
    "object length (m)": ("obj_L_range", [(0.25, 0.3), (0.35, 0.4), (0.45, 0.5)]),
}
SWEEP_POLICIES = {k: POLICIES[k] for k in ("adaptive", "fixed_order (gain)", "adaptive + revisit",
                                           "fixed_order + revisit", "survey, then adaptive")}


def run_sweeps(cfg, auv, n_runs, seed, fname="fig_mission_2h_sweeps.png", label=""):
    fig, axes = plt.subplots(1, len(SWEEPS), figsize=(3.6 * len(SWEEPS), 3.4), sharey=True)
    print(f"\nSweeps, {label} (success rate):")
    for ax, (name, (field, vals)) in zip(axes, SWEEPS.items()):
        rows = {p: [] for p in SWEEP_POLICIES}
        for v in vals:
            if field.startswith("auv."):
                out = run_policies(cfg, replace(auv, **{field[4:]: v}), n_runs, seed, SWEEP_POLICIES)
            else:
                out = run_policies(replace(cfg, **{field: v}), auv, n_runs, seed, SWEEP_POLICIES)
            for p in rows:
                rows[p].append(rate(out[p], "target"))
        xs = [v[0] if field == "p_detect" else v[1] if field == "current" else
              np.mean(v) if field == "obj_L_range" else v for v in vals]
        for p, ys in rows.items():
            ax.plot(xs, ys, "o-", color=COLORS[p], label=p)
        ax.set_xlabel(name)
        print(f"  {name}")
        for p in rows:
            print(f"    {p:<23}" + "  ".join(f"{x:g}: {y:.3f}" for x, y in zip(xs, rows[p])))
    axes[0].set_ylabel("Success rate")
    axes[0].set_ylim(0, 1)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Success rate, {label}", fontsize=10)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)


def describe(auv, cfg):
    survey_P = auv.prop_power(auv.v_survey)
    print("Vehicle (final faired configuration, 5S 18.5 V):")
    print(f"  propulsion {survey_P:.0f} W @ {auv.v_survey} m/s, {auv.prop_power(auv.v_inspect):.0f} W @ "
          f"{auv.v_inspect} m/s (C_dA {auv.CdA} m^2, eta {auv.eta})")
    print(f"  depth hold {auv.hold_W:.1f} W (+{NET_BUOY_N:.0f} N), carrying object +{auv.payload_W:.0f} W, "
          f"descend {auv.descend_W:.0f} W / ascend {auv.ascend_W:.0f} W / ascend with object "
          f"{auv.ascend_payload_W:.0f} W at {auv.v_vert} m/s")
    print(f"  usable energy {auv.battery_Wh * (1 - auv.reserve):.0f} Wh; deadline {cfg.deadline_s / 60:.0f} min "
          f"(plans to surface by {(cfg.deadline_s - cfg.time_reserve_s) / 60:.0f} min)")
    print(f"  expected false-alarm contacts in the box: low {sim.with_clutter(cfg, 'low').n_fa_expected:.0f}, "
          f"high {sim.with_clutter(cfg, 'high').n_fa_expected:.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=400)
    ap.add_argument("--sweep-runs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=EVAL_SEED)
    ap.add_argument("--v-inspect", type=float, default=1.2, help="through-water inspection speed, m/s")
    ap.add_argument("--no-sweeps", action="store_true")
    args, _ = ap.parse_known_args()
    auv = replace(TRIDENT, v_inspect=args.v_inspect)
    describe(auv, MISSION)
    res = {}
    for clutter in ("low", "high"):
        cfg = sim.with_clutter(MISSION, clutter)
        res[clutter] = run_policies(cfg, auv, args.runs, args.seed)
        summarize(res[clutter], f"== {clutter} clutter, {args.runs} sorties, seed {args.seed}, "
                                f"v_inspect {args.v_inspect} m/s, lam {MISSION.lam}")
    plot_outcomes(res, fname=f"fig_mission_2h_outcomes_v{args.v_inspect}.png")
    if not args.no_sweeps:
        for clutter in ("low", "high"):
            run_sweeps(sim.with_clutter(MISSION, clutter), auv, args.sweep_runs, args.seed,
                       fname=f"fig_mission_2h_sweeps_{clutter}.png", label=f"{clutter} clutter")
