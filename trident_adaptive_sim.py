"""
Trident AUV - adaptive search planner, simulation
(v5: v2's kinematics + geometric side-scan, v3's measured detector score model and clutter,
 v4's forward-looking sonar, plus the review fixes: battery/return accounting, keyed draws,
 false alarms from box area, dismiss-before-transit, and a fixed-order ablation baseline)
MEC 491 Marine Robotics, Fall 2026

Compares search strategies over a 2D survey area:

  survey_only : lawnmower side-scan (SSS) survey; each candidate is judged
                from its single SSS detection. Cheapest, least informed.
  two_phase   : current standard practice. Lawnmower survey, post-mission
                classification, then a second dive revisits the shortlist
                (P(target) > Config.shortlist_ratio x a fresh candidate's) and runs the full inspection
                sequence. Pays for transit, re-acquisition under dead-reckoning
                drift, and turnaround time between dives.
  always_on   : naive design. Every sensor is powered for the whole mission,
                and every detection gets the full inspection sequence
                (SSS re-pass, forward-looking sonar (FLS) approach, magnetometer pass,
                camera approach).
  inspect_all : same full inspection sequence on every detection, but sensors
                are switched on only while in use. Isolates the planner's
                contribution from the power-gating contribution.
  rule_based  : the proposal's hand-written active-sensing policy. Picks the
                sensor that best separates the target from the current
                runner-up class (rock -> FLS, debris -> camera,
                false alarm -> SSS re-pass).
  fixed_order : ablation baseline. Same sensors, costs, repeat limits, thresholds and
                stopping test as adaptive, but takes the first action in a fixed order
                (Config.fixed_order) instead of choosing from the current belief.
                With fixed_use_gain, an action must also clear the same gain/cost test.
  survey_then_inspect / survey_then_adaptive : single sortie. Finish the lawnmower survey,
                then go back underwater to the best contacts (highest P(target) first) and
                inspect them with the full sequence / the adaptive planner. No GPS fix in between,
                so each revisit pays a re-acquisition search sized by dead-reckoning drift.
  adaptive    : the proposed planner. Each candidate carries a Bayesian belief
                over {target, debris, rock, false_alarm}. The next sensing action
                is the one with the highest expected information gain per kJ.
                The planner stops when it is confident, or when no action is
                worth its energy cost (gain/cost < LAMBDA).

Model features:
  * Kinematic vehicle: a yaw-rate limit sets the turn radius; lane-end and
    pass turns are flown; a constant current changes speed over ground per lane.
  * Data-driven survey look: the first look at each candidate is the SSS detector's
    score bin (U-Net on AI4Shipwrecks, baseline, notebook v4). P(score bin | class) comes
    from the test-set wreck scores and measured seafloor false alarms; debris and rock
    rows blend the two (alpha_debris, alpha_rock). False-alarm density has two measured
    scenarios, "low" and "high" clutter (see CLUTTER).
  * Geometric side-scan re-passes: each look's quality q (0..1) depends on ground range,
    altitude (grazing angle, nadir pixel stretch, shadow length), target aspect,
    and slant-range SNR loss. The SSS sensor model is blended toward
    uninformative as q drops.
  * Forward-looking sonar (Blueprint Subsea Oculus M750d, 1.2 MHz mode): inspection is an
    approach run toward the object; image quality rises as range closes (cross-range
    pixel = range x angular resolution). Unlike the camera, it does not depend on visibility.
    A second approach comes in on a new heading, so it is not a correlated repeat.
  * Correlated repeat looks: a repeat from similar geometry reproduces the
    previous observation with probability rho, so it adds little information.
  * Dead-reckoning drift: logged candidate positions carry error that grows with
    distance since the last GPS fix, so revisits need a re-acquisition search.
  * Model mismatch: the world's sensors can be noisier (Config.mismatch) or more
    correlated (rho_true vs rho_planner) than the planner believes.

Single-sortie mode (v5.3, trident_mission_2h.py): optional descent/ascent, depth-holding thrust,
a launch-to-surface deadline checked with the battery before every segment and action, one
recovery per sortie (then home, carrying the object), per-contact object size, current on every
leg, a descent to each inspected contact, and hybrid inspect-now-then-revisit policies
(adaptive_revisit, fixed_revisit), and deadline-aware policies (deadline, deadline_fixed). All of it is off by default, so the v5 results are unchanged.

Mission accounting (v5): every transit, inspection and recovery is checked against the
usable battery, including the energy to fly home from that point; every dive ends with a
return to launch. Observations are drawn from keyed random streams (world, contact,
sensor, look number), so a contact gets the same draws under every strategy.

Unless marked as measured (score model, false-alarm density), every numeric value below is a placeholder. Replace it with datasheet values,
and state your assumptions in the report.
Run:  python trident_adaptive_sim.py   (needs numpy, matplotlib)
"""
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, replace

# Stress test (step 6): the world's FLS cannot tell debris from the target; the planner still thinks it can.
WORLD_FLS_DEBRIS_LOOKS_LIKE_TARGET = False

CLASSES = ["target", "debris", "rock", "false_alarm"]
K = len(CLASSES)
TARGET = 0

# ----------------------------------------------------------------------------
# Vehicle: a simple cylinder hull
# ----------------------------------------------------------------------------
@dataclass
class AUV:
    length: float = 1.6        # m
    diameter: float = 0.25     # m
    Cd: float = 0.35           # drag coefficient on frontal area (cylinder + appendages)
    eta: float = 0.35          # overall propulsive efficiency (motor x prop)
    rho: float = 1025.0        # seawater density, kg/m^3
    hotel_W: float = 25.0      # always-on load: nav, CPU, comms
    hover_W: float = 30.0      # thruster power for station-keeping
    battery_Wh: float = 800.0
    reserve: float = 0.20      # fraction of battery kept for return/safety
    v_survey: float = 1.5      # m/s
    v_inspect: float = 0.6     # m/s
    turn_rate_deg: float = 10.0  # max yaw rate, deg/s (fit from your 6-DOF model)
    # Mission-experiment extensions (defaults leave the v5 results unchanged)
    CdA: float = None          # m^2 drag area; if set, replaces Cd x frontal area (e.g. from CAD)
    hold_W: float = 0.0        # vertical thrust to hold depth against net buoyancy, every s underwater
    sensor_W: dict = None      # per-sensor electrical power; None -> SENSOR_W
    v_vert: float = 0.3        # m/s, powered descent and ascent
    descend_W: float = 0.0     # vertical thrust power while descending
    ascend_W: float = 0.0      # ... while ascending
    payload_W: float = 0.0     # extra vertical thrust while carrying a recovered object (on top of hold_W)
    ascend_payload_W: float = 0.0  # vertical thrust while ascending with the object

    @property
    def frontal_area(self):
        return np.pi * (self.diameter / 2) ** 2

    @property
    def displaced_volume(self):
        return self.frontal_area * self.length

    def prop_power(self, v):
        """Thrust power needed to overcome drag at speed v: P = 1/2 rho Cd A v^3 / eta."""
        CdA = self.CdA if self.CdA is not None else self.Cd * self.frontal_area
        return 0.5 * self.rho * CdA * v ** 3 / self.eta

    def turn_radius(self, v):
        return v / np.radians(self.turn_rate_deg)


def sog(v, current, u):
    """Speed over ground along unit heading u while holding through-water speed v (crabbing into the current)."""
    c, u = np.asarray(current, float), np.asarray(u, float)
    cross = c[0] * u[1] - c[1] * u[0]
    return float(c @ u + np.sqrt(max(v ** 2 - cross ** 2, 0.0)))

def lane_change_len(sp, r):
    """Path between lane ends: two quarter turns + straight when sp >= 2r; approximate bulb turn otherwise."""
    return np.pi * r + abs(sp - 2 * r)


# Electrical draw of each payload item, in watts
SENSOR_W = {"sss": 15.0, "fls": 20.0, "mag": 1.5, "camera": 45.0,  # camera includes lights
            "gpu_light": 5.0, "gpu_heavy": 20.0}  # fls: Oculus M750d datasheet 10-35 W; 20 W assumed
ALL_SENSORS = ["sss", "fls", "mag", "camera", "gpu_heavy"]

# Side-scan hardware and the nominal object it is looking at (placeholders, roughly a 900 kHz SSS)
SONAR = dict(c=1500.0,      # sound speed, m/s
             f=900e3,       # center frequency, Hz
             B=45e3,        # bandwidth, Hz
             bin=0.05,      # slant-range pixel after processing, m
             array_L=0.5,   # along-track array length, m
             n0=100.0,      # pixels on object + shadow for q_res = 63%
             r_snr=1.2)     # SNR loss knee, as a multiple of the range setting
OBJ = dict(L=1.0, W=0.4, H=0.3)  # m; same nominal size for every class
# Forward-looking sonar: Oculus M750d at 1.2 MHz (datasheet: 40 m max range, 70 deg FOV,
# ~0.4 deg angular resolution). px0 is a placeholder.
FLS = dict(dtheta_deg=0.4,  # angular resolution, deg (datasheet)
           px0=10.0)        # pixels across the object for q = 63% (placeholder)

# ----------------------------------------------------------------------------
# Sensor models: P(observation | true class). Rows = true class.
# ----------------------------------------------------------------------------
M_SSS_BEST = np.array([[.70, .15, .10, .05],   # obs labels: target, debris, rock, nothing
                       [.15, .65, .15, .05],   # best case (q = 1); degraded by look geometry
                       [.07, .10, .75, .08],
                       [.05, .07, .13, .75]])
M_FLS_BEST = np.array([[.75, .12, .07, .06],   # placeholder, close range (q = 1). At 5 m a 1 m object is
                       [.12, .72, .09, .07],   # ~25 px across, so outline and shape resolve: man-made vs
                       [.04, .07, .83, .06],   # rock and false alarms separate well; target vs debris is
                       [.03, .05, .07, .85]])  # still the weakest pair. Independent of water visibility.
M_MAG = np.array([[.75, .20, .05],         # obs labels: strong, weak, no anomaly
                  [.40, .40, .20],         # (assumes targets are mostly metallic)
                  [.05, .15, .80],
                  [.05, .10, .85]])
_CAM_CLEAR = np.array([[.92, .05, .02, .01],
                       [.05, .90, .03, .02],
                       [.02, .03, .93, .02],
                       [.01, .02, .02, .95]])

# ----------------------------------------------------------------------------
# Survey look: SSS detector score model (measured, baseline U-Net, notebook v4, 2026-11-25).
# Observation = bin of the candidate's peak P(wreck): 0.20-0.80, 0.80-0.95, 0.95-1.00.
# ----------------------------------------------------------------------------
SCORE_BINS = (0.2, 0.8, 0.95, 1.0)
WRECK_ROW = np.array([15, 19, 190]) / 224   # best score of each detected labeled wreck blob, test set
P_DETECT_GATE = 0.681                         # labeled wreck blobs with a blob >= 50 px at P >= 0.2
# False-alarm scenarios (handoff step 2). Candidates = seafloor blobs merged within 5 m, scored by
# their best blob. Density is per km^2 of seafloor imaged; contacts = density x search-box area.
CLUTTER = {"low": dict(fa_per_km2=135.1, seafloor_row=(0.408, 0.288, 0.304)),   # 114 test images, 6.75 km^2
           "high": dict(fa_per_km2=693.6, seafloor_row=(0.377, 0.267, 0.355))}  # 24 terrain images, 2.25 km^2

def score_model(cfg):
    """P(score bin | true class), rows = CLASSES. Debris and rock blend the wreck and seafloor rows."""
    w, s = WRECK_ROW, np.asarray(cfg.seafloor_row, float)
    s = s / s.sum()
    return np.vstack([w, cfg.alpha_debris * w + (1 - cfg.alpha_debris) * s,
                      cfg.alpha_rock * w + (1 - cfg.alpha_rock) * s, s])

def load_det_stats(path):
    """Replace the wreck row and gate P(detect) with the notebook's det_stats.json (raw counts)."""
    import json
    global WRECK_ROW, P_DETECT_GATE
    sm = json.load(open(path))["score_model"]
    n = np.asarray(sm["n_wreck"], float)
    WRECK_ROW, P_DETECT_GATE = n / n.sum(), float(sm["p_detect_gate"])
    return WRECK_ROW, P_DETECT_GATE

def degrade(M, f):
    """Blend a sensor model toward uninformative (all outcomes equally likely) by fraction f."""
    return (1 - f) * M + f / M.shape[1]

def camera_model(visibility):
    """Blend toward an uninformative model as water gets turbid (visibility in 0..1)."""
    return degrade(_CAM_CLEAR, 1 - visibility)

def sss_model(q):
    return degrade(M_SSS_BEST, 1 - q)

def fls_quality(R, L=None):
    """FLS image quality at range R (m): rises as range closes, from pixels across the object (length L)."""
    px = (OBJ["L"] if L is None else L) / (R * np.radians(FLS["dtheta_deg"]))
    return float(1 - np.exp(-px / FLS["px0"]))

def fls_model(R, L=None):
    return degrade(M_FLS_BEST, 1 - fls_quality(R, L))

def sss_quality(y, rel, h, v, rmax, L=None):
    """Discriminability of one side-scan look, 0..1.
    y: ground range to the object (m); rel: object long axis relative to the track (rad,
    0 = broadside to the beam); h: altitude (m); v: speed (m/s); rmax: range setting (m);
    L: object length (m), W and H scale with it (default OBJ)."""
    c, lam = SONAR["c"], SONAR["c"] / SONAR["f"]
    y = max(y, 0.5)
    R = np.hypot(y, h)
    cos_g = y / R                                                   # cos(grazing angle)
    dy = max(c / (2 * SONAR["B"]), SONAR["bin"]) / cos_g           # ground pixel, stretched near nadir
    dx = max(R * lam / SONAR["array_L"], v * 2 * rmax / c)         # beam footprint or ping spacing
    k = 1.0 if L is None else L / OBJ["L"]
    L, W, H = OBJ["L"] * k, OBJ["W"] * k, OBJ["H"] * k
    width = L * abs(np.cos(rel)) + W * abs(np.sin(rel))   # object width seen across the beam = shadow width
    shadow = H * y / (h - H) if h > H else 0.0            # shadow length
    n_px = (L * W + width * shadow) / (dx * dy)            # pixels on object + shadow
    q_res = 1 - np.exp(-n_px / SONAR["n0"])
    q_snr = 1 / (1 + (R / (SONAR["r_snr"] * rmax)) ** 4)
    return float(q_res * q_snr)

def similar(g1, g2):
    """Two looks share geometry (same sensor, within 15 m ground range and 30 deg aspect)."""
    if g1 is None or g2 is None:
        return True
    dang = abs((g1[1] - g2[1] + np.pi / 2) % np.pi - np.pi / 2)
    return abs(g1[0] - g2[0]) < 15 and dang < np.radians(30)

def correlate(M, z_prev, rho):
    """Likelihood of a repeat look: with probability rho it reproduces the previous observation."""
    if z_prev is None or rho == 0:
        return M
    L = (1 - rho) * M
    L[:, z_prev] += rho
    return L

# Investigation actions: sensors used, distance flown, speed, hover time, repeat limit, turn-arounds
@dataclass
class Action:
    name: str
    sensors: list
    dist: float      # m
    speed: str       # "survey" or "inspect"
    hover_s: float   # s of station-keeping
    max_uses: int
    turns: int       # 180-degree turns flown at the action's speed

ACTIONS = [
    Action("sss_repass", ["sss", "gpu_light"], 200, "survey", 0, 2, 1),
    Action("fls_approach", ["fls", "gpu_light"], 50, "inspect", 0, 2, 0),  # back out to 30 m on a new heading, run in to fls_end_range
    Action("mag_pass", ["mag", "gpu_light"], 60, "inspect", 0, 1, 1),
    Action("camera", ["camera", "gpu_heavy"], 30, "inspect", 90, 2, 0),
]
OBS_KEY = {a.name: a.sensors[0] for a in ACTIONS}
ACT = {a.name: a for a in ACTIONS}
KEY_IDX = {k: i for i, k in enumerate(["score", *OBS_KEY.values()])}  # stream index per observation type

# rule_based: sensor that separates the target from each runner-up class
RUNNER_UP_ACTION = {1: "camera", 2: "fls_approach", 3: "sss_repass"}  # debris, rock, false alarm
# Strategies with a post-survey phase in the same sortie: (visit order, look policy, gain gate)
REVISIT = {"survey_then_inspect": ("belief", "full", True),       # survey first, full sequence
           "survey_then_adaptive": ("belief", "adaptive", True),  # survey first, adaptive looks
           "adaptive_revisit": ("rate", "adaptive", False),       # hybrid: inspect now, revisit after
           "fixed_revisit": ("rate", "fixed", False),
           "deadline": ("confirm", "adaptive", "deadline"),        # deadline-aware: bits per minute
           "deadline_fixed": ("confirm", "fixed", "deadline")}
IN_SURVEY = {"survey_then_inspect": "survey_only", "survey_then_adaptive": "survey_only",
             "adaptive_revisit": "adaptive", "fixed_revisit": "fixed_order"}
DECIDE_AFTER_SURVEY = {"two_phase", "survey_then_inspect", "survey_then_adaptive"}
FALLBACK = ["fls_approach", "mag_pass", "camera", "sss_repass"]

# ----------------------------------------------------------------------------
# Mission / world configuration
# ----------------------------------------------------------------------------
@dataclass
class Config:
    width: float = 500.0             # m, cross-track extent
    length: float = 500.0            # m, along-track extent
    sss_range: float = 50.0          # m, per side
    lane_overlap: float = 0.8        # lane spacing = 2 * range * overlap
    altitude: float = 8.0            # m above the seabed while surveying
    current: tuple = (0.05, 0.2)     # m/s (x, y); lanes run along y
    counts: tuple = (2, 6, 10)       # number of targets, debris, rocks
    p_detect: tuple = (P_DETECT_GATE, 0.7, 0.8)  # SSS detection probability: target (measured), debris, rock
    fa_per_km2: float = CLUTTER["low"]["fa_per_km2"]        # false-alarm candidates per km^2 imaged
    seafloor_row: tuple = CLUTTER["low"]["seafloor_row"]    # P(score bin | false alarm)
    alpha_debris: float = 0.8        # debris score row = alpha*wreck + (1-alpha)*seafloor (assumed, swept)
    alpha_rock: float = 0.25         # same for rock
    visibility: float = 0.7          # 0 = turbid, 1 = clear
    lam: float = 0.004               # adaptive stop: minimum bits gained per kJ
    conf_target: float = 0.90        # recover when P(target) >= this
    reject_ratio: float = 0.5        # dismiss when P(target) <= this x a fresh candidate's P(target)
    cand_budget_kJ: float = 60.0     # max energy spent on one candidate
    recover_s: float = 300.0         # time for a recovery attempt
    recover_extra_W: float = 60.0    # gripper and extra thrust during recovery
    repass_standoff: float = 30.0    # m, ground range for an SSS re-pass (flown broadside to the object)
    fls_end_range: float = 5.0       # m, closest range of an FLS approach run (image taken here)
    rho_true: float = 0.6            # P(repeat look from similar geometry reproduces the last observation)
    rho_planner: float = 0.6         # what the planner assumes for rho
    mismatch: float = 0.0            # world sensors blended toward uninformative by this; planner unaware
    dr_drift: float = 0.01           # DR position error, fraction of distance since the last GPS fix
    reacq_tol: float = 10.0          # m; larger 3-sigma error needs a re-acquisition search
    shortlist_ratio: float = 1.0     # two_phase: revisit when P(target) > this x a fresh candidate's
    turnaround_s: float = 3600.0     # two_phase: surface, swap battery, review data
    fixed_order: tuple = ("fls_approach", "mag_pass", "sss_repass", "camera")  # best of 24 orders on dev seed 101
    fixed_use_gain: bool = True      # fixed_order: also require gain/cost >= lam (same stopping as adaptive)
    # Single-sortie mission experiment (defaults leave the v5 results unchanged)
    depth: float = 0.0               # m of vertical travel, surface <-> survey altitude (0 = not modelled)
    settle_s: float = 0.0            # s at depth before the survey (DVL lock, nav init)
    deadline_s: float = np.inf       # launch-to-surface time limit
    time_reserve_s: float = 0.0      # planned margin kept before the deadline (Table I contingency)
    end_on_recover: bool = False     # one recovery per sortie, then return home with the object
    obj_L_range: tuple = None        # (min, max) object length in m, drawn per contact; None -> OBJ
    current_on_legs: bool = False    # current also slows detours, looks, transits and the return (not just lanes)
    inspect_dz: float = 0.0          # m the vehicle descends from survey altitude to inspect a contact
    mu0: float = 0.02                # deadline-aware: bits per minute a look must earn when slack = remaining survey time
    deadline_scarcity: bool = True   # scale the bar by remaining survey / slack; False = fixed mu0 bits/min

    @property
    def lane_spacing(self):
        return 2 * self.sss_range * self.lane_overlap

    @property
    def n_fa_expected(self):
        """Expected false-alarm contacts: measured density (per km^2 of seafloor imaged once)
        x the search box area. Not route length x swath, which double-counts lane overlap and turns."""
        return self.fa_per_km2 * self.width * self.length / 1e6

def with_clutter(cfg, name):
    """Config with one of the measured false-alarm scenarios ("low" or "high")."""
    return replace(cfg, **CLUTTER[name])


# ----------------------------------------------------------------------------
# Bayesian tools
# ----------------------------------------------------------------------------
def entropy(p):
    p = np.asarray(p)
    p = p[p > 1e-12]
    return float(-(p * np.log2(p)).sum())

def target_entropy(b):
    """Mission-relevant uncertainty: is it the target or not? (binary entropy)"""
    return entropy([b[TARGET], 1 - b[TARGET]])

def bayes_update(b, M, obs):
    post = b * M[:, obs]
    return post / post.sum()

def expected_gain(b, M, H=target_entropy):
    """Expected reduction in uncertainty from one observation with sensor model M."""
    p_obs = b @ M
    H_after = sum(p_obs[o] * H(bayes_update(b, M, o))
                  for o in range(M.shape[1]) if p_obs[o] > 1e-12)
    return H(b) - H_after


# ----------------------------------------------------------------------------
# World generation
# ----------------------------------------------------------------------------
def make_world(rng, cfg, auv):
    sp = cfg.lane_spacing
    n_lanes = int(np.ceil(cfg.width / sp))
    lanes_x = sp / 2 + sp * np.arange(n_lanes)
    turn = lane_change_len(sp, auv.turn_radius(auv.v_survey))
    seg_len, seg_sog = [], []
    for k in range(n_lanes):
        seg_len.append(cfg.length)
        seg_sog.append(sog(auv.v_survey, cfg.current, (0, 1 if k % 2 == 0 else -1)))
        if k < n_lanes - 1:
            seg_len.append(turn)
            seg_sog.append(auv.v_survey)  # current neglected on turns
    seg_end = np.cumsum(seg_len)
    track_len = float(seg_end[-1])

    def along_track(lane, y):
        base = lane * (cfg.length + turn)
        return base + (y if lane % 2 == 0 else cfg.length - y)

    events = []
    for cls, (n, pd) in enumerate(zip(cfg.counts, cfg.p_detect)):
        for _ in range(n):
            x, y = rng.uniform(0, cfg.width), rng.uniform(0, cfg.length)
            lane = int(np.argmin(np.abs(lanes_x - x)))
            detected = rng.random() < pd
            events.append(dict(cls=cls, x=x, y=y, s=along_track(lane, y), lane_x=lanes_x[lane],
                               offset=abs(lanes_x[lane] - x), detected=detected,
                               heading=rng.uniform(0, np.pi)))
    n_fa = rng.poisson(cfg.n_fa_expected)
    for _ in range(n_fa):  # same footprint as the real objects: inside the search box
        x, y = rng.uniform(0, cfg.width), rng.uniform(0, cfg.length)
        lane = int(np.argmin(np.abs(lanes_x - x)))
        events.append(dict(cls=3, x=x, y=y, s=along_track(lane, y), lane_x=lanes_x[lane],
                           offset=abs(lanes_x[lane] - x), detected=True, heading=rng.uniform(0, np.pi)))
    for i, e in enumerate(events):
        e["id"] = i
        e["L"] = rng.uniform(*cfg.obj_L_range) if cfg.obj_L_range else None
    end_y = cfg.length if (n_lanes - 1) % 2 == 0 else 0.0
    return dict(events=sorted(events, key=lambda e: e["s"]), lanes_x=lanes_x,
                track_len=track_len, seg_start=seg_end - np.array(seg_len),
                seg_end=seg_end, seg_sog=np.array(seg_sog), end_xy=(lanes_x[-1], end_y),
                obs_seed=int(rng.integers(2 ** 32)))

def track_time(world, s0, s1):
    """Time to fly the survey track from along-track distance s0 to s1."""
    ov = np.clip(np.minimum(world["seg_end"], s1) - np.maximum(world["seg_start"], s0), 0, None)
    return float((ov / world["seg_sog"]).sum())

def detection_prior(cfg):
    """Base rate of each class among SSS detections, before looking closer."""
    n = [c * p for c, p in zip(cfg.counts, cfg.p_detect)]
    n.append(cfg.n_fa_expected)
    n = np.array(n, dtype=float)
    return n / n.sum()


# ----------------------------------------------------------------------------
# Mission execution
# ----------------------------------------------------------------------------
def run_mission(strategy, world, auv, cfg):
    budget_J = auv.battery_Wh * 3600 * (1 - auv.reserve)  # usable energy per dive
    t_limit = cfg.deadline_s - cfg.time_reserve_s          # latest planned surfacing time
    prior = detection_prior(cfg)
    SW = auv.sensor_W or SENSOR_W
    always_on = strategy == "always_on"
    revisit = REVISIT.get(strategy)                          # post-survey phase, if any
    in_survey = IN_SURVEY.get(strategy, strategy)            # policy flown during the survey
    base_sensors = ALL_SENSORS if always_on else ["sss", "gpu_light"]
    base_W = sum(SW[s] for s in base_sensors)
    cam = camera_model(cfg.visibility)
    M_score = score_model(cfg)
    dz = cfg.inspect_dz

    st = dict(E=0.0, T=0.0, E_sensor=0.0, E_prop=0.0, done=False, payload=False, odo=0.0)
    def spend(seconds, prop_W, sensor_W, hold=True):
        """hold: also pay the depth-holding thrust (not during descent/ascent, whose thrust replaces it)."""
        prop_W = prop_W + (auv.hold_W + (auv.payload_W if st["payload"] else 0.0) if hold else 0.0)
        st["T"] += seconds
        st["E_prop"] += prop_W * seconds
        st["E_sensor"] += sensor_W * seconds
        st["E"] += (auv.hotel_W + prop_W + sensor_W) * seconds

    # --- leg times: through-water speed held, crabbing into the current (cfg.current_on_legs)
    def t_line(p0, p1, v):
        """Time to fly straight from p0 to p1 at through-water speed v."""
        d = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if d == 0 or not cfg.current_on_legs:
            return d / v
        s = sog(v, cfg.current, ((p1[0] - p0[0]) / d, (p1[1] - p0[1]) / d))
        return d / s if s > 0 else np.inf

    def shuttle_factor(v):
        """Time multiplier for an out-and-back manoeuvre in an unknown direction (mean over headings)."""
        if not cfg.current_on_legs:
            return 1.0
        ts = []
        for th in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            u = (np.cos(th), np.sin(th))
            s1, s2 = sog(v, cfg.current, u), sog(v, cfg.current, (-u[0], -u[1]))
            ts.append(np.inf if min(s1, s2) <= 0 else 0.5 / s1 + 0.5 / s2)
        return float(np.mean(ts)) * v
    k_shuttle = {"survey": shuttle_factor(auv.v_survey), "inspect": shuttle_factor(auv.v_inspect)}

    def leg(a):
        v = auv.v_survey if a.speed == "survey" else auv.v_inspect
        return v, a.dist + a.turns * np.pi * auv.turn_radius(v)

    def action_s(a):
        v, dist = leg(a)
        return dist / v * k_shuttle[a.speed] + a.hover_s

    def do_action(a):
        v, dist = leg(a)
        sW = base_W if always_on else sum(SW[s] for s in a.sensors)
        e0 = st["E"]
        spend(dist / v * k_shuttle[a.speed], auv.prop_power(v), sW)
        if a.hover_s:
            spend(a.hover_s, auv.hover_W, sW)
        st["odo"] += dist
        return st["E"] - e0

    def action_cost_J(a):
        v, dist = leg(a)
        sW = base_W if always_on else sum(SW[s] for s in a.sensors)  # same power as do_action
        return ((auv.hotel_W + auv.hold_W + auv.prop_power(v) + sW) * dist / v * k_shuttle[a.speed]
                + (auv.hotel_W + auv.hold_W + auv.hover_W + sW) * a.hover_s)

    def plan_model(a, cand):
        """(look geometry, planner's sensor model) for the next use of action a."""
        if a.name == "sss_repass":
            return (cfg.repass_standoff, 0.0), cand["M_sss"]
        if a.name == "fls_approach":  # each approach comes in 90 deg from the last -> a new aspect
            return (cfg.fls_end_range, np.radians(90) * cand["used"][a.name]), cand["M_fls"]
        return None, {"mag_pass": M_MAG, "camera": cam}[a.name]

    def prev_obs(cand, key, geom):
        for g, z in reversed(cand["looks"][key]):
            if similar(g, geom):
                return z
        return None

    def planner_L(cand, a):
        geom, M = plan_model(a, cand)
        return correlate(M, prev_obs(cand, OBS_KEY[a.name], geom), cfg.rho_planner)

    def observe(cand, key, geom, M):
        """Draw an observation from the true world model, update with the planner's model.
        The uniform draw is keyed by (world, contact, observation type, look number), so the
        same contact gets the same draws under every strategy (paired comparison)."""
        z_prev = prev_obs(cand, key, geom)
        Mw = M
        if key == "fls" and WORLD_FLS_DEBRIS_LOOKS_LIKE_TARGET:
            Mw = M.copy(); Mw[0] = Mw[1] = (M[0] + M[1]) / 2
        L_true = correlate(degrade(Mw, cfg.mismatch), z_prev, cfg.rho_true)
        u = np.random.default_rng([world["obs_seed"], cand["ev"]["id"], KEY_IDX[key],
                                   len(cand["looks"][key])]).random()
        z = min(int(np.searchsorted(np.cumsum(L_true[cand["true"]]), u)), L_true.shape[1] - 1)
        cand["b"] = bayes_update(cand["b"], correlate(M, z_prev, cfg.rho_planner), z)
        cand["looks"][key].append((geom, z))
        cand["trace"].append(cand["b"][TARGET])

    survey_prop = auv.prop_power(auv.v_survey)
    leg_W = auv.hotel_W + auv.hold_W + survey_prop + SW["gpu_light"]  # transit at survey speed
    insp_W = auv.hotel_W + auv.hold_W + auv.prop_power(auv.v_inspect) + (base_W if always_on else SW["gpu_light"])
    down_J, down_s = (auv.hotel_W + auv.descend_W) * dz / auv.v_vert, dz / auv.v_vert

    def up_J(payload):
        return (auv.hotel_W + (auv.ascend_payload_W if payload else auv.ascend_W)) * dz / auv.v_vert

    def return_J(xy, payload=None, climb=0.0):
        """Energy to climb `climb` m to transit depth, fly from xy back to launch (0, 0) at survey
        speed, then ascend to the surface."""
        payload = st["payload"] if payload is None else payload
        hold = auv.hold_W + (auv.payload_W if payload else 0.0)
        up_W = auv.ascend_payload_W if payload else auv.ascend_W
        return ((auv.hotel_W + hold + survey_prop + SW["gpu_light"]) * t_line(xy, (0.0, 0.0), auv.v_survey)
                + (auv.hotel_W + up_W) * (cfg.depth + climb) / auv.v_vert)

    def return_s(xy, climb=0.0):
        return t_line(xy, (0.0, 0.0), auv.v_survey) + (cfg.depth + climb) / auv.v_vert

    def fits(extra_J, extra_s, xy, payload=None, climb=0.0):
        """Spending extra_J over extra_s and then flying home from xy stays within the usable
        battery and surfaces before the planned deadline."""
        return (st["E"] + extra_J + return_J(xy, payload, climb) <= budget_J
                and st["T"] + extra_s + return_s(xy, climb) <= t_limit)

    def detour_s(cand):
        """(out, back) times between the survey lane and the object, at inspect speed."""
        lane, obj = cand["home"], (cand["ev"]["x"], cand["ev"]["y"])
        return t_line(lane, obj, auv.v_inspect), t_line(obj, lane, auv.v_inspect)

    def transit_J(cand):
        """Round trip from the track line to the candidate (incl. descent to the object and back up),
        if the vehicle isn't there yet. Used in the gain/cost ratio."""
        if cand["at"]:
            return 0.0
        o, b = detour_s(cand)
        return insp_W * (o + b) + down_J + up_J(False)

    def transit_s(cand):
        if cand["at"]:
            return 0.0
        o, b = detour_s(cand)
        return o + b + 2 * down_s

    rec_s = cfg.recover_s + (dz / auv.v_vert if cfg.end_on_recover else 0.0)  # grasp, then climb with it

    def rec_J():
        return ((auv.hotel_W + auv.hold_W + auv.hover_W + cfg.recover_extra_W + base_W) * cfg.recover_s
                + (up_J(True) if cfg.end_on_recover else 0.0))

    def can_finish(cand, extra_J, extra_s):
        """After spending extra, the vehicle can still leave this contact and get home, and (single-target
        sortie) could instead recover the object here and bring it home."""
        back_J, back_s = cand["back"] if cand["at"] else (0.0, 0.0)
        ok = fits(extra_J + back_J, extra_s + back_s, cand["home"])
        if ok and cfg.end_on_recover:
            obj = (cand["ev"]["x"], cand["ev"]["y"])
            ok = fits(extra_J + rec_J(), extra_s + rec_s, obj, payload=True)
        return ok

    def affordable(cand, a, cap=True):
        """Next use of a is allowed, fits the per-candidate cap, and leaves energy and time to finish."""
        extra = transit_J(cand) + action_cost_J(a)
        return (cand["used"][a.name] < a.max_uses
                and (not cap or cand["e_cand"] + extra <= cfg.cand_budget_kJ * 1000)
                and can_finish(cand, extra, transit_s(cand) + action_s(a)))

    def gain_ratio(cand, a, pre_J=0.0):
        """Expected bits per kJ, including the approach if the vehicle isn't at the candidate yet."""
        return expected_gain(cand["b"], planner_L(cand, a)) / ((pre_J + transit_J(cand) + action_cost_J(a)) / 1000)

    def gain_rate(cand, a):
        """Expected bits per minute, including the approach if the vehicle isn't at the candidate yet."""
        return expected_gain(cand["b"], planner_L(cand, a)) / ((transit_s(cand) + action_s(a)) / 60)

    def time_bar(s_now):
        """Deadline-aware screen: bits per minute a look must earn now. It scales with how scarce spare
        time is: remaining survey time over slack (time left after the survey, the trip home and a
        recovery). Zero once the survey is done; infinite when there is no slack at all."""
        t_rem = track_time(world, s_now, world["track_len"])
        if not cfg.deadline_scarcity:
            return cfg.mu0  # plain bits-per-minute cutoff
        slack = t_limit - st["T"] - t_rem - return_s(world["end_xy"]) - (rec_s if cfg.end_on_recover else 0.0)
        return np.inf if slack <= 0 else cfg.mu0 * t_rem / slack

    def go_to(cand):
        """Leave the track line for the candidate and descend to it (only when about to inspect it)."""
        if not cand["at"]:
            o, b = detour_s(cand)
            sW = base_W if always_on else SW["gpu_light"]
            spend(o, auv.prop_power(auv.v_inspect), sW)
            spend(down_s, auv.descend_W, 0.0, hold=False)
            st["odo"] += cand["ev"]["offset"]
            cand["at"] = True
            cand["back"] = (insp_W * b + up_J(False), b + down_s)
            return cand["back"][0]  # committed: the way back counts toward this candidate from now on
        return 0.0

    def leave(cand):
        """Climb back to transit depth and return to cand["home"] (the lane, or the object on a revisit).
        Its energy was already booked to the candidate when the vehicle arrived."""
        if cand["at"]:
            back_s = cand["back"][1] - down_s
            spend(down_s, auv.ascend_W, 0.0, hold=False)
            if back_s > 0:
                spend(back_s, auv.prop_power(auv.v_inspect), base_W if always_on else SW["gpu_light"])
                st["odo"] += cand["ev"]["offset"]
            cand["at"] = False

    def investigate(cand, a):
        """Returns all energy spent for this look, including the approach."""
        e0 = st["E"]
        booked = go_to(cand)
        do_action(a)
        observe(cand, OBS_KEY[a.name], *plan_model(a, cand))
        cand["used"][a.name] += 1
        return st["E"] - e0 + booked

    def pick(cand, kind, gate, bar=None):
        """Next look for a candidate, or None. kind: adaptive (best expected bits per kJ) or fixed
        (cfg.fixed_order). gate: also require bits/kJ >= lam. bar (deadline-aware): rank and screen by
        bits per minute instead, against this bar; the battery stays a hard feasibility check."""
        if bar is not None:
            names = [a.name for a in ACTIONS] if kind == "adaptive" else list(cfg.fixed_order)
            opts = [(gain_rate(cand, ACT[n]), ACT[n]) for n in names if affordable(cand, ACT[n], cap=False)]
            if kind == "adaptive" and opts:
                opts = [max(opts, key=lambda t: t[0])]
            return next((a for r, a in opts if r >= bar), None)
        if kind == "adaptive":
            options = [(gain_ratio(cand, a), a) for a in ACTIONS if affordable(cand, a)]
            if not options:
                return None
            ratio, a = max(options, key=lambda t: t[0])
            return a if not gate or ratio >= cfg.lam else None
        return next((ACT[n] for n in cfg.fixed_order if affordable(cand, ACT[n])
                     and (not gate or gain_ratio(cand, ACT[n]) >= cfg.lam)), None)

    def rule_action(cand):
        avail = {a.name: a for a in ACTIONS if affordable(cand, a)}
        want = RUNNER_UP_ACTION[1 + int(np.argmax(cand["b"][1:]))]
        if want == "camera" and cfg.visibility < 0.4:
            want = "fls_approach"
        return next((avail[n] for n in [want] + FALLBACK if n in avail), None)

    def maybe_recover(cand, E_start=0.0, at_xy=None):
        """Recover if confident and the recovery plus the trip home fits. Returns where the vehicle
        is afterwards if the sortie ends here, else None. at_xy: two_phase dive 2 (at the object)."""
        obj = (cand["ev"]["x"], cand["ev"]["y"])
        if cfg.end_on_recover:
            ok = fits(rec_J(), rec_s, obj, payload=True)
        else:
            back_J, back_s = cand["back"] if cand["at"] and at_xy is None else (0.0, 0.0)
            xy = at_xy if at_xy is not None else cand["home"]
            ok = (st["E"] - E_start + rec_J() + back_J + return_J(xy) <= budget_J
                  and st["T"] + rec_s + back_s + return_s(xy) <= t_limit)
        cand["recovered"] = cand["b"][TARGET] >= cfg.conf_target and ok
        if not cand["recovered"]:
            return None
        spend(cfg.recover_s, auv.hover_W + cfg.recover_extra_W, base_W)
        if not cfg.end_on_recover:
            return None
        st["done"] = st["payload"] = True
        if cand["at"]:
            spend(down_s, auv.ascend_payload_W, 0.0, hold=False)  # climb to transit depth with the object
            cand["e_cand"] += up_J(True) - cand["back"][0]       # flew this instead of the booked way back
            cand["at"] = False
        return obj

    def uncertain(cand):
        return cfg.reject_ratio * prior[TARGET] < cand["b"][TARGET] < cfg.conf_target

    survey_W = auv.hotel_W + auv.hold_W + survey_prop + base_W
    cands, s_prev, aborted = [], 0.0, False
    if cfg.depth:  # dive at the launch point, then let the DVL lock on
        spend(cfg.depth / auv.v_vert, auv.descend_W, 0.0, hold=False)
        spend(cfg.settle_s, 0.0, SW["gpu_light"])
    pos = (world["lanes_x"][0], 0.0)  # start of the first lane
    spend(t_line((0.0, 0.0), pos, auv.v_survey), survey_prop, SW["gpu_light"])  # launch -> first lane
    st["odo"] += float(np.hypot(*pos))
    for ev in world["events"]:
        t_seg = track_time(world, s_prev, ev["s"])
        on_track = (ev["lane_x"], ev["y"])  # the vehicle's own position on its lane
        if not fits(survey_W * t_seg, t_seg, on_track):
            aborted = True  # can't reach this point and still get home
            break
        spend(t_seg, survey_prop, base_W)
        st["odo"] += ev["s"] - s_prev
        s_prev, pos = ev["s"], on_track
        if not ev["detected"]:
            continue
        cand = dict(true=ev["cls"], b=prior.copy(), ev=ev, trace=[], e_cand=0.0, recovered=False, at=False,
                    home=on_track,  # where the vehicle goes when it leaves this candidate
                    back=(0.0, 0.0), odo_logged=st["odo"], revisited=False, revisit_looks=0,
                    M_sss=sss_model(sss_quality(cfg.repass_standoff, 0.0, cfg.altitude, auv.v_survey,
                                                cfg.sss_range, ev.get("L"))),
                    M_fls=fls_model(cfg.fls_end_range, ev.get("L")),
                    looks={k: [] for k in [*OBS_KEY.values(), "score"]}, used={a.name: 0 for a in ACTIONS})
        # Survey look = detector score bin. The dataset scores already include typical survey
        # geometry, so no geometric penalty here (geometry applies to re-passes only).
        observe(cand, "score", None, M_score)
        # Decide on the track line with the survey score; the vehicle only leaves the track
        # (go_to, inside investigate) when it is about to inspect.

        if in_survey in ("always_on", "inspect_all"):
            for a in ACTIONS:
                if affordable(cand, a, cap=False):
                    cand["e_cand"] += investigate(cand, a)

        elif in_survey in ("adaptive", "fixed_order"):
            kind, gate = ("adaptive", True) if in_survey == "adaptive" else ("fixed", cfg.fixed_use_gain)
            while uncertain(cand):
                a = pick(cand, kind, gate)
                if a is None:
                    break  # no affordable action is worth its energy -> unresolved
                cand["e_cand"] += investigate(cand, a)

        elif in_survey in ("deadline", "deadline_fixed"):
            kind = "adaptive" if in_survey == "deadline" else "fixed"
            while uncertain(cand):
                a = pick(cand, kind, False, bar=time_bar(ev["s"]))
                if a is None:
                    break  # not worth the time it would take from the rest of the survey
                cand["e_cand"] += investigate(cand, a)

        elif in_survey == "rule_based":
            while uncertain(cand):
                a = rule_action(cand)
                if a is None:
                    break
                cand["e_cand"] += investigate(cand, a)

        if strategy not in DECIDE_AFTER_SURVEY:
            end = maybe_recover(cand)
            if end is not None:
                pos = end
        leave(cand)
        cands.append(cand)
        if st["done"]:
            break  # object recovered: end the sortie

    if not aborted and not st["done"]:
        t_seg = track_time(world, s_prev, world["track_len"])
        if fits(survey_W * t_seg, t_seg, world["end_xy"]):
            spend(t_seg, survey_prop, base_W)
            st["odo"] += world["track_len"] - s_prev
            s_prev, pos = world["track_len"], world["end_xy"]
        else:
            aborted = True
    coverage = s_prev / world["track_len"]

    if revisit and not st["done"]:
        # Same sortie: go back to contacts after the survey. No GPS fix underwater, so each logged
        # position has drifted relative to the vehicle by dr_drift x the distance flown since.
        order, kind, gate = revisit
        if order == "belief":   # survey first: the best-scored contacts
            todo = [c for c in cands if c["b"][TARGET] > cfg.shortlist_ratio * prior[TARGET]]
        else:                   # hybrid / deadline-aware: contacts left unresolved during the survey
            todo = [c for c in cands if uncertain(c)]

        def confirm_s(c):
            """Look time to reach conf_target if every look returns the observation most likely for a
            target (None if even that can't get there). Uses the policy's own look choice."""
            t = dict(c, b=c["b"].copy(), used=dict(c["used"]), looks={k: list(v) for k, v in c["looks"].items()}, at=True)
            total = 0.0
            names = [a.name for a in ACTIONS] if kind == "adaptive" else list(cfg.fixed_order)
            while t["b"][TARGET] < cfg.conf_target:
                opts = [(gain_rate(t, ACT[n]), ACT[n]) for n in names if t["used"][n] < ACT[n].max_uses]
                if not opts:
                    return None
                a = max(opts, key=lambda x: x[0])[1] if kind == "adaptive" else opts[0][1]
                geom, M = plan_model(a, t)
                L = correlate(M, prev_obs(t, OBS_KEY[a.name], geom), cfg.rho_planner)
                z = int(np.argmax(L[TARGET]))
                t["b"] = bayes_update(t["b"], L, z)
                t["looks"][OBS_KEY[a.name]].append((geom, z))
                t["used"][a.name] += 1
                total += action_s(a)
            return total

        def visit_cost(c):
            """(J, s) to fly to c, re-acquire it, and descend to it."""
            xy = (c["ev"]["x"], c["ev"]["y"])
            t_go = t_line(pos, xy, auv.v_survey)
            sigma = cfg.dr_drift * (st["odo"] - c["odo_logged"] + np.hypot(xy[0] - pos[0], xy[1] - pos[1]))
            box = 6 * sigma if 3 * sigma > cfg.reacq_tol else 0.0  # mow a 6-sigma box to find it again
            path = box ** 2 / cfg.lane_spacing + box if box else 0.0
            t_search = path / auv.v_survey * k_shuttle["survey"]
            return (leg_W * t_go + survey_W * t_search + down_J, t_go + t_search + down_s), t_go, t_search, path

        def worth_going(c, pre_J, pre_s):
            """Some look (all of them, for the full sequence) would fit after the trip, and clear the
            gain test if this phase uses it. Checked before travelling (round-4 fix 4a)."""
            xy = (c["ev"]["x"], c["ev"]["y"])
            climb_J, climb_s = up_J(False), down_s
            def fits_after(J, s):
                ok = fits(pre_J + J + climb_J, pre_s + s + climb_s, xy)
                return ok and (not cfg.end_on_recover or fits(pre_J + J + rec_J(), pre_s + s + rec_s, xy, payload=True))
            avail = [a for a in ACTIONS if c["used"][a.name] < a.max_uses
                     and (gate == "deadline" or c["e_cand"] + action_cost_J(a) <= cfg.cand_budget_kJ * 1000)]
            if kind == "full":
                return fits_after(sum(action_cost_J(a) for a in ACTIONS), sum(action_s(a) for a in ACTIONS))
            c_at, c["at"] = c["at"], True   # evaluate as if already there (approach paid in pre_J)
            ok = any(fits_after(action_cost_J(a), action_s(a))
                     and (gate is not True or gain_ratio(c, a, pre_J) >= cfg.lam) for a in avail)
            c["at"] = c_at
            return ok

        while todo and not st["done"]:
            if order == "belief":
                top = max(c["b"][TARGET] for c in todo)
                best = [c for c in todo if c["b"][TARGET] >= top - 1e-12]
                c = min(best, key=lambda c: np.hypot(c["ev"]["x"] - pos[0], c["ev"]["y"] - pos[1]))
            elif order == "confirm":  # P(target) per expected minute to a recovery decision
                def rate(c):
                    (_, s), *_ = visit_cost(c)
                    need = confirm_s(c)
                    if need is None or not np.isfinite(s):
                        return 0.0
                    return c["b"][TARGET] / (s + need + cfg.recover_s)
                c = max(todo, key=rate)
                if rate(c) == 0.0:
                    break  # nothing left that could be confirmed
            else:  # P(target) per minute of travel, search and remaining looks
                def rate(c):
                    (_, s), *_ = visit_cost(c)
                    s += sum(action_s(a) * (a.max_uses - c["used"][a.name]) for a in ACTIONS)
                    return c["b"][TARGET] / s if np.isfinite(s) and s > 0 else 0.0
                c = max(todo, key=rate)
            todo = [t for t in todo if t is not c]
            (pre_J, pre_s), t_go, t_search, path = visit_cost(c)
            if not worth_going(c, pre_J, pre_s):
                continue  # nothing worth doing there within the time and energy left; try the next
            xy = (c["ev"]["x"], c["ev"]["y"])
            e0 = st["E"]
            spend(t_go, survey_prop, SW["gpu_light"])
            if t_search:
                spend(t_search, survey_prop, base_W)
            spend(down_s, auv.descend_W, 0.0, hold=False)
            st["odo"] += float(np.hypot(xy[0] - pos[0], xy[1] - pos[1])) + path
            pre_spent = st["E"] - e0  # travel and search: reported in e_cand, not counted in the look cap
            c["at"], c["home"], c["back"], c["revisited"], pos = True, xy, (up_J(False), down_s), True, xy
            pre_spent += up_J(False)  # the climb out, booked now like the in-survey way back
            looks0 = sum(c["used"].values())
            if kind == "full":
                for a in ACTIONS:
                    if affordable(c, a, cap=False):
                        c["e_cand"] += investigate(c, a)
            else:
                while uncertain(c):
                    a = pick(c, kind, False, bar=0.0) if gate == "deadline" else pick(c, kind, gate)
                    if a is None:
                        break
                    c["e_cand"] += investigate(c, a)
            c["revisit_looks"] += sum(c["used"].values()) - looks0
            c["e_cand"] += pre_spent
            end = maybe_recover(c)
            if end is not None:
                pos = end
            leave(c)

    spend(t_line(pos, (0.0, 0.0), auv.v_survey), survey_prop, SW["gpu_light"])  # return to launch
    if cfg.depth:
        spend(cfg.depth / auv.v_vert, auv.ascend_payload_W if st["payload"] else auv.ascend_W, 0.0, hold=False)
    dive_Wh = [st["E"] / 3600]

    if strategy == "two_phase":
        # Second dive: fresh battery, GPS fix at launch (0, 0), visit the shortlist nearest-first.
        st["T"] += cfg.turnaround_s
        E0 = st["E"]
        todo = [c for c in cands if c["b"][TARGET] > cfg.shortlist_ratio * prior[TARGET]]
        pos = np.zeros(2)  # dive 2 starts at launch
        while todo:
            c = todo.pop(int(np.argmin([np.hypot(c["ev"]["x"] - pos[0], c["ev"]["y"] - pos[1])
                                        for c in todo])))
            xy = np.array([c["ev"]["x"], c["ev"]["y"]])
            d = float(np.hypot(*(xy - pos)))
            # logged-position error from the survey + drift over this leg (GPS/USBL fix before each leg)
            sigma = cfg.dr_drift * np.hypot(c["ev"]["s"], d)
            box = 6 * sigma if 3 * sigma > cfg.reacq_tol else 0.0  # mow a 6-sigma box to find it again
            t_search = (box ** 2 / cfg.lane_spacing + box) / auv.v_survey if box else 0.0
            need = ((auv.hotel_W + survey_prop + SW["gpu_light"]) * d / auv.v_survey
                    + survey_W * t_search + sum(action_cost_J(a) for a in ACTIONS) + return_J(xy))
            if st["E"] - E0 + need > budget_J:
                break  # this visit plus the trip home would exceed the second battery
            spend(d / auv.v_survey, survey_prop, SW["gpu_light"])
            e0 = st["E"]
            if t_search:
                spend(t_search, survey_prop, base_W)
            c["at"] = True
            for a in ACTIONS:
                investigate(c, a)
            c["e_cand"] += st["E"] - e0
            maybe_recover(c, E0, at_xy=xy)  # dive 2 is at the object, not on a lane
            pos = xy
        spend(np.hypot(*pos) / auv.v_survey, survey_prop, SW["gpu_light"])  # return to launch
        dive_Wh.append((st["E"] - E0) / 3600)

    results = [dict(id=c["ev"]["id"], true=c["true"], belief=c["b"], pred=int(np.argmax(c["b"])), used=c["used"],
                    recovered=c["recovered"], e_cand_kJ=c["e_cand"] / 1000, trace=c["trace"],
                    revisited=c["revisited"], revisit_looks=c["revisit_looks"],
                    x=c["ev"]["x"], y=c["ev"]["y"]) for c in cands]
    n_targets = cfg.counts[0]
    tp = sum(r["recovered"] and r["true"] == TARGET for r in results)
    fp = sum(r["recovered"] and r["true"] != TARGET for r in results)
    binary_acc = np.mean([(r["belief"][TARGET] >= 0.5) == (r["true"] == TARGET)
                          for r in results]) if results else np.nan
    rec = [r for r in results if r["recovered"]]
    outcome = "none" if not rec else ("target" if rec[0]["true"] == TARGET else "wrong")
    return dict(strategy=strategy, recall=tp / n_targets, false_recoveries=fp, outcome=outcome,
                surface_s=st["T"], reserve_ok=st["E"] <= budget_J + 1e-6,
                binary_acc=binary_acc, energy_Wh=st["E"] / 3600, time_h=st["T"] / 3600,
                sensor_Wh=st["E_sensor"] / 3600, coverage=coverage, aborted=aborted,
                max_dive_Wh=max(dive_Wh), results=results)


# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------
STRATS = ["survey_only", "two_phase", "always_on", "inspect_all", "rule_based", "fixed_order", "adaptive"]
COLORS = dict(survey_only="#999999", two_phase="#e6ab02", always_on="#d95f02",
              inspect_all="#7570b3", rule_based="#66a61e", fixed_order="#e7298a", adaptive="#1b9e77")
SEED = 0  # change this (or pass --seed N) to draw a different set of random worlds

def monte_carlo(cfg, auv, n_runs=200, seed=SEED, strats=STRATS):
    """Each run gets an independent world derived from `seed` (its observation draws are keyed
    inside the world). Different seeds give non-overlapping sets of worlds."""
    out = {s: [] for s in strats}
    for run_ss in np.random.SeedSequence(seed).spawn(n_runs):
        world_ss, _ = run_ss.spawn(2)  # second child unused; kept so worlds match earlier versions
        world = make_world(np.random.default_rng(world_ss), cfg, auv)
        for s in strats:  # same world and same keyed observation draws for every strategy
            out[s].append(run_mission(s, world, auv, cfg))
    return out

def summarize(out):
    keys = ["recall", "false_recoveries", "coverage", "energy_Wh", "time_h", "sensor_Wh"]
    print(f"{'strategy':<12}" + "".join(f"{k:>18}" for k in keys))
    for s, runs in out.items():
        print(f"{s:<12}" + "".join(f"{np.nanmean([r[k] for r in runs]):>18.3f}" for k in keys))

def plot_comparison(out, fname="fig_strategy_comparison.png"):
    metrics = [("recall", "Targets recovered (fraction)"),
               ("false_recoveries", "False recoveries per mission"),
               ("energy_Wh", "Mission energy (Wh)"),
               ("time_h", "Mission time incl. turnaround (h)")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    strats = list(out)
    for ax, (k, title) in zip(axes, metrics):
        vals = [[r[k] for r in out[s]] for s in strats]
        ax.bar(strats, [np.mean(v) for v in vals], yerr=[np.std(v) for v in vals],
               color=[COLORS[s] for s in strats], capsize=4)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)

def plot_effort_by_class(out, fname="fig_effort_by_class.png"):
    """Shows where the adaptive planner spends energy: little on false alarms."""
    fig, ax = plt.subplots(figsize=(6, 3.4))
    w = 0.38
    for j, s in enumerate(["inspect_all", "adaptive"]):
        means = []
        for c in range(K):
            e = [r["e_cand_kJ"] for run in out[s] for r in run["results"] if r["true"] == c]
            means.append(np.mean(e) if e else 0)
        ax.bar(np.arange(K) + (j - 0.5) * w, means, w, label=s,
               color=["#7570b3", "#1b9e77"][j])
    ax.set_xticks(range(K))
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("Investigation energy per candidate (kJ)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fname, dpi=150)

def plot_visibility_sweep(cfg, auv, fname="fig_visibility_sweep.png", n_runs=100, seed=SEED):
    """Which actions the adaptive planner picks as the water gets more turbid."""
    vis = np.linspace(0.1, 1.0, 7)
    usage = {a.name: [] for a in ACTIONS}
    recall = []
    for v in vis:
        c = Config(**{**cfg.__dict__, "visibility": v})
        runs = monte_carlo(c, auv, n_runs, seed, strats=["adaptive"])["adaptive"]
        cands = [r for run in runs for r in run["results"]]
        for a in ACTIONS:
            usage[a.name].append(np.mean([r["used"][a.name] for r in cands]))
        recall.append(np.mean([run["recall"] for run in runs]))
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for name, u in usage.items():
        ax.plot(vis, u, marker="o", label=name)
    ax.set_xlabel("Water visibility (0 = turbid, 1 = clear)")
    ax.set_ylabel("Uses per candidate")
    ax2 = ax.twinx()
    ax2.plot(vis, recall, "k--", label="recall")
    ax2.set_ylabel("Target recall")
    ax2.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)

def plot_sss_quality(cfg, auv, fname="fig_sss_quality.png"):
    """Side-scan look quality vs ground range and target aspect (the geometry the planner exploits)."""
    y = np.linspace(0.5, cfg.sss_range, 200)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for deg, ls in [(0, "-"), (45, "--"), (90, ":")]:
        q = [sss_quality(yy, np.radians(deg), cfg.altitude, auv.v_survey, cfg.sss_range) for yy in y]
        ax.plot(y, q, ls, color="k", label=f"aspect {deg}° ({'broadside' if deg == 0 else 'end-on' if deg == 90 else 'oblique'})")
    ax.axvline(cfg.repass_standoff, color="#1b9e77", lw=1)
    ax.text(cfg.repass_standoff + 0.5, 0.96, "re-pass standoff", color="#1b9e77", fontsize=8)
    ax.set_xlabel("Ground range to object (m)")
    ax.set_ylabel("Look quality q")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Altitude {cfg.altitude} m, range setting {cfg.sss_range} m", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)

PARETO_SWEEPS = {"adaptive": ("lam", [0.002, 0.004, 0.008, 0.015, 0.03, 0.06]),
                 "rule_based": ("cand_budget_kJ", [10, 20, 30, 45, 60, 90]),
                 # survey scores leave 3 belief levels (~0.2x, 0.3x, 2.5x the base rate):
                 # revisit all, mid + top bins, top bin only
                 "two_phase": ("shortlist_ratio", [0.1, 0.25, 1.0])}

def plot_pareto(cfg, auv, fname="fig_pareto.png", n_runs=100, seed=SEED):
    """Recall vs energy and vs time, sweeping each strategy's own operating knob."""
    pts = {}
    for s, (knob, vals) in PARETO_SWEEPS.items():
        pts[s] = []
        for v in vals:
            runs = monte_carlo(replace(cfg, **{knob: v}), auv, n_runs, seed, strats=[s])[s]
            pts[s].append([np.mean([r[k] for r in runs]) for k in ("energy_Wh", "time_h", "recall",
                                                                    "false_recoveries")] + [v])
    single = monte_carlo(cfg, auv, n_runs, seed, strats=["survey_only", "always_on", "inspect_all"])
    for s, runs in single.items():
        pts[s] = [[np.mean([r[k] for r in runs]) for k in ("energy_Wh", "time_h", "recall",
                                                           "false_recoveries")] + [None]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, xi, xlabel in [(axes[0], 0, "Mission energy (Wh)"), (axes[1], 1, "Mission time (h)")]:
        for s, p in pts.items():
            p = np.array([row[:4] for row in p], float)
            ax.plot(p[:, xi], p[:, 2], "o-" if len(p) > 1 else "o", color=COLORS[s], label=s, ms=6)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Target recall")
        ax.set_ylim(-0.02, 1.02)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Matched-budget comparison (each curve sweeps that strategy's knob)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    print("\nPareto points (energy Wh, time h, recall, false recoveries, knob):")
    for s, p in pts.items():
        for row in p:
            print(f"  {s:<12} {row[0]:7.1f} {row[1]:6.2f} {row[2]:6.3f} {row[3]:6.2f}   {row[4]}")
    return pts

MISMATCH_CASES = {"matched": {},
                  "sensors 30% noisier": dict(mismatch=0.3),
                  "planner ignores\ncorrelation": dict(rho_planner=0.0),
                  "both": dict(mismatch=0.3, rho_planner=0.0)}

def plot_mismatch(cfg, auv, fname="fig_model_mismatch.png", n_runs=100, seed=SEED):
    """Robustness when the planner's sensor models are wrong."""
    strats = ["two_phase", "inspect_all", "rule_based", "adaptive"]
    res = {}
    for case, kw in MISMATCH_CASES.items():
        out = monte_carlo(replace(cfg, **kw), auv, n_runs, seed, strats=strats)
        res[case] = {s: [np.mean([r[k] for r in out[s]]) for k in ("recall", "false_recoveries", "energy_Wh")]
                     for s in strats}
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    w = 0.8 / len(strats)
    x = np.arange(len(MISMATCH_CASES))
    for ax, i, title in zip(axes, range(3), ["Target recall", "False recoveries per mission",
                                             "Mission energy (Wh)"]):
        for j, s in enumerate(strats):
            ax.bar(x + (j - (len(strats) - 1) / 2) * w, [res[c][s][i] for c in MISMATCH_CASES], w,
                   color=COLORS[s], label=s)
        ax.set_xticks(x)
        ax.set_xticklabels(list(MISMATCH_CASES), fontsize=8)
        ax.set_title(title, fontsize=10)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    print("\nModel mismatch (recall, false recoveries, energy Wh):")
    for case in MISMATCH_CASES:
        print("  " + case.replace("\n", " "))
        for s in strats:
            r = res[case][s]
            print(f"    {s:<12} {r[0]:6.3f} {r[1]:6.2f} {r[2]:7.1f}")
    return res

def plot_example_map(cfg, auv, seed=1, fname="fig_example_mission.png"):
    """Single illustrative mission; seed fixed so the example figure stays the same."""
    world = make_world(np.random.default_rng(seed), cfg, auv)
    res = run_mission("adaptive", world, auv, cfg)
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    for i, x in enumerate(world["lanes_x"]):
        ax.plot([x, x], [0, cfg.length], color="#bbbbbb", lw=1)
        if i < len(world["lanes_x"]) - 1:
            yy = cfg.length if i % 2 == 0 else 0
            ax.plot([x, world["lanes_x"][i + 1]], [yy, yy], color="#bbbbbb", lw=1)
    marks = ["*", "s", "^", "x"]
    cols = ["#d62728", "#1f77b4", "#7f7f7f", "#2ca02c"]
    for c in range(K):
        pts = [r for r in res["results"] if r["true"] == c]
        if pts:
            ax.scatter([r["x"] for r in pts], [r["y"] for r in pts], marker=marks[c],
                       c=cols[c], s=[40 + 6 * r["e_cand_kJ"] for r in pts], label=CLASSES[c])
    for r in res["results"]:
        if r["recovered"]:
            ax.scatter(r["x"], r["y"], s=260, facecolors="none", edgecolors="k")
    ax.set_title("Adaptive mission (marker size = energy spent, circle = recovered)",
                 fontsize=9)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(fname, dpi=150)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--clutter", choices=list(CLUTTER), default="low")
    ap.add_argument("--det-stats", default=None, help="det_stats.json from the notebook (optional)")
    args, _ = ap.parse_known_args()  # ignore extra args (e.g. Jupyter/Colab "-f kernel.json")
    if args.det_stats:
        load_det_stats(args.det_stats)
    auv, cfg = AUV(), with_clutter(Config(p_detect=(P_DETECT_GATE, 0.7, 0.8)), args.clutter)
    print(f"seed = {args.seed}, runs = {args.runs}, clutter = {args.clutter} "
          f"({cfg.n_fa_expected:.1f} false-alarm contacts expected in the box)")
    print(f"Hull: L={auv.length} m, D={auv.diameter} m, displaced volume "
          f"{auv.displaced_volume*1000:.1f} L -> buoyancy {auv.displaced_volume*auv.rho:.1f} kg")
    print(f"Propulsion power: {auv.prop_power(auv.v_survey):.1f} W @ {auv.v_survey} m/s, "
          f"{auv.prop_power(auv.v_inspect):.1f} W @ {auv.v_inspect} m/s")
    print(f"Turn radius: {auv.turn_radius(auv.v_survey):.1f} m @ survey, "
          f"{auv.turn_radius(auv.v_inspect):.1f} m @ inspect; "
          f"re-pass look quality {sss_quality(cfg.repass_standoff, 0, cfg.altitude, auv.v_survey, cfg.sss_range):.2f}; "
          f"FLS quality {fls_quality(cfg.fls_end_range):.2f} at {cfg.fls_end_range} m\n")
    out = monte_carlo(cfg, auv, args.runs, args.seed)
    summarize(out)
    plot_comparison(out)
    plot_effort_by_class(out)
    plot_sss_quality(cfg, auv)
    plot_visibility_sweep(cfg, auv, seed=args.seed)
    plot_pareto(cfg, auv, n_runs=max(args.runs // 2, 1), seed=args.seed)
    plot_mismatch(cfg, auv, n_runs=max(args.runs // 2, 1), seed=args.seed)
    plot_example_map(cfg, auv)
    print("\nSaved: fig_strategy_comparison.png, fig_effort_by_class.png, fig_sss_quality.png, "
          "fig_visibility_sweep.png, fig_pareto.png, fig_model_mismatch.png, fig_example_mission.png")
