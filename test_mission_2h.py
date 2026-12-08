"""Checks for the two-hour single-target sortie. Run: python -m pytest -q test_mission_2h.py"""
import numpy as np
from dataclasses import replace
import trident_adaptive_sim as sim
import trident_mission_2h as m

AUV = m.TRIDENT


def _runs(clutter, n=4, seed=21, policies=m.POLICIES):
    return m.run_policies(sim.with_clutter(m.MISSION, clutter), AUV, n, seed, policies)


def test_every_sortie_surfaces_in_time_with_the_reserve():
    t_limit = m.MISSION.deadline_s - m.MISSION.time_reserve_s
    usable = AUV.battery_Wh * (1 - AUV.reserve)
    for c in sim.CLUTTER:
        for p, runs in _runs(c).items():
            for r in runs:
                assert r["surface_s"] <= t_limit + 1e-6, (c, p, r["surface_s"])
                assert r["energy_Wh"] <= usable + 1e-6 and r["reserve_ok"], (c, p)


def test_sortie_ends_at_the_first_recovery():
    for p, runs in _runs("low", n=12).items():
        for r in runs:
            rec = [i for i, c in enumerate(r["results"]) if c["recovered"]]
            assert len(rec) <= 1, p
            if rec and m.POLICIES[p][0] not in ("survey_then_inspect", "survey_then_adaptive"):
                assert rec[0] == len(r["results"]) - 1, p  # no contact handled after it


def test_carrying_the_object_home_costs_energy():
    cfg = replace(sim.with_clutter(m.MISSION, "low"), current=(0.0, 0.0), inspect_dz=0.0)  # recoveries are common here
    light = replace(AUV, payload_W=0.0, ascend_payload_W=AUV.ascend_W)
    for ss in np.random.SeedSequence(5).spawn(300):
        w = sim.make_world(np.random.default_rng(ss.spawn(2)[0]), cfg, AUV)
        a, b = sim.run_mission("adaptive", w, AUV, cfg), sim.run_mission("adaptive", w, light, cfg)
        if a["outcome"] != "none" and b["outcome"] == a["outcome"] and a["surface_s"] == b["surface_s"]:
            assert a["energy_Wh"] > b["energy_Wh"]
            return
    raise AssertionError("no recovered sortie found to compare")


def test_survey_first_policies_finish_the_survey_before_inspecting():
    pols = {k: m.POLICIES[k] for k in ("survey, then inspect", "survey, then adaptive")}
    for c in sim.CLUTTER:
        for runs in _runs(c, n=6, policies=pols).values():
            for r in runs:
                if any(sum(x["used"].values()) for x in r["results"]):
                    assert r["coverage"] == 1.0 or r["aborted"]


def test_no_inspection_that_could_not_be_followed_by_recovery():
    """Single-target sortie: an inspection is only started if recovering the object and getting
    home would still fit, so a confident candidate is always recovered."""
    for p, runs in _runs("low", n=12).items():
        for r in runs:
            for c in r["results"]:
                if c["belief"][sim.TARGET] >= m.MISSION.conf_target and sum(c["used"].values()):
                    assert c["recovered"], p


def test_smaller_objects_give_weaker_close_looks():
    q = [sim.fls_quality(5.0, L) for L in (0.25, 0.5, 1.0)]
    assert q[0] < q[1] < q[2] and q[2] == sim.fls_quality(5.0)
    s = [sim.sss_quality(30, 0, 10, 1.5, 50, L) for L in (0.25, 0.5, 1.0)]
    assert s[0] < s[1] < s[2] and s[2] == sim.sss_quality(30, 0, 10, 1.5, 50)


def test_vehicle_numbers_match_the_spec():
    assert abs(AUV.prop_power(1.5) - 153) < 2          # C_dA 0.031, eta 0.35
    assert 12 < AUV.hold_W < 22                         # +4 N depth holding, spec ~15-20 W
    assert AUV.battery_Wh * (1 - AUV.reserve) == 2016


def test_revisit_hybrids_keep_every_in_survey_success():
    """adaptive + revisit flies exactly the adaptive policy until the survey ends, so on the same
    world it succeeds whenever adaptive does (and fixed_order + revisit likewise)."""
    pols = {k: m.POLICIES[k] for k in ("adaptive", "adaptive + revisit", "fixed_order (gain)", "fixed_order + revisit")}
    for c in sim.CLUTTER:
        out = _runs(c, n=25, policies=pols)
        for base, hyb in (("adaptive", "adaptive + revisit"), ("fixed_order (gain)", "fixed_order + revisit")):
            for a, b in zip(out[base], out[hyb]):
                if a["outcome"] == "target":
                    assert b["outcome"] == "target"


def test_no_revisit_trip_without_a_look():
    """Round-4 fix 4a: the vehicle only travels back to a contact if a look there clears the test."""
    pols = {k: m.POLICIES[k] for k in ("survey, then adaptive", "adaptive + revisit", "fixed_order + revisit")}
    for c in sim.CLUTTER:
        for runs in _runs(c, n=10, policies=pols).values():
            for r in runs:
                for x in r["results"]:
                    if x["revisited"]:
                        assert x["revisit_looks"] >= 1


def test_current_convention_is_consistent():
    """With no current, applying the current to every leg changes nothing."""
    cfg = replace(sim.with_clutter(m.MISSION, "low"), current=(0.0, 0.0))
    for ss in np.random.SeedSequence(8).spawn(5):
        w = sim.make_world(np.random.default_rng(ss.spawn(2)[0]), cfg, AUV)
        a = sim.run_mission("adaptive", w, AUV, replace(cfg, current_on_legs=False))
        b = sim.run_mission("adaptive", w, AUV, cfg)
        assert a["energy_Wh"] == b["energy_Wh"] and a["surface_s"] == b["surface_s"]


def test_cross_current_slows_the_detour_and_looks():
    """The first contact gets the same full inspection either way; in a 0.5 m/s current it costs more."""
    cfg = sim.with_clutter(m.MISSION, "low")
    w = sim.make_world(np.random.default_rng(9), cfg, AUV)
    still = sim.run_mission("inspect_all", w, AUV, replace(cfg, current_on_legs=False))["results"][0]
    moving = sim.run_mission("inspect_all", w, AUV, cfg)["results"][0]
    assert still["used"] == moving["used"] and sum(still["used"].values()) > 0
    assert moving["e_cand_kJ"] > 1.3 * still["e_cand_kJ"]


def test_closed_paths_conserve_energy():
    """Descent, detour, looks, climb and way back are all booked to the candidate: with no recovery
    and no deadline, sortie energy = dive + settle + outbound + track + sum(e_cand) + return + ascent."""
    cfg = replace(sim.with_clutter(m.MISSION, "low"), conf_target=1.01, deadline_s=np.inf, current=(0.0, 0.0))
    auv = replace(AUV, battery_Wh=1e7)
    for s in ("adaptive", "inspect_all"):
        for seed in (1, 2):
            w = sim.make_world(np.random.default_rng(seed), cfg, auv)
            r = sim.run_mission(s, w, auv, cfg)
            assert r["coverage"] == 1.0 and r["outcome"] == "none"
            v, P, gl = auv.v_survey, auv.prop_power(auv.v_survey), auv.sensor_W["gpu_light"]
            leg_W = auv.hotel_W + auv.hold_W + P + gl
            track_W = auv.hotel_W + auv.hold_W + P + auv.sensor_W["sss"] + gl
            vert = (auv.hotel_W + auv.descend_W + auv.hotel_W + auv.ascend_W) * cfg.depth / auv.v_vert
            settle = (auv.hotel_W + auv.hold_W + gl) * cfg.settle_s
            expect = vert + settle + w["lanes_x"][0] / v * leg_W + sim.track_time(w, 0, w["track_len"]) * track_W
            expect += sum(c["e_cand_kJ"] for c in r["results"]) * 1000 + np.hypot(*w["end_xy"]) / v * leg_W
            assert abs(r["energy_Wh"] * 3600 - expect) < 1e-6 * expect, s


def test_deadline_bar_blocks_survey_looks_when_time_is_precious():
    """With an enormous bar during the survey, the deadline-aware planner only inspects on revisits."""
    pols = {"d": ("deadline", {"mu0": 1e9})}
    for runs in _runs("low", n=8, policies=pols).values():
        for r in runs:
            for x in r["results"]:
                assert sum(x["used"].values()) == x["revisit_looks"]


def test_deadline_aware_keeps_the_wrong_object_rule():
    """Spare time never lowers the recovery bar: every recovery happens at P(target) >= conf_target."""
    pols = {k: m.POLICIES[k] for k in ("deadline-aware", "deadline-aware fixed")}
    for runs in _runs("low", n=12, policies=pols).values():
        for r in runs:
            for x in r["results"]:
                if x["recovered"]:
                    assert x["belief"][sim.TARGET] >= m.MISSION.conf_target
