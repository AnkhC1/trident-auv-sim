"""Step-3 checks for trident_adaptive_sim.py. Run: python -m pytest -q test_score_model.py"""
import numpy as np
from dataclasses import replace
import trident_adaptive_sim as sim

CFG = sim.Config()
LR = sim.WRECK_ROW / np.asarray(CFG.seafloor_row) * np.sum(CFG.seafloor_row)


def test_rows_are_distributions():
    for name in sim.CLUTTER:
        M = sim.score_model(sim.with_clutter(CFG, name))
        assert M.shape == (sim.K, 3)
        assert np.allclose(M.sum(axis=1), 1)
        assert (M >= 0).all()


def test_top_bin_multiplies_target_odds_by_likelihood_ratio():
    M = sim.score_model(CFG)
    b = np.array([0.05, 0.10, 0.25, 0.60])
    for z in range(3):
        post = sim.bayes_update(b, M, z)
        odds_ratio = (post[0] / post[3]) / (b[0] / b[3])   # target vs. false alarm
        assert np.isclose(odds_ratio, LR[z])
    assert LR[2] > 1 > LR[0]                               # top bin raises P(target), bottom lowers it


def test_alpha_endpoints():
    M1 = sim.score_model(replace(CFG, alpha_rock=1.0, alpha_debris=1.0))
    assert np.allclose(M1[2], sim.WRECK_ROW) and np.allclose(M1[1], sim.WRECK_ROW)
    M0 = sim.score_model(replace(CFG, alpha_rock=0.0, alpha_debris=0.0))
    assert np.allclose(M0[2], M0[3]) and np.allclose(M0[1], M0[3])


def test_false_alarms_come_from_box_area_and_stay_in_the_box():
    """Review fix 1: contacts = density x box area (not route length x swath)."""
    assert np.isclose(CFG.n_fa_expected, 135.1 * 0.25)
    assert np.isclose(sim.with_clutter(CFG, "high").n_fa_expected, 693.6 * 0.25)
    n = []
    for k in range(200):
        w = sim.make_world(np.random.default_rng(k), CFG, sim.AUV())
        fa = [e for e in w["events"] if e["cls"] == 3]
        assert all(0 <= e["x"] <= CFG.width and 0 <= e["y"] <= CFG.length for e in fa)
        n.append(len(fa))
    assert abs(np.mean(n) - CFG.n_fa_expected) < 1.5


def test_detection_prior_uses_measured_gate():
    assert CFG.p_detect[0] == sim.P_DETECT_GATE == 0.681
    p = sim.detection_prior(CFG)
    n = np.array([2 * 0.681, 6 * 0.7, 10 * 0.8, CFG.n_fa_expected])
    assert np.allclose(p, n / n.sum())


def test_same_seed_same_result_and_energy_accounting():
    auv = sim.AUV()
    a = sim.monte_carlo(CFG, auv, n_runs=3, seed=7)
    b = sim.monte_carlo(CFG, auv, n_runs=3, seed=7)
    for s in sim.STRATS:
        for ra, rb in zip(a[s], b[s]):
            assert ra["energy_Wh"] == rb["energy_Wh"] and ra["recall"] == rb["recall"]
            assert 0 <= ra["recall"] <= 1
    # with a battery big enough that nothing aborts, powering every sensor can only cost more
    big = sim.monte_carlo(CFG, sim.AUV(battery_Wh=1e6), n_runs=3, seed=7, strats=["always_on", "inspect_all"])
    for ra, rb in zip(big["always_on"], big["inspect_all"]):
        assert not ra["aborted"] and not rb["aborted"]
        assert ra["energy_Wh"] >= rb["energy_Wh"]


def test_top_bin_candidates_are_investigated_not_dismissed():
    """Regression: with measured clutter, a top-bin score must leave a candidate open."""
    for name in sim.CLUTTER:
        cfg = sim.with_clutter(CFG, name)
        p = sim.detection_prior(cfg)
        M = sim.score_model(cfg)
        top, low = sim.bayes_update(p, M, 2)[0], sim.bayes_update(p, M, 0)[0]
        assert cfg.reject_ratio * p[0] < top < cfg.conf_target
        assert low <= cfg.reject_ratio * p[0]



def test_fls_replaces_mbes():
    names = [a.name for a in sim.ACTIONS]
    assert "fls_approach" in names and not any("mbes" in n for n in names)
    assert "mbes" not in sim.SENSOR_W and "fls" in sim.ALL_SENSORS
    assert "fls_approach" in sim.RUNNER_UP_ACTION.values() and "fls_approach" in sim.FALLBACK
    fls = next(a for a in sim.ACTIONS if a.name == "fls_approach")
    assert fls.turns == 0                                   # approach run, no lateral pass and turn


def test_fls_quality_rises_as_range_closes():
    q = [sim.fls_quality(R) for R in (40, 30, 20, 10, 5)]
    assert all(b > a for a, b in zip(q, q[1:])) and 0 < q[0] and q[-1] < 1
    # at q -> 1 the model is the close-range matrix; far away it tends toward uninformative
    assert np.allclose(sim.fls_model(1e-3), sim.M_FLS_BEST, atol=1e-6)



def test_camera_free_looks_can_confirm_a_target():
    """Sonar should work in turbid water: two FLS approaches (different headings) plus the
    magnetometer can lift a top-bin candidate past the recovery threshold in both scenarios."""
    for name in sim.CLUTTER:
        cfg = sim.with_clutter(CFG, name)
        b = sim.bayes_update(sim.detection_prior(cfg), sim.score_model(cfg), 2)
        M = sim.fls_model(cfg.fls_end_range)
        for z_model in (M, M, sim.M_MAG):          # 2nd FLS look independent: new heading
            b = sim.bayes_update(b, z_model, 0)
        assert b[0] >= cfg.conf_target


def test_turbid_water_still_recovers_targets():
    out = sim.monte_carlo(replace(CFG, visibility=0.1), sim.AUV(), n_runs=40, seed=3, strats=["adaptive"])
    assert np.mean([r["recall"] for r in out["adaptive"]]) > 0



def test_no_transit_for_candidates_dismissed_on_the_track():
    """Review fix 2: a candidate that gets no inspection costs no transit energy."""
    out = sim.monte_carlo(CFG, sim.AUV(), n_runs=5, seed=11, strats=["adaptive", "fixed_order", "rule_based"])
    for runs in out.values():
        for run in runs:
            for r in run["results"]:
                if sum(r["used"].values()) == 0:
                    assert r["e_cand_kJ"] == 0.0


def test_observations_are_paired_across_strategies():
    """Review fix 3: the same contact gets the same survey score under every strategy."""
    w = sim.make_world(np.random.default_rng(5), CFG, sim.AUV())
    first = {s: {r["id"]: r["trace"][0] for r in sim.run_mission(s, w, sim.AUV(), CFG)["results"]}
             for s in sim.STRATS}
    ref = first["survey_only"]
    for s, d in first.items():
        common = set(d) & set(ref)
        assert common and all(d[i] == ref[i] for i in common), s


def test_no_dive_exceeds_the_usable_battery():
    """Review fix 4: feasibility (incl. the trip home) is checked before every segment and action."""
    auv = sim.AUV()
    usable = auv.battery_Wh * (1 - auv.reserve)
    for c in sim.CLUTTER:
        out = sim.monte_carlo(sim.with_clutter(CFG, c), auv, n_runs=5, seed=13)
        for runs in out.values():
            assert max(r["max_dive_Wh"] for r in runs) <= usable + 1e-6


def test_unaffordable_best_action_does_not_end_investigation():
    """Review fix 4 (F): with a per-candidate cap too small for the camera, adaptive still
    investigates with cheaper sensors instead of stopping."""
    out = sim.monte_carlo(replace(CFG, cand_budget_kJ=12.0), sim.AUV(), n_runs=10, seed=17, strats=["adaptive"])
    used = [r["used"] for run in out["adaptive"] for r in run["results"]]
    assert sum(u["camera"] for u in used) == 0 and sum(u["fls_approach"] for u in used) > 0


def test_fixed_order_follows_its_order():
    """Review fix 5: with gain gating off, the fixed policy always starts with the first action."""
    cfg = replace(CFG, fixed_use_gain=False)
    out = sim.monte_carlo(cfg, sim.AUV(), n_runs=5, seed=19, strats=["fixed_order"])
    for run in out["fixed_order"]:
        for r in run["results"]:
            u = r["used"]
            if sum(u.values()):
                assert u[cfg.fixed_order[0]] >= 1


def test_energy_is_conserved_across_survey_candidates_and_return():
    """Round-2 fixes: outbound leg flown, each candidate's e_cand holds all its energy (transit
    included, counted once), so mission energy = outbound + track + return + sum(e_cand)."""
    auv = sim.AUV(battery_Wh=1e6)
    cfg = replace(CFG, recover_s=0.0)
    for s in ["adaptive", "fixed_order", "rule_based", "inspect_all"]:
        for seed in (3, 4):
            w = sim.make_world(np.random.default_rng(seed), cfg, auv)
            r = sim.run_mission(s, w, auv, cfg)
            assert not r["aborted"]
            v, P = auv.v_survey, auv.prop_power(auv.v_survey)
            leg_W = auv.hotel_W + P + sim.SENSOR_W["gpu_light"]
            track_W = auv.hotel_W + P + sim.SENSOR_W["sss"] + sim.SENSOR_W["gpu_light"]
            out_back = (w["lanes_x"][0] + np.hypot(*w["end_xy"])) / v * leg_W
            track = sim.track_time(w, 0, w["track_len"]) * track_W
            cands = sum(c["e_cand_kJ"] for c in r["results"]) * 1000
            assert abs(r["energy_Wh"] * 3600 - (out_back + track + cands)) < 1e-6 * r["energy_Wh"] * 3600, s


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
