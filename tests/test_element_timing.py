"""Element timing: the plan's limits, and recovering a bowed face from pair loudness despite trigger jitter."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from openlifu_verification.preset_foci import element_positions_mm, load_preset

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


et = _load("element_timing")
eta = _load("element_timing_analysis")
POS = element_positions_mm()


def test_plan_covers_every_element_and_stays_inside_the_clinical_limits():
    base = load_preset()
    assert base.apodization.sum(1).max() == et.MAX_ACTIVE
    plan = et.make_plan(POS, 36, 2, 1)
    for o in (0, 1):
        assert sorted(p["element"] for t in plan if t["order"] == o for p in t["pulses"] if p["kind"] == "single") == \
            [e for e in range(1, 65) if e != 36]
    slots = [[(j, i) for j, t in enumerate(plan) if t["order"] == o for i, p in enumerate(t["pulses"])
              if p["kind"] == "single" and p["element"] == 33][0][1] for o in (0, 1)]
    assert plan[-1]["part"] == "groups" and slots is not None
    for j, t in enumerate(plan):
        pp = et.train_preset(base, t, 36, str(j))
        assert pp.n_foci <= 16 and pp.apodization.sum(1).max() <= et.MAX_ACTIVE
        assert pp.delays_s.max() == pytest.approx(0.0 if t["part"] == "groups" else 0.625e-6)


def _readings(lead, k, offset=(0.0, 0.0), noise=0.01, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    p = POS + np.array([*offset, 0.0])
    for q, h in enumerate([(0, 0, 55), (12, 0, 55), (-12, 0, 55), (0, 12, 55), (0, -12, 55)]):
        R = np.linalg.norm(np.array(h, float) - p, axis=1)
        A = 300 / R * np.exp(1j * (lead - k * R))
        for j, t in enumerate(et.make_plan(POS, 36, 2, 1)):
            for i, pu in enumerate(t["pulses"]):
                s = sum(A[e - 1] * (np.exp(-1j * np.pi / 2) if pu["kind"] == "pair90" and e == 36 else 1) for e in pu["elements"])
                s *= np.exp(1j * rng.uniform(-np.pi, np.pi))              # any trigger jitter at all
                rows.append(dict(train=j, order=t["order"], point=q, repeat=0, kind=pu["kind"], element=pu["element"],
                                 name=pu.get("name", ""), x_mm=h[0], y_mm=h[1], z_mm=h[2], amp_kpa=abs(s) + rng.normal(0, noise)))
    return rows


def test_pair_loudness_recovers_a_bowl_under_random_trigger_phase():
    k = 2 * np.pi * 400e3 / 1482.0 * 1e-3
    r2 = (POS[:, :2] ** 2).sum(1) / 17.5 ** 2
    lead = np.radians(30.0) * r2
    r = eta.solve([x for x in _readings(lead, k) if x["kind"] != "group"], POS, 36, k)
    c, se, rest = eta.shape(np.degrees(r["lead"]), POS)
    assert c[3] == pytest.approx(30.0, abs=1.0) and abs(c[1]) < 1.5 and abs(c[2]) < 1.5 and rest.std() < 1.5
    flat = eta.solve([x for x in _readings(0 * lead, k) if x["kind"] != "group"], POS, 36, k)
    assert abs(eta.shape(np.degrees(flat["lead"]), POS)[0][3]) < 1.0


def test_neighbour_loading_is_recovered_from_groups():
    k = 2 * np.pi * 400e3 / 1482.0 * 1e-3
    names = et.groups(POS)
    D = np.linalg.norm(POS[:, None, :2] - POS[None, :, :2], axis=2); N = (D > 4) & (D < 6)
    for true in (0j, -0.11 - 0.09j):
        fields, G = {}, []
        for q, h in enumerate([(0, 0, 55), (12, 0, 55), (-12, 0, 55), (0, 12, 55), (0, -12, 55)]):
            R = np.linalg.norm(np.array(h, float) - POS, axis=1); E = 500 / R * np.exp(-1j * k * R)
            fields.update({(q, i + 1): E[i] for i in range(64)})
            for n, els in names.items():
                ix = np.array(els) - 1
                G.append(dict(group=n, point=q, measured_kpa=abs((E[ix] * (1 + true * N[np.ix_(ix, ix)].sum(1))).sum())))
        b, before, after = eta.neighbour_loading(G, fields, names, POS)
        assert abs(b - true) < 0.005 and after < 0.05


@pytest.mark.slow
def test_element_timing_on_the_fake_tank(tmp_path):
    import json
    v14 = et.v14
    sess = tmp_path / "sess"
    common = ["--fake", "--session", str(sess), "--arm-delay-s", "0", "--refire-after-s", "0.01"]
    v14.main(["session", *common, "--water-temp-c", "22"])
    v14.main(["depth", *common, "--repeats", "4"])
    v14.main(["align", *common])
    et.main([*common, "--fake-bow-mm", "0.3", "--orders", "1", "--repeats", "1"])
    eta.main([str(sess)])
    s = json.loads((sess / "element_timing" / "analysis" / "summary.json").read_text())
    assert s["bowl_deg_at_17p5mm"] == pytest.approx(0.3 / 3.7 * 360, abs=6)
    b = s["neighbour_loading"]
    assert abs(complex(b["real"], b["imag"])) < 0.03           # the fake tank has none
    assert all(abs(v) < 0.6 for v in s["groups_median_difference_db"].values())
