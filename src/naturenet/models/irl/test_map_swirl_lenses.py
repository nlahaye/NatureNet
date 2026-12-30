"""Optional model terms of map_swirl used as lenses (plan 21): fixed switching, looking ahead, map-free action values, a small network.
    PYTHONPATH=src python -m pytest -q src/naturenet/models/irl/test_map_swirl_lenses.py
"""
import numpy as np
import pytest

from naturenet.models.irl import map_swirl as ms
from naturenet.models.irl import map_swirl_known as mk

SMALL = dict(size=90, n_animals=8, n_steps=120, n_classes=12, ring_edges_km=[0, 0.5, 1, 2], n_folds=2, l2_grid=[1, 10], n_starts=1,
             max_iter=60)
CFG = dict(groups=dict(env=["hill", "forest"]), switching=["hill"])


@pytest.fixture(scope="module")
def ch():
    o = {**mk.DEFAULT, **SMALL}
    tr, lay, _, _, grid, _ = mk.simulate("measured", o, np.random.default_rng(1))
    return mk.choices(tr, lay, grid, o)


def _em(pr, th):
    return [np.asarray(x) for x in ms._value_grad()["m"](th, pr.d, pr.sh)]


def test_old_models_keep_their_shape_and_key(ch):
    spec = dict(move=["ring", "persistence"], reward=["env"])
    pr = ms.Problem(ch, spec, CFG, np.ones(ch.n, bool), 2)
    assert len(pr.sh) == 5 and ms.extra_shapes(spec, 2) == () and ms.plan_of(spec) is None
    assert ms.plan_of(dict(spec, plan=dict(discount=0))) is None              # discount 0 is the one-step reward
    assert ms._key(ch, spec, CFG, 2) == ms._key(ch, dict(spec), CFG, 2)


def test_constant_switching_has_no_switch_terms(ch):
    spec = dict(move=["ring"], reward=["env"], constant_switching=True)
    pr = ms.Problem(ch, spec, CFG, np.ones(ch.n, bool), 2)
    assert pr.sh[4] == 0 and pr.switch_names == []
    assert ms.one_mode_name(dict(models=dict(a=dict(move=["ring"], reward=["env"]), b=dict(spec, share_reward="a"))), "b",
                            dict(spec, share_reward="a"))[0] == "a"


def test_bins_still_sum_to_one_with_every_term(ch):
    spec = dict(move=["ring", "persistence"], reward=["env"], plan=dict(discount=0.7, steps=2, neighbours=6), actions=dict(places=3),
                net=dict(hidden=4))
    pr = ms.Problem(ch, spec, CFG, np.ones(ch.n, bool), 2)
    th = np.random.default_rng(0).normal(0, 0.3, ms.n_params(pr.sh))
    tot = 0
    for b in range(ch.B):
        q = ms.Problem.__new__(ms.Problem)
        q.__dict__ = dict(pr.__dict__, d=dict(pr.d, bin=np.full(ch.n, b)))
        tot = tot + np.exp(_em(q, th)[0])
    assert np.allclose(tot[ch.open.all(1)], 1, atol=1e-4)


def test_lookahead_matches_a_direct_sum(ch):
    spec = dict(move=["ring"], reward=["env"], plan=dict(discount=0.5, steps=2, neighbours=5, reach_km=1.0, kernel=False))
    pr = ms.Problem(ch, spec, CFG, np.ones(ch.n, bool), 1)
    th = np.random.default_rng(2).normal(0, 0.5, ms.n_params(pr.sh))
    p, _ = ms._parts(th, pr.sh)
    i = 11
    r = np.asarray(pr.d["X"])[i] @ p["w"][0]
    nb, ok = np.asarray(pr.d["nb"])[i], np.asarray(pr.d["nb_ok"])[i]
    V = np.zeros_like(r)
    for _ in range(2):
        z = np.where(ok, (r + 0.5 * V)[nb], -np.inf)
        with np.errstate(divide="ignore"):
            V = np.where(ok.any(1), np.log(np.exp(z).sum(1) / np.maximum(ok.sum(1), 1)), 0)
    q = r + 0.5 * V
    eb, ec = _em(pr, th)
    assert np.isclose(ec[i, 0], q[0] - np.log(np.exp(q[0]) + np.exp(q[1:][ch.rival[i]]).sum()), atol=1e-4)
    v = ch.row[i] >= 0
    la, lo = ch.tab["latitude"].to_numpy(), ch.tab["longitude"].to_numpy()
    assert ok[v, 0].all() and np.allclose(la[ch.row[i][nb[v, 0]]], la[ch.row[i][v]])   # a drawn cell (or its twin) is its own nearest
    assert np.allclose(lo[ch.row[i][nb[v, 0]]], lo[ch.row[i][v]])


def test_actions_add_to_the_bin_utilities(ch):
    spec = dict(move=["ring"], actions=dict(places=2))
    pr = ms.Problem(ch, spec, CFG, np.ones(ch.n, bool), 1)
    th = np.random.default_rng(3).normal(0, 0.5, ms.n_params(pr.sh))
    p, _ = ms._parts(th, pr.sh)
    assert p["act"].shape == (1, 8, 9) and set(np.unique(np.asarray(pr.d["act_i"]))) <= set(range(8))
    i = 4
    u = np.asarray(pr.d["M"])[i] @ p["move"][0] + p["act"][0][int(pr.d["act_i"][i])][np.asarray(pr.d["act_dir"])]
    eb, _ = _em(pr, th)
    assert np.isclose(eb[i, 0], u[ch.bin[i]] - np.log(np.exp(u).sum()), atol=1e-4)


def test_network_with_zero_output_is_the_linear_reward(ch):
    lin = ms.Problem(ch, dict(move=["ring"], reward=["env"]), CFG, np.ones(ch.n, bool), 1)
    net = ms.Problem(ch, dict(move=["ring"], reward=["env"], net=dict(hidden=3)), CFG, np.ones(ch.n, bool), 1)
    th = np.random.default_rng(4).normal(0, 0.5, ms.n_params(lin.sh))
    p, _ = ms._parts(net.zeros(1), net.sh)
    assert np.abs(p["net_in"]).sum() > 0 and not p["net_out"].any()          # the network starts able to learn, and adds nothing yet
    p.update(move=th[:lin.sh[1]].reshape(1, -1), w=th[lin.sh[1]:].reshape(1, -1))
    th2 = np.concatenate([np.asarray(p[a]).ravel() for a in p])
    assert np.allclose(_em(lin, th)[1], _em(net, th2)[1], atol=1e-5)


def test_lenses_fit_and_two_modes_start(ch):
    cfg = dict(CFG, n_folds=2, l2_grid=[1, 10], n_starts=1, max_iter=30)
    test = np.isin(ch.uid, np.unique(ch.uid)[:3])
    for spec in (dict(move=["ring", "persistence"], reward=["env"], constant_switching=True),
                 dict(move=["ring", "persistence"], reward=["env"], plan=dict(discount=0.5, steps=2, neighbours=6)),
                 dict(move=["ring", "persistence"], actions=dict(places=2)),
                 dict(move=["ring", "persistence"], reward=["env"], net=dict(hidden=4))):
        one = ms.fit_fold(ch, spec, cfg, test, 1)
        two = ms.fit_fold(ch, spec, cfg, test, 2, one=one)
        assert np.isfinite(one["logp_total"]).all() and np.isfinite(two["logp_total"]).all()
        assert np.allclose(two["modes"].sum(1), 1, atol=1e-4)
    lin = ms.fit_fold(ch, dict(move=["ring", "persistence"], reward=["env"]), cfg, test, 1)
    assert lin["logp_total"][~test].mean() <= one["logp_total"][~test].mean() + 0.02   # the network can only add on the fitted steps


def test_start_from_uses_the_one_mode_fit_without_tying(ch):
    a = dict(move=["ring"], reward=["env"])
    b = dict(a, start_from="a", constant_switching=True)
    cfg = dict(CFG, models=dict(a=a, b=b), k=[1, 2])
    assert ms.one_mode_name(cfg, "b", b) == ("a", a) and ms.ks_of(cfg, "b", b) == [2]
    assert ms.Problem(ch, b, CFG, np.ones(ch.n, bool), 2).tied is None
    with pytest.raises(ValueError):
        ms.one_mode_name(cfg, "c", dict(b, reward=["other"]))


def test_movement_weighted_lookahead_is_flat_without_movement_and_matches_a_direct_sum(ch):
    spec = dict(move=["ring", "persistence", "time"], reward=["env"], plan=dict(discount=0.5, steps=2, neighbours=5, reach_km=1.0))
    pr = ms.Problem(ch, spec, CFG, np.ones(ch.n, bool), 1)
    flat = ms.Problem(ch, dict(spec, plan=dict(spec["plan"], kernel=False)), CFG, np.ones(ch.n, bool), 1)
    assert pr.sh[6][2] == ("ring", "persistence", "time") and flat.sh[6][2] == ()
    rng = np.random.default_rng(3)
    th = rng.normal(0, 0.5, ms.n_params(pr.sh))
    p, _ = ms._parts(th, pr.sh)
    p["move"][:] = 0                                       # no movement terms: every neighbour weighs the same
    assert np.allclose(_em(pr, th)[1], _em(flat, th)[1], atol=1e-4)
    th = rng.normal(0, 0.5, ms.n_params(pr.sh))
    p, _ = ms._parts(th, pr.sh)
    d = {k: np.asarray(v) for k, v in pr.d.items()}
    i, mv = 17, p["move"][0]
    R = ch.R
    nb, ok = d["nb"][i], d["nb_ok"][i]
    go = d["nm_ring"][i] >= 0
    ps, lp = d["nm_ps"][i][:, None], d["nm_lp"][i][:, None]
    mid = np.where(go, d["nm_mid"][np.maximum(d["nm_ring"][i], 0)], 0)
    a = d["nm_cos"][i] * go * (1 - ps)
    lw = np.where(go, mv[:R][np.maximum(d["nm_ring"][i], 0)], 0) + mv[R] * a + mv[R + 1] * d["nm_cos2"][i] * go * (1 - ps) \
        + mv[R + 2] * a * lp + mv[R + 3] * (~go) * ps + mv[R + 4] * (~go) * lp + mv[R + 5] * mid * lp
    j = R + 6
    for q in range(d["nm_time"].shape[1]):
        lw = lw + (mv[j] * (~go) + mv[j + 1] * mid) * d["nm_time"][i, q]
        j += 2
    lw = np.where(ok, lw, -np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        lw = lw - np.log(np.exp(lw).sum(1, keepdims=True))
    r = d["X"][i] @ p["w"][0]
    V = np.zeros_like(r)
    for _ in range(2):
        z = np.where(ok, (r + 0.5 * V)[nb] + lw, -np.inf)
        V = np.where(ok.any(1), np.log(np.exp(z).sum(1)), 0)
    q = r + 0.5 * V
    ec = _em(pr, th)[1]
    assert np.isclose(ec[i, 0], q[0] - np.log(np.exp(q[0]) + np.exp(q[1:][ch.rival[i]]).sum()), atol=1e-3)


def test_next_moves_geometry(ch):
    spec = dict(move=["ring", "persistence"], reward=["env"], plan=dict(discount=0.5, steps=1, neighbours=4, reach_km=1.0))
    pr = ms.Problem(ch, spec, CFG, np.ones(ch.n, bool), 1)
    d = {k: np.asarray(v) for k, v in pr.d.items()}
    cell = ch.tab["cell"].to_numpy()
    v = ch.row >= 0
    own = d["nb"][:, :, 0] == np.arange(ch.C)[None]          # nearest neighbour of a drawn cell is itself: a stay, no ring
    assert (d["nm_ring"][:, :, 0][v & own] == -1).all()
    st = cell[np.maximum(ch.row, 0)] == cell[np.maximum(ch.row[:, 1:2], 0)]
    assert np.array_equal(d["nm_ps"][v] == 1, st[v]) and (d["nm_ring"] < ch.R).all()
    assert np.all(np.abs(d["nm_cos"]) <= 1 + 1e-6)
    with pytest.raises(ValueError):
        ms.next_moves(ch, d["nb"], ("ring", "unknown"))
