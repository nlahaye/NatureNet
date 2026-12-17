"""
CPU test of the null-pass mechanics (no model fits):
  1. null_test_variants / n_null leave the parts fingerprint unchanged (derived config reuses the screen's parts);
  2. ma_conf applies null_test_variants and validates it;
  3. a null part written with a smaller variant set is recomputed, a complete one is reused;
  4. ma_null_configs writes the derived YAML only when every observed part is found.
Heavy model modules are stubbed when they cannot be imported, so this also runs outside the pixi env.

  python -m naturenet.misc.test_ma_null_configs        (or pytest)
"""
import importlib
import os
import sys
import tempfile
import types

import pandas as pd
import yaml

HEAVY = ["naturenet.models.irl.hiavi_model", "naturenet.models.irl.hiavi_multiagent", "naturenet.models.irl.kinematics",
         "naturenet.models.irl.parallel", "naturenet.models.irl.run_hiavi_kfold", "naturenet.models.irl.swirl_track_series",
         "naturenet.models.irl.swirl_scales", "naturenet.models.irl.run_swirl_scales_kfold"]


class _Obj:
    def __call__(self, *a, **kw):
        return self

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return self


class _Any(types.ModuleType):
    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return _Obj()


def _imports():
    try:
        from naturenet.models.irl import run_hiavi_multiagent, run_scales_multiagent  # noqa: F401
    except Exception:
        for name in HEAVY:
            if name not in sys.modules:
                sys.modules[name] = _Any(name)
        sys.modules["naturenet.models.irl.run_swirl_scales_kfold"].LATENT_KEYS = (
            "switch_history", "durations", "hierarchy")
        sys.modules["naturenet.models.irl.run_swirl_scales_kfold"]._toggle = lambda v, d=None: v
        sys.modules["naturenet.models.irl.parallel"].atomic_to_csv = (
            lambda df, path, **kw: df.to_csv(path, **kw))
        for m in ("naturenet.models.irl.run_hiavi_multiagent", "naturenet.models.irl.run_scales_multiagent"):
            sys.modules.pop(m, None)
    return (importlib.import_module("naturenet.models.irl.run_hiavi_multiagent"),
            importlib.import_module("naturenet.models.irl.run_scales_multiagent"))


def _conf(d):
    acts = []
    for k in ("A", "B"):
        p = os.path.join(d, f"uid_{k}_actions.pkl")
        open(p, "w").close()
        acts.append(p)
    return dict(df_run_uid="uid", actions=os.path.join(d, "uid_*_actions.pkl"), out_dir=os.path.join(d, "out"),
                multiagent=dict(ma_subdir="multiagent_kin", n_null=50, null_variants=["temporal", "proximity"],
                                variants=dict(temporal=dict(h_days=1.0, max_dt_days=3.0),
                                              proximity=dict(h_days=1.0, max_dt_days=3.0, lambda_km=20.0, max_km=75.0),
                                              proximity_wide=dict(h_days=1.0, max_dt_days=3.0, lambda_km=50.0,
                                                                  max_km=150.0)),
                                scales_variants=[dict(name="S1_N1", step=1, order=1),
                                                 dict(name="S2_N1_R2", step=2, order=1, hierarchy="on")]))


def test_all():
    rhm, rsm = _imports()
    from naturenet.misc import ma_null_configs as mnc
    with tempfile.TemporaryDirectory() as d:
        c = _conf(d)
        der = yaml.safe_load(yaml.safe_dump(c))
        der["multiagent"].update(n_null=20, null_test_variants=["temporal", "proximity", "proximity_wide"])
        fp = rhm._fingerprint(rhm.expand_inputs(c))
        assert fp == rhm._fingerprint(rhm.expand_inputs(der)), "null overrides must not change the fingerprint"
        assert rhm.ma_conf(rhm.expand_inputs(der))["null_variants"] == ["temporal", "proximity", "proximity_wide"]
        bad = yaml.safe_load(yaml.safe_dump(der))
        bad["multiagent"]["null_test_variants"] = ["nope"]
        try:
            rhm.ma_conf(rhm.expand_inputs(bad))
            raise AssertionError("unknown null_test_variants must raise")
        except ValueError:
            pass

        # stale / complete null parts
        folder = os.path.join(d, "parts_t")
        os.makedirs(folder)
        p = rhm._part_csv(folder, 5, 0)
        pd.DataFrame([dict(variant="temporal", d_total=1.0), dict(variant="proximity", d_total=2.0)]).to_csv(p, index=False)
        calls = []

        def compute():
            calls.append(1)
            return [dict(variant=v, d_total=0.0) for v in ("temporal", "proximity", "proximity_wide")]
        rows = rhm._cv_part(folder, 5, 0, compute, expect=["temporal", "proximity"])
        assert not calls and len(rows) == 2, "complete part must be reused"
        rows = rhm._cv_part(folder, 5, 0, compute, expect=["temporal", "proximity", "proximity_wide"])
        assert calls and len(rows) == 3 and len(pd.read_csv(p)) == 3, "stale part must be recomputed"

        # ma_null_configs: refuses without the observed part, writes once it exists
        src = os.path.join(d, "cfg.yaml")
        with open(src, "w") as f:
            yaml.safe_dump(c, f)
        args = ["--src", src, "--out_dir", os.path.join(d, "derived"), "--n_null", "20",
                "--null_test_variants", "temporal,proximity,proximity_wide"]
        assert mnc.main(args) == 2
        obs = os.path.join(c["out_dir"], "multiagent_kin", "parts", f"HIAVI_{fp}")
        os.makedirs(obs)
        open(os.path.join(obs, "cv_K5_obs.csv"), "w").close()
        assert mnc.main(args) == 0
        out = yaml.safe_load(open(os.path.join(d, "derived", "cfg.yaml")))
        assert out["multiagent"]["n_null"] == 20 and out["multiagent"]["null_test_variants"][-1] == "proximity_wide"
        assert rhm._fingerprint(rhm.expand_inputs(out)) == fp

        # scales pairs: one parts folder per (backend, variant)
        y = rhm.expand_inputs(c)
        have = {v[0]: v for v in rsm.scale_variants(y)}
        sargs = args + ["--scales_variants", "S1_N1,S2_N1_R2", "--check_only"]
        assert mnc.main(sargs) == 2
        for name in ("S1_N1", "S2_N1_R2"):
            pc = rhm.expand_inputs(rsm.pair_conf(y, "hiql_scales", name, have[name][2]))
            f_ = os.path.join(pc["out_dir"], pc["multiagent"]["ma_subdir"], "parts", f"HIQL_x_{rhm._fingerprint(pc)}")
            os.makedirs(f_)
            open(os.path.join(f_, "cv_K5_obs.csv"), "w").close()
        assert mnc.main(sargs) == 0
    print("test_ma_null_configs: ok")


if __name__ == "__main__":
    test_all()
