"""
Derived multi-agent configs for a null-only pass on finished screen runs (generic: any species / SIT-FUSE-style
multi-agent config that uses naturenet.models.irl.run_hiavi_multiagent or run_scales_multiagent).

Each derived YAML is the source YAML plus null overrides (multiagent.n_null, multiagent.null_test_variants). Both keys
are excluded from the parts fingerprint, so the derived config writes into the SAME parts folder and output directory
as the screen run: the observed CV part is reused and only the null replicates are computed. The tool verifies this
(same fingerprint, observed part present) before writing anything, and refuses otherwise.

  python -m naturenet.misc.ma_null_configs --src cfg.yaml --out_dir DIR [--n_null 20]
      [--null_test_variants temporal,proximity,proximity_wide] [--scales_variants S1_N1,S1_N2] [--K 5] [--check_only]

Prints the derived YAML path (last line). Exit 2 if a fingerprint changes or an observed part is missing.
"""
import argparse
import copy
import glob
import os
import sys

import yaml


def _folders(conf, scales_variants, backend):
    """[(label, output dir, parts fingerprint)] of every run the config feeds, computed exactly as
    run_multiagent does (expand_inputs -> [pair_conf ->] expand_inputs -> _fingerprint)."""
    from naturenet.models.irl.run_hiavi_multiagent import _fingerprint, expand_inputs, ma_conf
    y = expand_inputs(copy.deepcopy(conf))
    if scales_variants is None:
        sub = (y.get("multiagent") or {}).get("ma_subdir") or ma_conf(y)["ma_subdir"]
        return [("multiagent", os.path.join(y["out_dir"], sub), _fingerprint(expand_inputs(y)))]
    from naturenet.models.irl.run_scales_multiagent import pair_conf, scale_variants
    have = {v[0]: v for v in scale_variants(y)}
    rows = []
    for name in scales_variants:
        if name not in have:
            raise SystemExit(f"scales variant {name} not in multiagent.scales_variants {sorted(have)}")
        pc = expand_inputs(pair_conf(y, backend, name, have[name][2]))
        rows.append((name, os.path.join(pc["out_dir"], pc["multiagent"]["ma_subdir"]), _fingerprint(pc)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out_dir", required=True, help="where the derived YAML is written")
    ap.add_argument("--n_null", type=int, default=None, help="default: keep the source value")
    ap.add_argument("--null_test_variants", default="", help="comma list (default: keep multiagent.null_variants)")
    ap.add_argument("--scales_variants", default=None, help="comma list: a scales config; check these pairs")
    ap.add_argument("--scales_backend", default="hiql_scales")
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--check_only", action="store_true")
    a = ap.parse_args(argv)

    with open(a.src) as f:
        src = yaml.safe_load(f)
    der = copy.deepcopy(src)
    m = der.setdefault("multiagent", {})
    if a.n_null is not None:
        m["n_null"] = int(a.n_null)
    ntv = [v.strip() for v in a.null_test_variants.split(",") if v.strip()]
    if ntv:
        m["null_test_variants"] = ntv
    sv = None if a.scales_variants is None else [v.strip() for v in a.scales_variants.split(",") if v.strip()]

    from naturenet.models.irl.run_hiavi_multiagent import ma_conf, expand_inputs
    ma_conf(expand_inputs(copy.deepcopy(der)))          # validates null_test_variants against variants
    s_rows, d_rows = _folders(src, sv, a.scales_backend), _folders(der, sv, a.scales_backend)

    bad = 0
    for (lab, d, fs), (_, d2, fd) in zip(s_rows, d_rows):
        parts = glob.glob(os.path.join(d, "parts", f"*_{fs}"))
        obs = [p for p in parts if os.path.exists(os.path.join(p, f"cv_K{a.K}_obs.csv"))]
        nnull = len(glob.glob(os.path.join(obs[0], f"cv_K{a.K}_null*.csv"))) if obs else 0
        ok = fs == fd and d == d2 and bool(obs)
        bad += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {lab:14s} fp {fs}{'' if fs == fd else ' -> ' + fd}  "
              f"obs part {'found' if obs else 'MISSING'}  null parts {nnull}  ({d})")
    if bad:
        print(f"{bad} run(s) would not reuse their observed parts; derived config not written", file=sys.stderr)
        return 2
    if a.check_only:
        return 0
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, os.path.basename(a.src))
    with open(out, "w") as f:
        f.write(f"# derived from {os.path.abspath(a.src)} by naturenet.misc.ma_null_configs (null pass only;\n"
                f"# same parts fingerprint as the source). Edit the run script, not this file.\n")
        yaml.safe_dump(der, f, sort_keys=False, width=140)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
