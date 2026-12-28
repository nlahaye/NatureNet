"""
Gather the results of a staged study into one folder: tables, figures and a Markdown report (read-only on inputs).

    python -m naturenet.drivers.collect_results -y config/results/terrestrial_results.yaml [--out DIR]

Every section globs the files a stage wrote; missing sections warn and are listed in the report, nothing fails.
The launcher plans listed under ``plans`` are summarised first (jobs done / failed / blocked / pending per job
name), so the report shows whether a table is complete or still waiting on jobs.

YAML::

    out_dir: /data/.../results/terrestrial
    vars: {R: /data/.../terrestrial}                 # {R} in any string; --set R=... overrides
    plans: [/home/me/repos/studies/config/plans/01_telemetry_audit.yaml, ...]
    sections:
      - name: audit                                  # -> tables/audit.csv
        title: Telemetry audits
        kind: json                                   # json: one row per file (nested keys flattened a.b.c)
        paths: ["{R}/audit/*/audit_summary.json"]    # globs (** recurses)
        fields: "audit/(?P<dataset>[^/]+)/"          # regex on the path; named groups become columns
        explode: models                              # json: one row per key of this dict (key -> column `item`) or per record of this list
        show: [dataset, n_animals, ...]              # columns in the Markdown table (default: first 10)
        where: "split == 'test'"                     # pandas query applied to the Markdown table only
        max_rows: 40
        note: free text under the section title
      - {name: sim, kind: csv, paths: ["{R}/sim/*/k*_f*/summary.csv"], fields: "sim/(?P<uid>[^/]+)/k(?P<K>\\d+)_f(?P<fold>\\d+)/"}
      - {name: figures_ll, kind: figures, paths: ["{R}/swirl/*/ll_comparison/*.png"]}   # copied to figures/<name>/

Outputs in out_dir: RESULTS.md, tables/<name>.csv, figures/<name>/..., plan_status.csv, collect_meta.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil

import pandas as pd
import yaml

from naturenet.telemetry.provenance import code_versions, now_utc


def _fmt(s, vs):
    if isinstance(s, str):
        for _ in range(5):                      # nested vars ({TS} inside {C})
            t = re.sub(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", lambda m: str(vs.get(m.group(1), m.group(0))), s)
            if t == s:
                break
            s = t
    return s


def _flatten(d, prefix="", out=None, max_list=8):
    out = {} if out is None else out
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            _flatten(v, key + ".", out, max_list)
        elif isinstance(v, list):
            names = bool(v) and len(v) <= 40 and all(isinstance(x, str) for x in v)      # e.g. covariate lists
            if names or (len(v) <= max_list and all(not isinstance(x, (dict, list)) for x in v)):
                out[key] = ", ".join(map(str, v)) if any(isinstance(x, str) for x in v) else (
                    v[0] if len(v) == 1 else str(v))
            else:
                out[key + ".n"] = len(v)
        else:
            out[key] = v
    return out


def _as_list(paths):
    return [paths] if isinstance(paths, str) else list(paths or [])


def _files(paths, vs):
    hits = []
    for p in _as_list(paths):
        hits += sorted(glob.glob(_fmt(p, vs), recursive=True))
    return list(dict.fromkeys(hits))


def _fields(path, pattern):
    if not pattern:
        return {}
    m = re.search(pattern, path)
    return {k: v for k, v in (m.groupdict() if m else {}).items()}


def collect_section(sec, vs):
    """(DataFrame or None, files, warnings)."""
    files, warn, rows = _files(sec.get("paths"), vs), [], []
    kind = sec.get("kind", "csv")
    if not files:
        return None, [], [f"no files match {[_fmt(p, vs) for p in _as_list(sec.get('paths'))]}"]
    if kind == "figures":
        return pd.DataFrame({"path": files}), files, warn
    pat = _fmt(sec.get("fields"), vs)
    frames = []
    for f in files:
        meta = dict(_fields(f, pat), source=f)
        try:
            if kind == "json":
                with open(f) as fh:
                    d = json.load(fh)
                ex = sec.get("explode")
                if ex and isinstance(d.get(ex), list) and all(isinstance(v, dict) for v in d[ex]):
                    rows += [dict(meta, **_flatten(v)) for v in d[ex]]         # a list of records: one row each
                elif ex and isinstance(d.get(ex), dict):
                    top = {k: v for k, v in d.items() if k != ex and not isinstance(v, (dict, list))}
                    for item, v in d[ex].items():
                        rows.append(dict(meta, item=item, **top, **_flatten(v if isinstance(v, dict) else
                                                                            {"value": v})))
                else:
                    rows.append(dict(meta, **_flatten(d)))
            else:
                t = pd.read_csv(f, **(sec.get("read") or {}))
                for k, v in meta.items():
                    t.insert(0, k, v) if k not in t.columns else None
                frames.append(t)
        except Exception as ex:  # noqa: BLE001
            warn.append(f"{f}: unreadable ({type(ex).__name__}: {ex})")
    df = pd.DataFrame(rows) if kind == "json" else (pd.concat(frames, ignore_index=True, sort=False) if frames
                                                     else None)
    if df is not None and "source" in df.columns:          # keep the path last
        df = df[[c for c in df.columns if c != "source"] + ["source"]]
    return df, files, warn


def _md(df, cols=None, where=None, max_rows=40, digits=4):
    if df is None or df.empty:
        return "_none_\n"
    d = df
    if where:
        try:
            d = d.query(where)
        except Exception as ex:  # noqa: BLE001
            return f"_where {where!r} failed: {ex}_\n"
    cols = [c for c in (cols or [c for c in d.columns if c != "source"][:10]) if c in d.columns]
    d = d[cols]
    more = len(d) - max_rows
    d = d.head(max_rows)

    def cell(v):
        if isinstance(v, float):
            return "" if pd.isna(v) else f"{v:.{digits}g}"
        return str(v).replace("|", "/").replace("\n", " ")
    s = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    s += "".join("| " + " | ".join(cell(v) for v in r) + " |\n" for r in d.itertuples(index=False))
    if more > 0:
        s += f"\n_{more} more rows in the CSV_\n"
    return s


def plan_status(plans, vs):
    """Rows (plan, job name, n, done, failed, blocked, pending, running) from the launcher state (no side effects
    beyond creating the state sub-folders). Warns when local_launcher is not importable."""
    rows, warn = [], []
    if not plans:
        return pd.DataFrame(), warn
    try:
        from local_launcher.launcher import Launcher
    except ImportError as ex:
        return pd.DataFrame(), [f"local_launcher not importable ({ex}); plan status skipped"]
    for p in plans:
        p = _fmt(p, vs)
        if not os.path.exists(p):
            warn.append(f"plan not found: {p}")
            continue
        try:
            L = Launcher(p, verbose=False)
            st = L.statuses()
        except Exception as ex:  # noqa: BLE001
            warn.append(f"{p}: status failed ({type(ex).__name__}: {ex})")
            continue
        by = {}
        for j in L.jobs:
            by.setdefault(j.name, []).append(st[j.id])
        for name, ss in by.items():
            r = dict(plan=os.path.basename(p), job=name, n=len(ss))
            for k in ("done", "failed", "blocked", "pending", "running", "elsewhere"):
                r[k] = sum(str(s).lower() == k for s in ss)
            rows.append(r)
    return pd.DataFrame(rows), warn


def collect(cfg, out=None):
    vs = {k: str(v) for k, v in (cfg.get("vars") or {}).items()}
    od = _fmt(out or cfg["out_dir"], vs)
    os.makedirs(os.path.join(od, "tables"), exist_ok=True)
    md = [f"# {cfg.get('title', 'Results')}\n", f"Collected {now_utc()} from {cfg.get('_yaml', '')}.\n"]
    meta = dict(created=now_utc(), sections={}, warnings=[], code_versions=code_versions())

    ps, w = plan_status(cfg.get("plans"), vs)
    meta["warnings"] += w
    if len(ps):
        ps.to_csv(os.path.join(od, "plan_status.csv"), index=False)
        incomplete = ps[(ps["done"] < ps["n"])]
        md.append("## Job status\n")
        md.append("All jobs done.\n" if incomplete.empty else
                  f"{len(incomplete)} job groups are not complete; their tables below are partial.\n")
        md.append(_md(ps, ["plan", "job", "n", "done", "failed", "blocked", "pending", "running"], max_rows=200))
    for msg in w:
        print("WARNING:", msg)

    for sec in cfg.get("sections", []):
        name = sec["name"]
        df, files, warn = collect_section(sec, vs)
        for msg in warn:
            print(f"WARNING: {name}: {msg}")
        meta["sections"][name] = dict(n_files=len(files), warnings=warn)
        md.append(f"## {sec.get('title', name)}\n")
        if sec.get("note"):
            md.append(sec["note"].strip() + "\n")
        if sec.get("kind") == "figures":
            fd = os.path.join(od, "figures", name)
            os.makedirs(fd, exist_ok=True)
            pat = _fmt(sec.get("fields"), vs)
            for f in files:
                pre = "_".join(v for v in _fields(f, pat).values() if v)
                dst = os.path.join(fd, (pre + "__" if pre else "") + os.path.basename(f))
                shutil.copy2(f, dst)
                md.append(f"![{os.path.basename(dst)}](figures/{name}/{os.path.basename(dst)})\n")
            if not files:
                md.append(f"_missing: {'; '.join(warn)}_\n")
            continue
        if df is None:
            md.append(f"_missing: {'; '.join(warn) or 'no rows'}_\n")
            continue
        tp = os.path.join(od, "tables", f"{name}.csv")
        df.to_csv(tp, index=False)
        md.append(f"{len(files)} files, {len(df)} rows: `tables/{name}.csv`\n")
        md.append(_md(df, sec.get("show"), sec.get("where"), int(sec.get("max_rows", 40))))
        for msg in warn:
            md.append(f"- warning: {msg}\n")

    with open(os.path.join(od, "RESULTS.md"), "w") as f:
        f.write("\n".join(md))
    with open(os.path.join(od, "collect_meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    n_ok = sum(v["n_files"] > 0 for v in meta["sections"].values())
    print(f"{n_ok}/{len(meta['sections'])} sections with results -> {os.path.join(od, 'RESULTS.md')}")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description="Gather study results into tables, figures and RESULTS.md.")
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--out", default=None, help="output folder (default: out_dir in the YAML)")
    ap.add_argument("--set", action="append", default=[], help="NAME=value overrides a var")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    cfg["_yaml"] = os.path.abspath(a.yaml)
    cfg.setdefault("vars", {})
    for s in a.set:
        k, v = s.split("=", 1)
        cfg["vars"][k] = v
    collect(cfg, a.out)


if __name__ == "__main__":
    main()
