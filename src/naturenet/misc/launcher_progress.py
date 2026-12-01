"""
Read-only progress report for sit_fuse.local_launcher plans: job status, elapsed time, log tails and interim
results parsed from the logs of jobs that are still running.

Generic: works on any launcher plan. What to parse from the logs is set by an optional parse spec (YAML), so the
same tool serves multi-agent CV runs, scales sweeps or any other long job that prints per-unit results.

    python -m naturenet.misc.launcher_progress --plans P1.yaml [P2.yaml ...] [--state_dirs DIR ...]
        [--parse spec.yaml] [--match REGEX] [--out DIR] [--tail 40] [--all_attempts]

Nothing under the state dirs or run dirs is written, moved or locked. Status per job (latest view):
    done          markers/<id>.done with the plan's command hash (or the plan's `creates` exist)
    changed       a .done marker exists but the command changed since (the launcher will rerun it)
    failed        markers/<id>.failed
    running       claims/<id> held by a live process on this host
    claimed_elsewhere   claim from another host (cannot check the pid)
    interrupted   the log's latest attempt has no exit line and no live claim (killed launcher / reboot)
    waiting       pending, some dependency not done yet
    pending       ready, not started
Without a plan (--state_dirs only) jobs are the union of markers / claims / logs and dependencies are unknown.

Parse spec (all keys optional except parsers[].name / regex):
    parsers:
      - name: ma_cv_rows
        jobs: ["ma_obs.*", "ma_merge.*"]          # fnmatch on job ids (default all)
        regex: '(?P<model>\\S+) K=(?P<K>\\d+) hold (?P<heldout>\\S+) ...'   # named groups -> columns
        numeric: [K, alpha]                       # columns converted to numbers
        unit: heldout                             # progress = unique values of this column in the attempt
        totals:                                   # first rule that yields a number wins
          - {regex: 'held-out animals .* \\((\\d+)\\)', source: heldout_selection}
          - {unique_regex: '^\\s*\\d+\\s+\\S+\\s+(\\S+)\\s+\\d+', source: concurrency_table}
          - {cmd_range: 'null:(\\d+)-(\\d+)', source: cmd}      # b - a + 1
          - {cmd_regex: 'null:\\d+$', value: 1, source: cmd}
        summary:                                  # interim table over the parsed rows
          where: {null_id: -1}
          by: [model, K, variant]
          aggs: {heldout: nunique, d_per_step: [mean, median]}
          positive: d_per_step                    # adds n_positive (> 0)

Outputs in --out: jobs.csv (one row per job), PROGRESS.md (counts by plan and status, running jobs with progress and
a rough ETA), tails/<plan>/<job>.txt (last --tail lines of each started job), parsed/<parser>.csv (rows, with plan /
job / attempt), parsed/<parser>_summary.csv. Rows of earlier, interrupted attempts are left out unless --all_attempts.
"""
import argparse
import csv
import fnmatch
import glob
import json
import os
import re
import socket
import sys
import time

import yaml

HOST = socket.gethostname()
HEAD = re.compile(r"^=== (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) host=(\S+) attempt=(\d+)")
EXIT = re.compile(r"^=== exit (-?\d+) after ([\d.]+) s ===")


# --------------------------------------------------------------------------- plan / state
def plan_jobs(plan_path):
    """-> (state_dir, [dict(id, name, cmd, hash, creates, deps)]) using the launcher's own plan expansion."""
    try:
        from sit_fuse.local_launcher import load_plan
    except ImportError:                                   # no sit_fuse here: state dir from the YAML, no jobs
        with open(plan_path) as f:
            p = yaml.safe_load(f) or {}
        sd = (p.get("launcher") or {}).get("state_dir") or os.path.join(os.path.dirname(os.path.abspath(plan_path)),
                                                                         "launch_state")
        return sd, None
    st, jobs = load_plan(plan_path)
    return st["state_dir"], [dict(id=j.id, name=j.name, cmd=j.cmd, hash=j.hash, creates=list(j.creates),
                                  deps=sorted({d.id for d in j.deps})) for j in jobs]


def scan_state(sd):
    """Job ids seen in a state dir (markers / claims / logs) when no plan is available."""
    ids = set()
    for sub, pat in (("markers", "*.done"), ("markers", "*.failed"), ("logs", "*.log")):
        ids |= {os.path.basename(p).rsplit(".", 1)[0] for p in glob.glob(os.path.join(sd, sub, pat))}
    ids |= {os.path.basename(p) for p in glob.glob(os.path.join(sd, "claims", "*"))}
    return [dict(id=i, name=i.split(".")[0], cmd="", hash=None, creates=[], deps=[]) for i in sorted(ids)]


def _json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def claim_state(sd, jid):
    c = _json(os.path.join(sd, "claims", jid))
    if c is None:
        return None
    if c.get("host") != HOST:
        return "claimed_elsewhere"
    try:
        os.kill(int(c["pid"]), 0)
        return "running"
    except ProcessLookupError:
        return "stale_claim"
    except (PermissionError, KeyError, ValueError, TypeError):
        return "running"


def read_log(path):
    """-> list of attempts [dict(start, host, attempt, lines, rc, wall)] (lines exclude the header / cmd line)."""
    try:
        with open(path, errors="replace") as f:
            text = f.read()
    except OSError:
        return []
    out = []
    for ln in text.splitlines():
        m = HEAD.match(ln)
        if m:
            out.append(dict(start=m.group(1), host=m.group(2), attempt=int(m.group(3)), lines=[], rc=None, wall=None))
            continue
        if not out:
            out.append(dict(start=None, host=None, attempt=0, lines=[], rc=None, wall=None))
        m = EXIT.match(ln)
        if m:
            out[-1]["rc"], out[-1]["wall"] = int(m.group(1)), float(m.group(2))
        elif not (ln.startswith("$ ") and not out[-1]["lines"]):
            out[-1]["lines"].append(ln)
    return out


def job_status(sd, j, done_ids):
    mk = os.path.join(sd, "markers", j["id"])
    d = _json(mk + ".done")
    if d is not None:
        if j["hash"] is None or d.get("hash") == j["hash"]:
            return "done", d
    if j["creates"] and all(glob.glob(c) for c in j["creates"]):
        return "done", {}
    cl = claim_state(sd, j["id"])
    if cl in ("running", "claimed_elsewhere"):
        return cl, {}
    if os.path.exists(mk + ".failed"):
        return "failed", _json(mk + ".failed") or {}
    if d is not None:
        return "changed", d
    if cl == "stale_claim":
        return "interrupted", {}
    if any(x not in done_ids for x in j["deps"]):
        return "waiting", {}
    return "pending", {}


# --------------------------------------------------------------------------- parsing
def _num(x):
    try:
        f = float(x)
        return int(f) if re.fullmatch(r"[+-]?\d+", str(x).strip()) else f
    except (TypeError, ValueError):
        return x


def total_for(rules, lines, cmd):
    for r in rules or []:
        if "regex" in r:
            for ln in lines:
                m = re.search(r["regex"], ln)
                if m:
                    return int(m.group(1)), r.get("source", "log")
        elif "unique_regex" in r:
            vals = {m.group(1) for ln in lines for m in [re.search(r["unique_regex"], ln)] if m}
            if vals:
                return len(vals), r.get("source", "log")
        elif "cmd_range" in r:
            m = re.search(r["cmd_range"], cmd or "")
            if m:
                return int(m.group(2)) - int(m.group(1)) + 1, r.get("source", "cmd")
        elif "cmd_regex" in r:
            if re.search(r["cmd_regex"], cmd or ""):
                return int(r.get("value", 1)), r.get("source", "cmd")
    return None, ""


def parse_attempt(p, lines):
    rx = re.compile(p["regex"])
    num = set(p.get("numeric") or [])
    rows = []
    for ln in lines:
        m = rx.search(ln)
        if m:
            r = m.groupdict()
            rows.append({k: (_num(v) if k in num else v) for k, v in r.items()})
    return rows


def summarize(rows, s):
    import pandas as pd
    if not rows:
        return None
    df = pd.DataFrame(rows)
    for k, v in (s.get("where") or {}).items():
        if k in df:
            df = df[df[k].astype(str) == str(v)]
    by = [b for b in (s.get("by") or []) if b in df]
    aggs = {k: v for k, v in (s.get("aggs") or {}).items() if k in df}
    if df.empty or not aggs:
        return None
    g = df.groupby(by, dropna=False) if by else df.groupby(lambda _: "all")
    out = g.agg(aggs)
    out.columns = ["_".join(c) if isinstance(c, tuple) else c for c in out.columns]
    pos = s.get("positive")
    if pos and pos in df:
        out[f"n_positive_{pos}"] = g[pos].apply(lambda x: int((pd.to_numeric(x, errors="coerce") > 0).sum()))
    return out.reset_index()


# --------------------------------------------------------------------------- report
def _ts(t):
    return time.mktime(time.strptime(t, "%Y-%m-%d %H:%M:%S")) if t else None


def _h(sec):
    return "" if sec is None else f"{sec / 3600:.1f}"


def _safe(s):
    return re.sub(r"[^A-Za-z0-9_.=+-]", "-", s)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plans", nargs="*", default=[], help="launcher plan YAMLs (globs allowed; missing ones skipped)")
    ap.add_argument("--state_dirs", nargs="*", default=[], help="extra state dirs without a plan")
    ap.add_argument("--parse", help="parse spec YAML (interim results from the logs)")
    ap.add_argument("--match", help="keep jobs whose id, command or plan path matches this regex (e.g. a species)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tail", type=int, default=40, help="log lines kept per started job (0 = none)")
    ap.add_argument("--all_attempts", action="store_true", help="also parse earlier (interrupted / failed) attempts")
    a = ap.parse_args(argv)

    spec = {}
    if a.parse:
        with open(a.parse) as f:
            spec = yaml.safe_load(f) or {}
    parsers = spec.get("parsers") or []
    mrx = re.compile(a.match) if a.match else None
    now = time.time()

    sources = []
    for pat in a.plans:
        hits = sorted(glob.glob(pat)) or []
        if not hits:
            print(f"SKIP plan {pat} (not found)")
        for p in hits:
            try:
                sd, jobs = plan_jobs(p)
            except Exception as e:  # noqa: BLE001  (a broken plan must not stop the report)
                print(f"WARNING: could not load {p}: {e}")
                continue
            sources.append((p, sd, jobs if jobs is not None else scan_state(sd)))
    for sd in a.state_dirs:
        if os.path.isdir(sd):
            sources.append(("", sd, scan_state(sd)))

    os.makedirs(a.out, exist_ok=True)
    rows, parsed, seen = [], {p["name"]: [] for p in parsers}, set()
    for plan, sd, jobs in sources:
        status_csv = {}
        sc = os.path.join(sd, "status.csv")
        if os.path.exists(sc):
            with open(sc, newline="") as f:
                status_csv = {r["job"]: r for r in csv.DictReader(f)}
        done = {j["id"] for j in jobs if _json(os.path.join(sd, "markers", j["id"] + ".done"))}
        for j in jobs:
            key = (os.path.realpath(sd), j["id"])
            if key in seen:                               # same job listed by two plans on one state dir
                continue
            if mrx and not (mrx.search(j["id"]) or mrx.search(j["cmd"] or "") or mrx.search(plan or "")
                            or mrx.search(sd)):
                continue
            seen.add(key)
            st, info = job_status(sd, j, done)
            logp = os.path.join(sd, "logs", j["id"] + ".log")
            atts = read_log(logp) if os.path.exists(logp) else []
            last = atts[-1] if atts else None
            if st in ("pending", "waiting") and last and last["rc"] is None and last["start"]:
                st = "interrupted"
            lst = os.stat(logp) if os.path.exists(logp) else None
            t0 = _ts(last["start"]) if last else None
            if last and last["wall"] is not None:
                elapsed = last["wall"]
            elif st in ("running", "claimed_elsewhere") and t0:
                elapsed = now - t0
            else:
                elapsed = info.get("wall_sec") if isinstance(info, dict) else None
            r = dict(plan=os.path.basename(plan) if plan else "", state_dir=sd, job=j["id"], name=j["name"],
                     status=st, attempts=len([x for x in atts if x["start"]]),
                     start=last["start"] if last else "", elapsed_h=_h(elapsed),
                     rc=last["rc"] if last and last["rc"] is not None else info.get("rc", ""),
                     log_mb=f"{lst.st_size / 2 ** 20:.2f}" if lst else "",
                     idle_min=f"{(now - lst.st_mtime) / 60:.0f}" if lst else "",
                     last_line=next((ln.strip()[:200] for ln in reversed(last["lines"]) if ln.strip()), "")
                     if last else "", progress="", total="", total_source="", eta_h="",
                     launcher_wall_h=_h(float(status_csv[j["id"]]["wall_sec"]))
                     if status_csv.get(j["id"], {}).get("wall_sec") else "")
            # interim results / progress from the log
            for p in parsers:
                if not any(fnmatch.fnmatch(j["id"], g) for g in (p.get("jobs") or ["*"])):
                    continue
                use = atts if a.all_attempts else atts[-1:]
                for att in use:
                    got = parse_attempt(p, att["lines"])
                    for g in got:
                        g.update(plan=r["plan"], job=j["id"], attempt=att["attempt"], job_status=st)
                    parsed[p["name"]] += got
                if last and p.get("unit"):
                    got = parse_attempt(p, last["lines"])
                    n = len({str(g.get(p["unit"])) for g in got}) if got else 0
                    tot, src = total_for(p.get("totals"), last["lines"], j["cmd"])
                    r["progress"], r["total"], r["total_source"] = n, "" if tot is None else tot, src
                    if st in ("running", "claimed_elsewhere") and tot and 0 < n < tot and elapsed:
                        r["eta_h"] = _h(elapsed / n * (tot - n))
            rows.append(r)
            if a.tail and last and atts:
                d = os.path.join(a.out, "tails", _safe(r["plan"] or os.path.basename(sd)))
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, j["id"] + ".txt"), "w") as f:
                    f.write(f"# {logp}\n# status {st}, attempt {last['attempt']}, start {last['start']}\n")
                    f.write("\n".join(last["lines"][-a.tail:]) + "\n")

    cols = ["plan", "job", "name", "status", "attempts", "start", "elapsed_h", "progress", "total", "total_source",
            "eta_h", "rc", "launcher_wall_h", "log_mb", "idle_min", "last_line", "state_dir"]
    with open(os.path.join(a.out, "jobs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    pdir = os.path.join(a.out, "parsed")
    summ_files = []
    for p in parsers:
        got = parsed[p["name"]]
        if not got:
            continue
        os.makedirs(pdir, exist_ok=True)
        keys = list(dict.fromkeys(k for g in got for k in g))
        with open(os.path.join(pdir, p["name"] + ".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(got)
        if p.get("summary"):
            s = summarize(got, p["summary"])
            if s is not None:
                s.to_csv(os.path.join(pdir, p["name"] + "_summary.csv"), index=False)
                summ_files.append((p["name"], s))

    # PROGRESS.md
    order = ["running", "claimed_elsewhere", "interrupted", "failed", "changed", "waiting", "pending", "done"]
    with open(os.path.join(a.out, "PROGRESS.md"), "w") as f:
        f.write(f"# Launcher progress ({time.strftime('%Y-%m-%d %H:%M', time.localtime(now))}, host {HOST})\n\n")
        f.write("Read-only snapshot. Parsed results of running jobs are interim (subset of held-out units) and are "
                "not comparable to the merged summaries.\n\n")
        f.write("| plan | " + " | ".join(order) + " | total |\n|---|" + "---|" * (len(order) + 1) + "\n")
        for plan in dict.fromkeys(r["plan"] or r["state_dir"] for r in rows):
            sub = [r for r in rows if (r["plan"] or r["state_dir"]) == plan]
            f.write(f"| {plan} | " + " | ".join(str(sum(r["status"] == s for r in sub) or "")
                                               for s in order) + f" | {len(sub)} |\n")
        act = [r for r in rows if r["status"] in ("running", "claimed_elsewhere", "interrupted", "failed")]
        if act:
            f.write("\n## Running, interrupted and failed jobs\n\n| job | status | elapsed h | progress | ETA h | "
                    "idle min | last line |\n|---|---|---|---|---|---|---|\n")
            for r in sorted(act, key=lambda r: order.index(r["status"])):
                pr = f"{r['progress']}/{r['total'] or '?'}" if r["progress"] != "" else ""
                ll = r["last_line"].replace("|", "/")[:120]
                f.write(f"| {r['job']} | {r['status']} | {r['elapsed_h']} | {pr} | {r['eta_h']} | {r['idle_min']} "
                        f"| {ll} |\n")
        for name, s in summ_files:
            f.write(f"\n## Interim {name}\n\n")
            try:
                f.write(s.to_markdown(index=False, floatfmt=".4f"))
            except ImportError:                           # no tabulate
                f.write("```\n" + s.to_string(index=False) + "\n```")
            f.write("\n")
        f.write("\nETA = elapsed / units done x units left (rough; cached fits make early units faster or slower).\n")
    n = {s: sum(r["status"] == s for r in rows) for s in order}
    print("jobs:", ", ".join(f"{k} {v}" for k, v in n.items() if v), f"(total {len(rows)})")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
