"""Synthetic test of launcher_progress + the multi-agent gather spec (no real runs needed).

    python -m naturenet.misc.test_launcher_progress        (or pytest)
"""
import csv
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import zipfile

import yaml

from naturenet.misc import gather_outputs, launcher_progress

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(HERE, "..", "config", "v2", "gather")


def _log_obs(n_done, variants=("indep", "temporal")):
    lines = ["Concurrency (original tracks):",
             "    variant      animal  seqs  steps  steps_with_context  frac_with_context  mean_w"]
    i = 0
    for v in variants:
        for a in ("A1", "A2", "A3", "A4"):
            lines.append(f"{i:>3} {v:>9} {a:>8} 10 600 120 0.2 0.05")
            i += 1
    for a in ("A1", "A2", "A3", "A4")[:n_done]:
        for v in variants:
            lines.append(f"hiavi_kin K=5 hold {a} {v:9s} null  -1: alpha 0.120 dLL/step +0.0040 "
                         f"(context steps 120, dLL there +0.0200)")
    return lines


def build(root, pid_alive):
    S, R = os.path.join(root, "launcher"), os.path.join(root, "Blue_Whale_v2")
    sd = os.path.join(S, "ma_kin_tools")
    for sub in ("logs", "markers", "claims"):
        os.makedirs(os.path.join(sd, sub), exist_ok=True)
    plan = dict(launcher=dict(state_dir=sd), vars=dict(py="python"), jobs=[
        dict(name="ma_obs.swirl-whales-multiagent-kin.hiavi", cmd="{py} run -y whales.yaml --K {K} --part {part}",
             cases=[dict(K=5, part="obs")]),
        dict(name="ma_obs.swirl-sharks-multiagent-kin.hiavi", cmd="{py} run -y sharks.yaml --K {K} --part {part}",
             cases=[dict(K=5, part="obs"), dict(K=2, part="obs")]),
        dict(name="ma_null.swirl-whales-multiagent-kin.hiavi", cmd="{py} run -y whales.yaml --K {K} --part {part}",
             cases=[dict(K=5, part="null:0-1"), dict(K=5, part="null:2-3")], after=["ma_obs.swirl-whales-multiagent-kin.hiavi"]),
        dict(name="ma_merge.swirl-whales-multiagent-kin.hiavi", cmd="{py} run -y whales.yaml --K 5",
             after=["ma_obs.swirl-whales-multiagent-kin.hiavi", "ma_null.swirl-whales-multiagent-kin.hiavi"])])
    pp = os.path.join(S, "ma_v2_full.yaml")
    with open(pp, "w") as f:
        yaml.safe_dump(plan, f)

    def jid(name, **p):
        return name + ("." + "_".join(f"{k}{v}" for k, v in p.items()) if p else "").replace(":", "-")

    def h(cmd):
        return hashlib.sha1(cmd.encode()).hexdigest()[:16]

    host = socket.gethostname()
    w_obs = jid("ma_obs.swirl-whales-multiagent-kin.hiavi", K=5, part="obs")
    s5 = jid("ma_obs.swirl-sharks-multiagent-kin.hiavi", K=5, part="obs")
    s2 = jid("ma_obs.swirl-sharks-multiagent-kin.hiavi", K=2, part="obs")
    n01 = jid("ma_null.swirl-whales-multiagent-kin.hiavi", K=5, part="null:0-1").replace(":", "-")
    # whale obs: done; whale null 0-1: running, 1 of 2 replicates; sharks K=5 running (3 of 4 animals);
    # sharks K=2 interrupted (stale claim, 1 animal)
    with open(os.path.join(sd, "markers", w_obs + ".done"), "w") as f:
        json.dump(dict(hash=h("python run -y whales.yaml --K 5 --part obs"), wall_sec=3600.0), f)
    hdr = "=== 2026-11-24 08:00:00 host={} attempt=1 gpus=[] cpus=4 ===".format(host)
    logs = {w_obs: [hdr, "$ cmd"] + _log_obs(4) + ["=== exit 0 after 3600.0 s ==="],
            s5: [hdr, "$ cmd"] + _log_obs(3),
            s2: [hdr, "$ cmd"] + _log_obs(2) + ["=== 2026-11-26 08:00:00 host=%s attempt=2 gpus=[] cpus=4 ===" % host,
                                               "$ cmd"] + _log_obs(1),
            n01: [hdr, "$ cmd", "K=5: null replicate 0 done"]}
    for k, ln in logs.items():
        with open(os.path.join(sd, "logs", k + ".log"), "w") as f:
            f.write("\n".join(ln) + "\n")
    for k, pid in ((s5, pid_alive), (n01, pid_alive), (s2, 2 ** 22 + 12345)):
        with open(os.path.join(sd, "claims", k), "w") as f:
            json.dump(dict(host=host, pid=pid, t=0), f)
    # run outputs: finished parts, a part being written, a merged result, a cached fit
    pd_ = os.path.join(R, "multiagent", "multiagent_kin", "parts", "hiavi_kin_abc")
    os.makedirs(pd_, exist_ok=True)
    for n in ("cv_K5_obs.csv", "cv_K5_obs.csv.tmp999", "base_K5_A1.pkl"):
        with open(os.path.join(pd_, n), "w") as f:
            f.write("x\n")
    for n in ("ma_concurrency.csv", "ma_summary.json", "ma_final_K5.npz"):
        with open(os.path.join(R, "multiagent", "multiagent_kin", n), "w") as f:
            f.write("x\n")
    return S, R, sd, dict(w_obs=w_obs, s5=s5, s2=s2, n01=n01)


def test_progress_and_gather():
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        with tempfile.TemporaryDirectory() as root:
            S, R, sd, ids = build(root, sleeper.pid)
            spec = os.path.join(CFG, "multiagent_progress.yaml")
            out = os.path.join(root, "prog_all")
            launcher_progress.main(["--plans", os.path.join(S, "ma_v2_*.yaml"), "--state_dirs", sd, "--parse", spec,
                                    "--out", out])
            rows = {r["job"]: r for r in csv.DictReader(open(os.path.join(out, "jobs.csv")))}
            st = {k: rows[v]["status"] for k, v in ids.items()}
            assert st == dict(w_obs="done", s5="running", s2="interrupted", n01="running"), st
            assert rows[ids["s5"]]["progress"] == "3" and rows[ids["s5"]]["total"] == "4", rows[ids["s5"]]
            assert rows[ids["s5"]]["eta_h"] != ""
            assert rows[ids["n01"]]["progress"] == "1" and rows[ids["n01"]]["total"] == "2"
            assert rows[ids["s2"]]["progress"] == "1"          # latest attempt only
            merge = [r for r in rows.values() if r["name"].startswith("ma_merge")][0]
            assert merge["status"] == "waiting"
            cv = list(csv.DictReader(open(os.path.join(out, "parsed", "ma_cv_rows.csv"))))
            assert len(cv) == 2 * (4 + 3 + 1), len(cv)
            summ = list(csv.DictReader(open(os.path.join(out, "parsed", "ma_cv_rows_summary.csv"))))
            assert summ and "n_positive_d_per_step" in summ[0]
            assert os.path.exists(os.path.join(out, "PROGRESS.md"))
            # species filter + gather
            P = os.path.join(root, "gathered", "whales_multiagent_T", "progress")
            launcher_progress.main(["--plans", os.path.join(S, "ma_v2_*.yaml"), "--state_dirs", sd, "--parse", spec,
                                    "--match", "whale", "--out", P])
            wrows = list(csv.DictReader(open(os.path.join(P, "jobs.csv"))))
            assert wrows and all("whale" in r["job"] for r in wrows)
            gather_outputs.main(["-y", os.path.join(CFG, "multiagent_outputs.yaml"), "--vars", "SP=whales", f"R={R}",
                                 f"S={S}", f"STATE={sd}", f"P={P}", "--out", os.path.join(root, "gathered"),
                                 "--stamp", "T"])
            g = os.path.join(root, "gathered", "whales_multiagent_T")
            names = {n for z in os.listdir(g) if z.endswith(".zip") for n in zipfile.ZipFile(os.path.join(g, z)).namelist()}
            assert any(n.endswith("parts/hiavi_kin_abc/cv_K5_obs.csv") for n in names)
            assert not any(".tmp" in n or n.endswith(".pkl") for n in names), names
            assert any(n.endswith("ma_final_K5.npz") for n in names)
            assert any(n.endswith("ma_summary.json") and n.startswith("ma_results/") for n in names)
            assert any(n.startswith("progress/") and n.endswith("PROGRESS.md") for n in names)
            assert any(n.startswith("launcher/") and n.endswith(".log") for n in names)
            # opt-in group
            gather_outputs.main(["-y", os.path.join(CFG, "multiagent_outputs.yaml"), "--vars", "SP=whales", f"R={R}",
                                 f"S={S}", f"STATE={sd}", f"P={P}", "--out", os.path.join(root, "gathered"),
                                 "--stamp", "T2", "--only", "ma_independent_fits", "--enable", "ma_independent_fits"])
            z = zipfile.ZipFile(os.path.join(root, "gathered", "whales_multiagent_T2", "ma_independent_fits.zip"))
            assert any(n.endswith("base_K5_A1.pkl") for n in z.namelist())
    finally:
        sleeper.kill()
    print("ok")


if __name__ == "__main__":
    test_progress_and_gather()
