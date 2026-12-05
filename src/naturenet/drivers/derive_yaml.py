"""
Derive a config from an existing one by overriding dotted keys (sensitivity reruns, any use case).

    python -m naturenet.drivers.derive_yaml -i base.yaml -o derived.yaml \
        --set out_dir=/data/.../no_migration/hiql_kin/ --set run_uid=WHALE_HIQL_KIN_NOMIG \
        --set 'step_filter={name: union, drop_if_any: [{months: [11, 12]}, {lat_max: 32.0}]}' \
        --set-file step_filter=filters.yaml:union --delete plot_trajs [--skip_existing]

--set KEY=VALUE      VALUE is parsed as YAML (numbers, lists, dicts, null, True); dotted keys create nested dicts;
                     list items by index (tools.0.series_dir=...).
--set-file KEY=F[:K] value read from YAML file F (optionally its top-level key K).
--delete KEY         remove a key if present.
--replace OLD=NEW    plain string replacement in every string value (after --set), e.g. a directory prefix.
Comments in the base file are not kept; a header records the base file and the overrides.
"""
import argparse
import os

import yaml


def _walk(d, dotted, create=True):
    parts = dotted.split(".")
    cur = d
    for p in parts[:-1]:
        if isinstance(cur, list):
            cur = cur[int(p)]
            continue
        if p not in cur or cur[p] is None:
            if not create:
                return None, None
            cur[p] = {}
        cur = cur[p]
    return cur, parts[-1]


def set_key(d, dotted, value):
    cur, last = _walk(d, dotted)
    if isinstance(cur, list):
        cur[int(last)] = value
    else:
        cur[last] = value


def del_key(d, dotted):
    cur, last = _walk(d, dotted, create=False)
    if isinstance(cur, dict):
        cur.pop(last, None)


def replace_strings(x, old, new):
    if isinstance(x, str):
        return x.replace(old, new)
    if isinstance(x, list):
        return [replace_strings(v, old, new) for v in x]
    if isinstance(x, dict):
        return {k: replace_strings(v, old, new) for k, v in x.items()}
    return x


def derive(base, sets=(), set_files=(), deletes=(), replaces=()):
    with open(base) as f:
        d = yaml.safe_load(f) or {}
    for kv in sets:
        k, v = kv.split("=", 1)
        set_key(d, k.strip(), yaml.safe_load(v))
    for kv in set_files:
        k, v = kv.split("=", 1)
        path, _, sub = v.partition(":")
        with open(path) as f:
            val = yaml.safe_load(f)
        set_key(d, k.strip(), val[sub] if sub else val)
    for k in deletes:
        del_key(d, k)
    for kv in replaces:
        old, new = kv.split("=", 1)
        d = replace_strings(d, old, new)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--set", action="append", default=[], dest="sets")
    ap.add_argument("--set-file", action="append", default=[], dest="set_files")
    ap.add_argument("--delete", action="append", default=[])
    ap.add_argument("--replace", action="append", default=[])
    ap.add_argument("--skip_existing", action="store_true", help="leave an existing output untouched")
    a = ap.parse_args()
    if a.skip_existing and os.path.exists(a.output):
        print("derive_yaml: exists, skipped", a.output)
        return
    d = derive(a.input, a.sets, a.set_files, a.delete, a.replace)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    head = [f"# derived from {a.input} by naturenet.drivers.derive_yaml"]
    head += [f"#   --set {s}" for s in a.sets] + [f"#   --set-file {s}" for s in a.set_files]
    head += [f"#   --delete {s}" for s in a.delete] + [f"#   --replace {s}" for s in a.replace]
    tmp = a.output + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(head) + "\n")
        yaml.safe_dump(d, f, sort_keys=False, default_flow_style=None, width=120)
    os.replace(tmp, a.output)
    print("derive_yaml: wrote", a.output)


if __name__ == "__main__":
    main()
