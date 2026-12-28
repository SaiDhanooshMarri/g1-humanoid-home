"""Final table of the named-object task: success with 95 % intervals per object and paired comparisons on the same starts.
  obj_table.py TAG NAME...      reads ev/TAG_NAME.jsonl; the second name is compared with all others
Concepts used: Wilson score interval; exact McNemar test.
"""
import json
import sys
from math import comb

import obj_learn as ol

tag, names = sys.argv[1], sys.argv[2:]
files = {f.stem[len(tag) + 1:]: ol.rows(f) for f in sorted((ol.OUT / "ev").glob(f"{tag}_*.jsonl"))}
names += [n for n in files if n not in names]
seeds = set.intersection(*[set(files[n]) for n in names])
out = dict(starts=len(seeds), policies={}, paired={})
print("starts tested by all:", len(seeds), "| rows", {n: len(files[n]) for n in names})
for n in names:
    S = out["policies"][n] = ol.by_kind([files[n][s] for s in sorted(seeds)])
    a = S["all"]
    print(f"{n:10s} {100 * a['ok'] / max(a['n'], 1):5.1f} % {a['ci95']} falls {a['fell']} others {a['others_hit']} mm {a['mm']} jerk {a['jerk']} |",
          " ".join(f"{k} {S[k]['ok']}/{S[k]['n']}" for k in ol.KINDS))
ref = names[1]
for n in names:
    if n != ref:
        a = sum(bool(files[ref][s]["success"]) and not files[n][s]["success"] for s in seeds)
        b = sum(bool(files[n][s]["success"]) and not files[ref][s]["success"] for s in seeds)
        p = min(1.0, 2 * sum(comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b)) if a + b else 1.0
        out["paired"][n] = dict(only_ref=a, only_other=b, p=p)
        print(f"{ref} against {n}: only {ref} ok {a}, only {n} ok {b}, p = {p:.2g}")
(ol.OUT / f"final_{tag}.json").write_text(json.dumps(out, indent=1))
