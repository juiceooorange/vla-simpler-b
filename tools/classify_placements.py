"""Infer the actual placement id of every collected episode from its recorded object pose."""
import json, glob, os, collections
import numpy as np
P = json.load(open("/data/renxuancheng/mlpj/proj/configs/placements.json"))
report = {}
for task, rows in P.items():
    keys = np.array([r["src"][:2] for r in rows])
    counts = collections.Counter()
    out = {}
    for run in sorted(os.listdir(f"/data/renxuancheng/mlpj/data/rollouts/{task}")):
        root = f"/data/renxuancheng/mlpj/data/rollouts/{task}/{run}"
        if not os.path.isdir(root): continue
        for m in glob.glob(root + "/ep*/meta.json"):
            try:
                meta = json.load(open(m))
            except Exception:
                continue
            poses = meta.get("poses") or {}
            src = poses.get("src")
            if not src: continue
            d = np.linalg.norm(keys - np.array(src[:2]), axis=1)
            j = int(np.argmin(d))
            out[m] = (int(rows[j]["episode_id"]), float(d[j]))
            counts[int(rows[j]["episode_id"])] += 1
    report[task] = {"map": out, "counts": dict(sorted(counts.items()))}
    print(task, "placements used:", dict(sorted(counts.items())))
    bad = [k for k, v in out.items() if v[1] > 0.02]
    print("   episodes with match distance >20mm:", len(bad))
json.dump(report, open("/data/renxuancheng/mlpj/results/placement_map.json","w"))
