"""For each task: min distance from every TEST state object pose to any TRAINING episode object pose."""
import json, glob, os
import numpy as np
P = json.load(open("/data/renxuancheng/mlpj/proj/configs/placements.json"))
EXT = json.load(open("/data/renxuancheng/mlpj/proj/configs/eval_states_ext.json"))
for task, rows in P.items():
    # gather training object positions from the collected rollouts
    train_pts = []
    for run in os.listdir(f"/data/renxuancheng/mlpj/data/rollouts/{task}"):
        root = f"/data/renxuancheng/mlpj/data/rollouts/{task}/{run}"
        if not os.path.isdir(root): continue
        for m in glob.glob(root + "/ep*/meta.json"):
            try:
                meta = json.load(open(m))
            except Exception:
                continue
            src = (meta.get("poses") or {}).get("src")
            if src: train_pts.append(src[:2])
    train_pts = np.array(train_pts)
    # distinct test placements (by object pose) and their distance to the nearest training pose
    seen = {}
    for st in EXT["tasks"][task]["states"]:
        eid = int(st["episode_id"])
        p = np.array(rows[eid]["src"][:2])
        d = float(np.min(np.linalg.norm(train_pts - p, axis=1))) if len(train_pts) else 99.0
        seen[eid] = min(seen.get(eid, 99.0), d)
    clean = [e for e, d in seen.items() if d > 0.005]
    dirty = [e for e, d in seen.items() if d <= 0.005]
    print(f"{task}: train_eps={len(train_pts)}")
    print(f"   test ids SEEN in training (<=5mm): {sorted(dirty)}")
    print(f"   test ids unseen:                  {sorted(clean)}  ({len(clean)} of 10)")
    for e in sorted(seen): print(f"      id={e}: min_dist={seen[e]*1000:.1f}mm")
