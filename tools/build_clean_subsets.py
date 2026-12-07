"""Split every episode into TRAIN (object pose far from all test placements) and TESTOVERLAP."""
import json, glob, os
import numpy as np
P = json.load(open("/data/renxuancheng/mlpj/proj/configs/placements.json"))
TEST_IDS = set(range(0, 10))
summary = {}
for task, rows in P.items():
    test_pts = np.array([rows[i]["src"][:2] for i in sorted(TEST_IDS)])
    keep, drop = [], []
    for run in sorted(os.listdir(f"/data/renxuancheng/mlpj/data/rollouts/{task}")):
        root = f"/data/renxuancheng/mlpj/data/rollouts/{task}/{run}"
        if not os.path.isdir(root): continue
        for m in glob.glob(root + "/ep*/meta.json"):
            try: meta = json.load(open(m))
            except Exception: continue
            src = (meta.get("poses") or {}).get("src")
            if not src: continue
            d = float(np.min(np.linalg.norm(test_pts - np.array(src[:2]), axis=1)))
            (keep if d > 0.005 else drop).append((run, os.path.basename(os.path.dirname(m)), d))
    summary[task] = {"keep": len(keep), "drop": len(drop)}
    print(f"{task}: clean={len(keep)} overlapping_with_test={len(drop)}")
json.dump(summary, open("/data/renxuancheng/mlpj/results/clean_split.json","w"), indent=2)
