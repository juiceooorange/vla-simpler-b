"""Dump the object poses of the 24 prefab placements for each task."""
import os, sys, json
os.environ.setdefault("DISPLAY","")
sys.path.insert(0,"/data/renxuancheng/mlpj/proj")
import numpy as np
from evaluate import build_env, resolve_simpler_env_root
out = {}
for task in ["widowx_spoon_on_towel","widowx_put_eggplant_in_basket","widowx_carrot_on_plate","widowx_stack_cube"]:
    spec = dict(json.load(open("/data/renxuancheng/mlpj/proj/configs/eval_states.json"))["tasks"][task])
    spec.setdefault("max_episode_steps", 120)
    env = build_env(spec, resolve_simpler_env_root(None))
    rows = []
    for eid in range(24):
        env.reset(seed=0, options={"obj_init_options":{"episode_id": eid}})
        s = np.array(env.unwrapped.source_obj_pose.p); d = np.array(env.unwrapped.target_obj_pose.p)
        rows.append({"episode_id": eid, "src": s.tolist(), "dst": d.tolist()})
    env.close()
    out[task] = rows
    print(task, "ok", len(rows))
json.dump(out, open("/data/renxuancheng/mlpj/proj/configs/placements.json","w"), indent=2)
