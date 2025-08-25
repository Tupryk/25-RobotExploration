import json
import numpy as np
from tqdm import tqdm
from utils import compute_cost
from rnd_configs import RndConfigs


relevant_frames = ["obj", "l_fing", "r_fing"]
relevant_frames_weights = [1., 1., 1.]

costs = []
for start_idx in tqdm(range(100)):
    for end_idx in range(100):

        if end_idx == start_idx: continue

        Ds = RndConfigs("data/twoFingers.g", "data/rnd_twoFingers.h5")
        Ds.set_config(start_idx)
        # Ds.C.view(False, "Start Config")

        De = RndConfigs("data/twoFingers.g", "data/rnd_twoFingers.h5")
        De.set_config(end_idx)

        relevant_frames_idxs = [Ds.C.getFrameNames().index(rf) for rf in relevant_frames]

        # De.C.view(False, "End Config")
        path = np.load(f"./data/results/{start_idx}_{end_idx}.npy", allow_pickle=True)
        cost = compute_cost(path[-1].state, [De.C.getFrameState()], relevant_frames_idxs, relevant_frames_weights)
        costs.append(cost)

with open('costs_all.json', 'w') as f:
    json.dump(costs, f)
print(costs)
print(sum(costs)/len(costs))
