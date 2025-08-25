import json
import numpy as np
from tqdm import tqdm
from search import Search
from rnd_configs import RndConfigs

import scipy.stats as stats
import matplotlib.pyplot as plt


with open('costs.json', 'r') as f:
    or_costs = json.load(f)

i = 0
for c in or_costs:
    if c < .05:
        i += 1
print(min(or_costs), max(or_costs))
print(i, "/", len(or_costs))

costs = or_costs.copy()
costs.sort()

bins = []
resolution = 1000
step_size = (max(costs) - min(costs)) / resolution
curren_pos = min(costs)
count = 0
for c in costs:
    if c <= curren_pos+step_size:
        count += 1
    else:
        while c > curren_pos+step_size:
            curren_pos += step_size
            bins.append(count)
            count = 0
            
bins.append(count)

plt.plot(np.linspace(min(costs), max(costs), len(bins))/3, bins)
plt.xlabel("amount")
plt.ylabel("cost")
plt.legend()
plt.grid(True)
plt.show()

n = 10
top_n_costs = costs[:n]

for top in top_n_costs:
    idx = or_costs.index(top)
    start_idx = idx//100
    end_idx = idx%100 # I think this is wrong...

    print(start_idx)
    print(end_idx)
    print(top)

    Ds = RndConfigs("data/twoFingers.g", "data/rnd_twoFingers.h5")
    Ds.set_config(start_idx)
    Ds.C.view(False, "Start Config")

    De = RndConfigs("data/twoFingers.g", "data/rnd_twoFingers.h5")
    De.set_config(end_idx)
    De.C.view(True, "Target Config")

    path = np.load(f"./data/results/{start_idx}_{end_idx}.npy", allow_pickle=True)

    # for p in path:
    #     Ds.C.setFrameState(p.state[0])
    #     Ds.C.view(True)

    S = Search(Ds.C, Ds.positions, end_idx,
        k_best=1000,
        k_best_min=100,
        k_discount=100,
        k_discount_every=10000,
        max_nodes=500000,
        min_cost=5e-3,
        use_physx=False)
    S.set_config(start_idx)

    S.test_forward_reproduction(display=5., path=path.tolist().copy())
