import json
import numpy as np
from search import Search
from rnd_configs import RndConfigs


costs = []
for start_idx in range(100):
    for end_idx in range(100):

        if end_idx == start_idx: continue

        print(f"Start config: {start_idx}, End config: {end_idx}")

        D = RndConfigs("configs/twoFingers.g", "configs/rnd_twoFingers.h5")

        S = Search(D.C, D.positions, end_idx,
                k_best=1000,
                k_best_min=100,
                k_discount=100,
                k_discount_every=1000,
                max_nodes=50000,
                min_cost=5e-3,
                # stepsize=.05,
                # horizon=3,
                verbose=1,
                use_physx=False)

        # S.C.view(True)
        S.set_config(start_idx)
        # S.C.view(True)
        path, min_cost = S.run(display=0.)
        costs.append(min_cost)
        np.save(f"./data/results/{start_idx}_{end_idx}.npy", path)

print(costs)
print(sum(costs)/len(costs))
with open('costs_horizon.json', 'w') as f:
    json.dump(costs, f)
