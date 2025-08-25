import json
import numpy as np
from search import Search
from rnd_configs import RndConfigs


costs = []
for start_idx in range(67, 100):
    range_ = range(100) if start_idx != 67 else range(39, 100)
    for end_idx in range_:
        # start_idx = 1
        # end_idx = 0

        if end_idx == start_idx: continue

        D = RndConfigs("data/twoFingers.g", "data/rnd_twoFingers.h5")

        S = Search(D.C, D.positions, end_idx,
                k_best=1000,
                k_best_min=100,
                k_discount=100,
                k_discount_every=1000,
                max_nodes=500000,
                min_cost=5e-3,
                # stepsize=.05,
                # horizon=3,
                use_physx=False)

        S.set_config(start_idx)
        path, min_cost = S.run(display=0.)
        costs.append(min_cost)
        # np.save(f"./data/results_horizon/{start_idx}_{end_idx}.npy", path)
        np.save(f"./data/results/{start_idx}_{end_idx}.npy", path)
        # print(np.load(f"./data/results/{start_idx}_{end_idx}.npy", allow_pickle=True))

        # S.test_forward_reproduction(display=5.)

print(costs)
print(sum(costs)/len(costs))
with open('costs_horizon.json', 'w') as f:
    json.dump(costs, f)
