import numpy as np
from search import Search
from rnd_configs import RndConfigs


start_idx = 1
end_idx = 0

D = RndConfigs("data/twoFingers.g", "data/rnd_twoFingers.h5")

S = Search(D.C, D.positions, end_idx,
        k_best=1000,
        k_best_min=100,
        k_discount=100,
        k_discount_every=1000,
        max_nodes=500000,
        min_cost=5e-3,
        verbose=1,
        stepsize=.1,
        horizon=1,
        smart_explore=True,
        smart_explore_target_prob=.2,
        smart_explore_mini_samples=50,
        use_physx=False)

S.set_config(start_idx)
path, min_cost = S.run(display=0.)
np.save(f"./data/results/{start_idx}_{end_idx}.npy", path)

S.test_forward_reproduction(display=5.)
