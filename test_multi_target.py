import numpy as np
from search_multi import SearchMulti
from rnd_configs import RndConfigs


start_idx = 0
end_idx = 3

D = RndConfigs("configs/twoFingers.g", "configs/rnd_twoFingers.h5")

S = SearchMulti(D.C, D.positions,
        max_nodes=100_000,
        min_cost=5e-2,
        verbose=2,
        stepsize=.1,
        horizon=1,
        check_collisions=True,
        sample_count=1000,
        target_prob=1.)

S.run(display=0.)
