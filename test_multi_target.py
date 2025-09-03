from rnd_configs import RndConfigs
from search_multi import SearchMulti


D = RndConfigs("configs/twoFingers.g", "configs/rnd_twoFingers.h5")

S = SearchMulti(D.C, D.positions,
        max_nodes=100_000,
        min_cost=5e-2,
        verbose=2,
        stepsize=.1,
        check_collisions=True,
        sample_count=1000,
        target_prob=.5)

S.run(display=0.)
