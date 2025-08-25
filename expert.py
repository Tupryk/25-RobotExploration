import numpy as np
import robotic as ry

from search import Search
from rnd_configs import RndConfigs


class Expert:
    def __init__(self, start_idx: int, end_idx: int):

        self.start_idx = start_idx
        self.end_idx = end_idx

        D = RndConfigs("data/twoFingers.g", "data/rnd_twoFingers.h5")
        relevant_frames = ["obj", "l_fing", "r_fing"]
        self.relevant_frames_idxs = [D.C.getFrameNames().index(rf) for rf in relevant_frames]

        self.S = Search(D.C, D.positions, end_idx,
                        k_best=1000,
                        k_best_min=100,
                        k_discount=100,
                        k_discount_every=1000,
                        max_nodes=50_000,
                        # min_cost=.05,
                        min_cost=.01,
                        # stepsize=.05,
                        verbose=0,
                        use_physx=False)

        self.S.set_config(self.start_idx)
    
    def forward(self, start_config: ry.Config=None) -> tuple[np.ndarray, np.ndarray]:

        if start_config != None:
            self.S.set_ry_config(start_config)
        else:
            self.S.set_config(self.start_idx)

        path, min_cost = self.S.run(display=0.)
        if min_cost > .05:
            return np.array([]), np.array([])

        states = []
        actions = []
        node_count = len(path)
        for i in range(node_count-1):
            state = path[i].state[0][self.relevant_frames_idxs, :3].flatten()
            action = path[i+1].action[0]
            states.append(state)
            actions.append(action)

        states = np.array(states)
        actions = np.array(actions)

        return states, actions