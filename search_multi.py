import pickle
import numpy as np
import robotic as ry
from tqdm import trange
from MujocoSim import MjSim
from sklearn.neighbors import NearestNeighbors

from AdjMap import AdjMap
from utils import compute_cost, randint_excluding


class MultiSearchNode:
    def __init__(self,
                 parent: int,
                 action: np.ndarray,
                 state: tuple,
                 time: float,
                 costs: list,
                 path: list=None,
                 explore_node: bool=False,
                 target_config_idx: int=-1):
        self.parent = parent
        self.action = action
        self.state = state
        self.time = time
        self.path = path
        self.explore_node = explore_node        
        self.costs = costs
        self.target_config_idx = target_config_idx

class SearchMulti:
    tau_action=.1
    tau_sim=.01 # Doesnt get used at the moment

    def __init__(self,
                 C: ry.Config,
                 configs: np.ndarray,
                 max_nodes: int=100,
                 min_cost: float=5e-2,
                 stepsize: float=.1,
                 horizon: int=1,
                 verbose: int=0,
                 check_collisions: bool=False,
                 multi_target: bool=True,
                 target_prob: float=.2,
                 sample_count: int=1000):
        
        self.run_name = "nouniformstart1_"
        self.C = C
        self.configs = configs
        self.obj = self.C.getFrame("obj")

        self.sim = MjSim(open("configs/twoFingers.xml", 'r').read(), C, view=False, verbose=0)

        self.max_nodes = max_nodes
        self.stepsize = stepsize
        self.horizon = horizon
        self.target_prob = target_prob

        self.min_cost = min_cost

        self.check_collisions = check_collisions
        self.sample_count = sample_count
        self.robot_non_collidables = ["l_fing", "r_fing"]
        self.env_non_collidables = ["table", "wall", "box"]
        self.relevant_frame_names = ["obj", "l_fing", "r_fing"]
        self.relevant_frames_weights = [1., 1., 1.]
        self.relevant_frames_idxs = [C.getFrameNames().index(rf) for rf in self.relevant_frame_names]
        self.verbose = verbose

        self.nbrs = NearestNeighbors(n_neighbors=1, metric='euclidean')
        
        self.target_states = []

        for i in range(100):
            self.obj.setPosition(self.configs[i,:3])
            self.C.setJointState(self.configs[i,3:])
            self.sim.pushConfig()
            state = self.sim.getState()
            self.target_states.append(state)

        self.multi_target = multi_target
        self.adj_map = AdjMap(self.min_cost)

    def simulate_action(self,
                        q_target: np.ndarray,
                        time_offset: float,
                        display: float=.1):
        
        self.sim.resetSplineRef(time_offset)
        self.sim.setSplineRef(q_target.reshape(1,-1), [.1], append=False)
        
        self.sim.step([], self.tau_action, ry.ControlMode.spline, display)
    
    def getNodeRelevantState(self, tree_idx: int, idx: int) -> np.ndarray:
        node_state = self.trees[tree_idx][idx].state[0][self.relevant_frames_idxs, :3].flatten()
        return node_state

    def reset_trees(self):

        self.trees = []
        self.trees_kNNs = []
        for i in range(100):

            self.obj.setPosition(self.configs[i,:3])
            self.C.setJointState(self.configs[i,3:])
            self.sim.pushConfig()
            state = self.sim.getState()
        
            costs = self.compute_costs(state)
            root = MultiSearchNode(-1, None, state, 0., costs)
            self.trees.append([root])

            kNN_state_list = np.array([self.getNodeRelevantState(i, 0)])
            self.trees_kNNs.append(kNN_state_list)

    def sample_q_target(self, current_q: np.ndarray):
        
        # TODO: Check if this should be changed to something that resamples the node if there are collisions.
        if self.check_collisions:
            while True:
                q_target = current_q + self.stepsize * np.random.randn(current_q.size)
                self.C.setJointState(q_target)

                collisions = False
                for rf in self.robot_non_collidables:
                    for ef in self.env_non_collidables:
                        collisions = collisions or 0.01 < self.C.eval(ry.FS.negDistance, [rf, ef])[0][0]
                
                if not collisions: break
        else:
            q_target = current_q + self.stepsize * np.random.randn(current_q.size)

        return q_target
    
    def compute_costs(self, state: tuple) -> list:
        costs = []
        for t in self.target_states:
            cost = compute_cost(state, t, self.relevant_frames_idxs, self.relevant_frames_weights)
            costs.append(cost)
        return costs

    def run(self, display: float=1.) -> tuple[list[MultiSearchNode], float]:
        
        self.reset_trees()

        if self.verbose > 0:
            pbar = trange(self.max_nodes, desc="Physics RRT Search", unit="epoch")
        else:
            pbar = range(self.max_nodes)
            
        self.adj_map.save(prefix=f"{self.run_name}start_")

        for _ in pbar:

            # start_idx = np.random.randint(0, 100)
            start_idx = 1
        
            # Fit kNN with current node states
            if len(self.trees[start_idx]) != 1:
                self.trees_kNNs[start_idx] = np.vstack([self.trees_kNNs[start_idx], self.getNodeRelevantState(start_idx, -1)])
            self.nbrs.fit(self.trees_kNNs[start_idx])

            # Sample random sim state
            exploring = not (np.random.uniform() < self.target_prob)
            target_config_idx = -1
            if exploring:
                # Sample target sometimes
                sim_sample = np.random.uniform(low=-1., high=1., size=self.trees_kNNs[start_idx].shape[1]).reshape(1, -1)
            else:
                target_config_idx = randint_excluding(0, 100, start_idx)
                t = self.target_states[target_config_idx]
                sim_sample = t[0][self.relevant_frames_idxs, :3].flatten()
                sim_sample = sim_sample.reshape(1, -1)
            
            # Pick closest node
            _, node_idx = self.nbrs.kneighbors(sim_sample)
            node_idx = int(node_idx[0][0])
            node = self.trees[start_idx][node_idx]

            # Sample random actions in closes node and pick the one closest to the sampled state
            best_node = None
            best_node_cost = float("inf")

            for _ in range(self.sample_count):
                self.sim.setState(*node.state)
                current_q = self.C.getJointState()
                new_node_time = node.time
                q_targets = []

                hor = np.random.randint(1, self.horizon+1)
                h = range(hor)
                for _ in h:
                    q_target = self.sample_q_target(current_q)
                    q_targets.append(q_target)

                    # Simulate for control_tau time
                    self.simulate_action(q_target, new_node_time, display)
                    current_q = q_target  # This might be wrong, ei. should be self.C.getJointState()
                    new_node_time += self.tau_action

                # Save in new node
                state = self.sim.getState()
                eval_state = state[0][self.relevant_frames_idxs, :3].flatten()

                cost2target = np.linalg.norm(sim_sample[0] - eval_state)

                if best_node is None or cost2target < best_node_cost:
                    best_node = MultiSearchNode(node_idx,
                                                np.array(q_targets),
                                                state,
                                                new_node_time,
                                                [],
                                                explore_node=exploring,
                                                target_config_idx=target_config_idx)
                    best_node_cost = cost2target

            costs = self.compute_costs(state)
            best_node.costs = costs
            self.trees[start_idx].append(best_node)

            # Report
            if self.verbose > 1:
                for i in range(100):
                    if self.trees[start_idx][-1].costs[i] < self.adj_map.costs[start_idx, i]:
                        self.adj_map.set_value(start_idx, i, self.trees[start_idx][-1].costs[i])
                self.adj_map.update_data()
                
                mask = ~np.eye(self.adj_map.costs.shape[0], dtype=bool)
                masked = self.adj_map.costs[mask]
                pbar.set_postfix(avg_cost=masked.mean(), min_cost=masked.min())

        self.adj_map.save(prefix=f"{self.run_name}end_")

        with open(f"{self.run_name}trees.pkl", "wb") as f:
            pickle.dump(self.trees, f)
