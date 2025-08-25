import time
import random
import numpy as np
import robotic as ry
from MujocoSim import *
from tqdm import trange
from sklearn.neighbors import NearestNeighbors

from utils import compute_cost, k_means, sample_cluster_balanced


class SearchNode:
    def __init__(self,
                 parent: int,
                 action: np.ndarray,
                 state: tuple,
                 time: float,
                 cost: float):
        self.parent = parent
        self.action = action
        self.state = state
        self.time = time
        self.cost = cost

class Search:
    tau_action=.1
    tau_sim=.01

    def __init__(self,
                 C: ry.Config,
                 configs: np.ndarray,
                 target_config_idx: int,
                 k_best: int=5,
                 k_best_min: int=5,
                 k_discount: int=0,
                 k_discount_every: int=0,
                 max_nodes: int=100,
                 min_cost: float=1e-3,
                 stepsize: float=.1,
                 horizon: int=1,
                 verbose: int=0,
                 smart_explore: bool=False,
                 smart_explore_target_prob: float=.2,
                 smart_explore_mini_samples: int=50,
                 use_physx: bool=False):
        
        self.C = C
        self.configs = configs
        self.obj = self.C.getFrame("obj")
        self.use_physx = use_physx

        if use_physx:
            self.sim = ry.Simulation(C, engine=ry.SimulationEngine.physx, verbose=2)
        else:
            self.sim = MjSim(open('data/twoFingers.xml', 'r').read(), C, view=False)

        self.set_config(target_config_idx)
        self.target_state = self.sim.getState()

        self.max_nodes = max_nodes
        self.stepsize = stepsize
        self.horizon = horizon
        self.smart_explore = smart_explore
        self.smart_sample_target_prob = smart_explore_target_prob
        self.smart_explore_mini_samples = smart_explore_mini_samples

        self.k_best = k_best
        self.k_best_min = k_best_min
        self.k_discount = k_discount
        self.k_discount_every = k_discount_every
        
        self.best_costs = []
        self.best_costs_idx = []
        self.best_states = []
        self.min_cost = min_cost

        relevant_frames = ["obj", "l_fing", "r_fing"]
        self.relevant_frames_weights = [1., 1., 1.]
        self.relevant_frames_idxs = [C.getFrameNames().index(rf) for rf in relevant_frames]
        self.verbose = verbose

        self.nbrs = NearestNeighbors(n_neighbors=1, metric='euclidean')
        self.kNN_nodes = np.array([])

    def set_config(self, i: int):
        self.obj.setPosition(self.configs[i,:3])
        self.C.setJointState(self.configs[i,3:])
        if self.use_physx:
            self.sim.pushConfigurationToSimulator()
        else:
            self.sim.pushConfig()

    def set_ry_config(self, C: ry.Config):
        self.C.setFrameState(C.getFrameState())
        self.C.setJointState(C.getJointState())
        if self.use_physx:
            self.sim.pushConfigurationToSimulator()
        else:
            self.sim.pushConfig()

    def simulate_action(self,
                        q_target: np.ndarray,
                        time_offset: float,
                        display: float=.1):
        if self.use_physx:
            self.sim.resetSplineRef()
        else:
            self.sim.resetSplineRef(time_offset)
        self.sim.setSplineRef(q_target.reshape(1,-1), [.1], append=False)
        
        if self.use_physx:
            t = 0
            while t < self.tau_action:
                self.sim.step([], self.tau_sim, ry.ControlMode.spline)
                if display > 0:
                    self.C.view(False, f"simulating t={time_offset+t:.2f}")
                    time.sleep(display*self.tau_sim)
                t += self.tau_sim
        else:
            self.sim.step([], self.tau_action, ry.ControlMode.spline, display)

    def pick_node(self, use_clustering: bool=False) -> tuple[int, int, list[int]]:

        k = 5
        cluster_idx = -1
        labels = []
        if not use_clustering or len(self.best_costs) < k:
            node_idx = random.choice(self.best_costs_idx)
        else:
            cost_func = lambda a, b: compute_cost(a, b, self.relevant_frames_idxs, self.relevant_frames_weights)
            labels = k_means(np.array(self.best_states), k, cost_func, max_iter=5)
            node_idx, cluster_idx = sample_cluster_balanced(self.best_costs_idx, labels)

        return node_idx, cluster_idx, labels
    
    def getNodeRelevantState(self, idx: int) -> np.ndarray:
        return self.nodes[idx].state[0][self.relevant_frames_idxs, :3].flatten()

    def run(self, display: float=1.) -> tuple[list[SearchNode], float]:
        state = self.sim.getState()
        cost = compute_cost(state, self.target_state, self.relevant_frames_idxs, self.relevant_frames_weights)
        root = SearchNode(-1, None, state, 0., cost)
        self.nodes = [root]
        self.best_costs = [cost]
        self.best_costs_idx = [0]
        self.best_states = [root.state[0]]
        self.kNN_nodes = np.array([self.getNodeRelevantState(0)])

        if self.verbose > 0:
            pbar = trange(self.max_nodes, desc="Physics RRT Search", unit="epoch")
        else:
            pbar = range(self.max_nodes)
            
        for i in pbar:
            
            cluster_idx = -1

            if self.smart_explore:

                # Fit kNN with current node states
                if len(self.nodes) != 1:
                    self.kNN_nodes = np.vstack([self.kNN_nodes, self.getNodeRelevantState(-1)])
                self.nbrs.fit(self.kNN_nodes)

                # Sample random sim state
                if np.random.uniform() < self.smart_sample_target_prob:
                    # Sample target sometimes
                    sim_sample = self.target_state[0][self.relevant_frames_idxs, :3].flatten().reshape(1, -1)
                else:
                    sim_sample = np.random.uniform(low=-.5, high=.5, size=self.kNN_nodes.shape[1]).reshape(1, -1)
                
                # Pick closest node
                _, node_idx = self.nbrs.kneighbors(sim_sample)
                node = self.nodes[node_idx[0][0]]

                # Sample random actions in closes node and pick the one closest to the sampled state
                best_node = None
                best_node_cost = float('inf')

                for _ in range(self.smart_explore_mini_samples):
                    self.sim.setState(*node.state)
                    current_q = self.C.getJointState()
                    new_node_time = node.time
                    q_targets = []

                    hor = np.random.randint(1, self.horizon+1)
                    h = range(hor)
                    for _ in h:
                        q_target = current_q + self.stepsize * np.random.randn(current_q.size)
                        q_targets.append(q_target)

                        # Simulate for control_tau time
                        self.simulate_action(q_target, new_node_time, display)
                        current_q = q_target
                        new_node_time += self.tau_action

                    # Save in new node
                    state = self.sim.getState()
                    
                    cost = np.linalg.norm(sim_sample[0] - state[0][self.relevant_frames_idxs, :3].flatten())

                    if best_node is None or cost < best_node_cost:
                        best_node = SearchNode(node_idx, np.array(q_targets), state, new_node_time, cost)
                        best_node_cost = cost

                self.nodes.append(best_node)

            else:
                # Pick random node
                node_idx, cluster_idx, cluster_labels = self.pick_node(use_clustering=False)
                node = self.nodes[node_idx]
                self.sim.setState(*node.state)

                # Random target and spline ref
                current_q = self.C.getJointState()
                
                new_node_time = node.time
                q_targets = []
                for _ in range(self.horizon):
                    q_target = current_q + self.stepsize * np.random.randn(current_q.size)
                    q_targets.append(q_target)

                    # Simulate for control_tau time
                    self.simulate_action(q_target, new_node_time, display)
                    current_q = q_target
                    new_node_time += self.tau_action

                # Save in new node
                state = self.sim.getState()
                cost = compute_cost(state, self.target_state, self.relevant_frames_idxs, self.relevant_frames_weights)
                new_node = SearchNode(node_idx, np.array(q_targets), state, new_node_time, cost)
                self.nodes.append(new_node)

            if len(self.best_costs) < self.k_best:
                self.best_costs.append(float(cost))
                self.best_costs_idx.append(len(self.nodes)-1)
                self.best_states.append(state[0])

            elif cost < max(self.best_costs):
                if cluster_idx != -1:
                    cluster_costs = [self.best_costs[i] for i in range(len(self.best_costs)) if cluster_idx == cluster_labels[i]]
                    max_cost = max(cluster_costs)
                    max_idx = self.best_costs.index(max_cost)
                else:
                    max_cost = max(self.best_costs)
                    max_idx = self.best_costs.index(max_cost)
                del self.best_costs[max_idx]
                del self.best_costs_idx[max_idx]
                del self.best_states[max_idx]
                self.best_costs.append(float(cost))
                self.best_costs_idx.append(len(self.nodes)-1)
                self.best_states.append(state[0])
            
            if (self.k_discount_every
                and not ((i + 1) % self.k_discount_every)):

                indexed_nodes = list(enumerate(self.nodes))  # (index, node)
                sorted_nodes = sorted(indexed_nodes, key=lambda pair: pair[1].cost)
                top_k = sorted_nodes[:self.k_best]

                self.best_costs_idx = [i for i, _ in top_k]
                self.best_costs = [node.cost for _, node in top_k]
                self.best_states = [node.state[0] for _, node in top_k]
                if self.k_best_min < self.k_best - self.k_discount:
                    self.k_best -= self.k_discount
                else:
                    self.k_best = self.k_best_min
                    self.k_discount_every = 0

            # Report
            if self.verbose > 0 and (i+1) % 1000 == 0:
                pbar.set_postfix(best_cost=min(self.best_costs))
                if self.verbose > 1:
                    print(f"#nodes: {len(self.nodes)} current node time: {node.time:.4f}, best cost: {min(self.best_costs)}, (k_best: {self.k_best})")

            if min(self.best_costs) <= self.min_cost:
                break
        
         # Pick best node
        min_cost = min(self.best_costs)
        min_idx = self.best_costs.index(min_cost)
        best_node_idx = self.best_costs_idx[min_idx]
        node = self.nodes[best_node_idx]

        # Back-trace it to root
        path = []
        while True:
            path.append(node)
            if node.parent == -1: break
            node = self.nodes[node.parent]
        path.reverse()
        assert path[0] == self.nodes[0]

        return path, min_cost

    def test_forward_reproduction(self, display: float=1., path: list=[]):
        Cdisp = ry.Config()
        Cdisp.addConfigurationCopy(self.C)

        if self.use_physx:
            pass
        else:
            obj = Cdisp.getFrame('obj')
            obj.setParent(Cdisp.getFrame('world'))
            obj.setJoint(ry.JT.free)

        # Pick best node
        if not len(path):
            min_cost = min(self.best_costs)
            min_idx = self.best_costs.index(min_cost)
            best_node_idx = self.best_costs_idx[min_idx]
            node = self.nodes[best_node_idx]
        else:
            node = path[-1]
        total_time = node.time

        if self.use_physx:
            Cdisp.setFrameState(node.state[0])
        Cdisp.setJointState(node.state[1])

        # Back-trace it to root
        if not len(path):
            while True:
                path.append(node)
                if node.parent == -1: break
                node = self.nodes[node.parent]
            path.reverse()
            assert path[0] == self.nodes[0]

        # Forward simulate actions in one go and compare to stored states
        self.sim.setState(*path[0].state)
        path.pop(0)
        print("=== new forward reproduction")
        self.C.view(True, "new forward reproduction")

        C_sim_state = ry.Config()
        C_sim_state.addConfigurationCopy(Cdisp)

        for node in path:
            if len(node.action.shape) == 2:
                for q in node.action:
                    print(f"node time: {node.time:.4f}/{total_time:.4f}, node cost: {node.cost}")
                    self.simulate_action(q, node.time, display)
                    C_sim_state.setFrameState(node.state[0])
                    # C_sim_state.view(False, "Sim state in node")
                    # time.sleep(display/len(path))
            else:
                q_target = node.action
                print(f"node time: {node.time:.4f}/{total_time:.4f}, node cost: {node.cost}")
                self.simulate_action(q_target, node.time, display)
                C_sim_state.setFrameState(node.state[0])
                # C_sim_state.view(False, "Sim state in node")
                # time.sleep(display/len(path))


        self.C.view(True, "Final state")
