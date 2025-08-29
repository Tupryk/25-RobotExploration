import cma
import time
import random
import numpy as np
import robotic as ry
from MujocoSim import *
from tqdm import trange
from sklearn.neighbors import NearestNeighbors

from utils import compute_cost, k_means, sample_cluster_balanced, compute_contacts


class SearchNode:
    def __init__(self,
                 parent: int,
                 action: np.ndarray,
                 state: tuple,
                 time: float,
                 cost: float,
                 path: list=None,
                 contacts: list=np.array([]),
                 explore_node: bool=False):
        self.parent = parent
        self.action = action
        self.state = state
        self.time = time
        self.cost = cost
        self.path = path
        self.contacts = contacts
        self.explore_node = explore_node

class Search:
    tau_action=.1
    tau_sim=.01

    def __init__(self,
                 C: ry.Config,
                 configs: np.ndarray,
                 target_config_idx: int,
                 target_config_C: ry.Config=None,
                 k_best: int=5,
                 k_best_min: int=5,
                 k_discount: int=0,
                 k_discount_every: int=0,
                 max_nodes: int=100,
                 min_cost: float=1e-3,
                 stepsize: float=.1,
                 horizon: int=1,
                 verbose: int=0,
                 check_collisions: bool=False,
                 smart_explore: bool=False,
                 sample_stable_configs: bool=False,
                 expresive_cost: bool=False,
                 smart_explore_target_prob: float=.2,
                 samples_per_dim: int=1000,
                 smart_explore_sampling: str="sub_rrt",
                 use_physx: bool=False):
        
        if smart_explore and expresive_cost and not sample_stable_configs and smart_explore_sampling != "rs":
            raise Exception("If you want an expresive cost you need to sample from stable configs. Also, only implemented for RS.")
        
        self.C = C
        self.configs = configs
        self.obj = self.C.getFrame("obj")
        self.use_physx = use_physx
        self.contactees_objs = ["l_fing", "r_fing", "obj"]
        self.contacted_objs = ["table", "wall", "box", "l_fing", "r_fing", "obj"]

        if use_physx:
            self.sim = ry.Simulation(C, engine=ry.SimulationEngine.physx, verbose=2)
        else:
            self.sim = MjSim(open("configs/twoFingers.xml", 'r').read(), C, view=False, verbose=0)

        if target_config_idx != -1:
            self.set_config(target_config_idx)
        else:
            self.set_ry_config(target_config_C)
        self.target_state = self.sim.getState()
        self.target_contacts = compute_contacts(self.C, self.contactees_objs, self.contacted_objs)

        self.max_nodes = max_nodes
        self.stepsize = stepsize
        self.horizon = horizon
        self.smart_explore = smart_explore
        self.smart_sample_target_prob = smart_explore_target_prob
        self.smart_explore_sampling = smart_explore_sampling

        self.k_best = k_best
        self.k_best_min = k_best_min
        self.k_discount = k_discount
        self.k_discount_every = k_discount_every
        
        self.nodes = []
        self.best_costs = []
        self.best_costs_idx = []
        self.best_states = []
        self.min_cost = min_cost

        self.check_collisions = check_collisions
        self.samples_per_dim = samples_per_dim
        self.expresive_cost = expresive_cost
        self.sample_stable_configs = sample_stable_configs
        self.robot_non_collidables = ["l_fing", "r_fing"]
        self.env_non_collidables = ["table", "wall", "box"]
        self.relevant_frame_names = ["obj", "l_fing", "r_fing"]
        self.relevant_frames_weights = [1., 1., 1.]
        self.relevant_frames_idxs = [C.getFrameNames().index(rf) for rf in self.relevant_frame_names]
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
        node_state = self.nodes[idx].state[0][self.relevant_frames_idxs, :3].flatten()
        if self.expresive_cost:
            node_state = np.concat((node_state, self.nodes[idx].contacts))
        return node_state

    def set_start_node(self, root: SearchNode):
        self.nodes = [root]
        self.best_costs = [root.cost]
        self.best_costs_idx = [0]
        self.best_states = [root.state[0]]
        self.kNN_nodes = np.array([self.getNodeRelevantState(0)])

    def sample_q_target(self, current_q: np.ndarray):
        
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

    def run(self, display: float=1.) -> tuple[list[SearchNode], float]:
        
        if len(self.nodes) == 0:
            state = self.sim.getState()
            
            cost = compute_cost(state, self.target_state, self.relevant_frames_idxs, self.relevant_frames_weights)
            root_contacts = compute_contacts(self.sim.C, self.contactees_objs, self.contacted_objs)
            root = SearchNode(-1, None, state, 0., cost, contacts=root_contacts)
            self.set_start_node(root)

        if self.verbose > 0:
            name = "SUB Physics RRT Search" if self.verbose > 6 else "Physics RRT Search"
            pbar = trange(self.max_nodes, desc=name, unit="epoch")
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
                exploring = not (np.random.uniform() < self.smart_sample_target_prob)
                if exploring:
                    # Sample target sometimes
                    if self.sample_stable_configs:
                        ci = np.random.randint(0, 100)
                        self.obj.setPosition(self.configs[ci,:3])
                        self.C.setJointState(self.configs[ci,3:])
                        frame_state = self.C.getFrameState()
                        sim_sample = frame_state[self.relevant_frames_idxs, :3].flatten()
                        if self.expresive_cost:
                            sim_sample = np.concat((sim_sample, compute_contacts(self.C, self.contactees_objs, self.contacted_objs)))
                        sim_sample = sim_sample.reshape(1, -1)
                    else:
                        sim_sample = np.random.uniform(low=-1., high=1., size=self.kNN_nodes.shape[1]).reshape(1, -1)
                else:
                    sim_sample = self.target_state[0][self.relevant_frames_idxs, :3].flatten()
                    if self.expresive_cost:
                        sim_sample = np.concat((sim_sample, self.target_contacts))
                    sim_sample = sim_sample.reshape(1, -1)
                
                # Pick closest node
                _, node_idx = self.nbrs.kneighbors(sim_sample)
                node_idx = int(node_idx[0][0])
                node = self.nodes[node_idx]

                if self.smart_explore_sampling == "sub_rrt":
                    # Use the ES method to travel to the sampled state
                    end_C = ry.Config()
                    end_C.addConfigurationCopy(self.C)
                    end_C.setJointState(sim_sample[..., 3:][0])
                    for j, name in enumerate(self.relevant_frame_names):
                        end_C.getFrame(name).setPosition(sim_sample[..., j:j+3][0])

                    S = Search(end_C, None, -1, end_C,
                            k_best=1000,
                            k_best_min=10,
                            k_discount=100,
                            k_discount_every=100,
                            max_nodes=1000,
                            stepsize=self.stepsize,
                            verbose=0)

                    new_root = SearchNode(-1, node.action, node.state, node.time, cost)
                    S.set_start_node(new_root)
                    path, cost = S.run(display=0.)
                    del S

                    cost = compute_cost(path[-1].state, self.target_state, self.relevant_frames_idxs, self.relevant_frames_weights)
                    new_node = SearchNode(node_idx, path[-1].action, path[-1].state, path[-1].time, cost, path, exploring)
                    self.nodes.append(new_node)

                elif self.smart_explore_sampling == "rs":
                    # Sample random actions in closes node and pick the one closest to the sampled state
                    best_node = None
                    best_node_cost = float('inf')
                    smart_explore_mini_samples = len(self.C.getJointState()) * self.samples_per_dim

                    for _ in range(smart_explore_mini_samples):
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
                        contacts = compute_contacts(self.sim.C, self.contactees_objs, self.contacted_objs)
                        eval_state = state[0][self.relevant_frames_idxs, :3].flatten()
                        if self.expresive_cost:
                            eval_state = np.concat((eval_state, contacts))

                        cost2target = np.linalg.norm(sim_sample[0] - eval_state)

                        if best_node is None or cost2target < best_node_cost:
                            cost = compute_cost(state, self.target_state, self.relevant_frames_idxs, self.relevant_frames_weights)
                            best_node = SearchNode(node_idx, np.array(q_targets), state, new_node_time, cost, explore_node=exploring, contacts=contacts)
                            best_node_cost = cost2target

                    self.nodes.append(best_node)

                elif self.smart_explore_sampling == "cma":
                    # Use BBO to sample next action
                    current_q = self.C.getJointState()
                    init_q = current_q + self.stepsize * np.random.randn(current_q.size)

                    def eval_q_target(q: np.ndarray) -> float:
                        self.sim.setState(*node.state)
                        self.simulate_action(q, node.time, display)
                        state = self.sim.getState()
                        cost_to_target = np.linalg.norm(sim_sample[0] - state[0][self.relevant_frames_idxs, :3].flatten())
                        return cost_to_target
                    
                    bbo_options = {
                        "maxfevals": 60,
                        "popsize": 10,
                        "ftarget": 0,
                        "verb_disp": 0,   # no display output
                        "verb_log": 0,    # no logging to files
                        "verbose": -9     # extra suppression of messages
                    }
                    q_best, es_result = cma.fmin2(eval_q_target, x0=init_q, sigma0=0.1, options=bbo_options)

                    best_cost = es_result.result.fbest
                    
                    self.sim.setState(*node.state)
                    self.simulate_action(q_best, node.time, display)
                    state = self.sim.getState()

                    new_node_time = node.time + self.tau_action
                    cost = compute_cost(state, self.target_state, self.relevant_frames_idxs, self.relevant_frames_weights)
                    best_node = SearchNode(node_idx, q_best, state, new_node_time, cost, explore_node=exploring)
                    self.nodes.append(best_node)

                else:
                    raise Exception(f"Smart explore sampling method '{self.smart_explore_sampling}' not implemented yet!")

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
                    q_target = self.sample_q_target(current_q)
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
            if self.verbose > 0:
                if not self.smart_explore:
                    pbar.set_postfix(k_best=self.k_best, best_cost=min(self.best_costs))
                else:
                    pbar.set_postfix(best_cost=min(self.best_costs))
            if self.verbose > 1 and (i+1) % 1000 == 0:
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

        exploring_count = len([n for n in path if n.explore_node])
        if self.verbose > 0:
            print((exploring_count/len(path))*100, "% exploring nodes")
        # Forward simulate actions in one go and compare to stored states
        self.sim.setState(*path[0].state)
        path.pop(0)
        print("=== new forward reproduction")
        self.C.view(True, "new forward reproduction")

        C_sim_state = ry.Config()
        C_sim_state.addConfigurationCopy(Cdisp)

        for node in path:
            if node.path:
                for n in node.path[1:]:
                    C_sim_state = self.execute_node(n, C_sim_state, display)
            else:
                C_sim_state = self.execute_node(node, C_sim_state, display)
            print(f"node time: {node.time:.4f}/{total_time:.4f}, node cost: {node.cost}")

        self.C.view(True, "Final state")
    
    def execute_node(self, node: SearchNode, C_sim_state: ry.Config, display: float) -> ry.Config:

        if len(node.action.shape) == 2:
            for q in node.action:
                self.simulate_action(q, node.time, display)
                C_sim_state.setFrameState(node.state[0])
        else:
            q_target = node.action
            self.simulate_action(q_target, node.time, display)
            C_sim_state.setFrameState(node.state[0])
        
        return C_sim_state
