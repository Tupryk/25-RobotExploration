import gym
import time
import numpy as np
import robotic as ry
from gym import spaces

from MujocoSim import MjSim
from rnd_configs import RndConfigs


class ArmsBallsEnv(gym.Env):

    def __init__(self,
                 start_config_idx: int,
                 target_config_idx: int,
                 max_steps: int=50,
                 stepsize: float=.1,
                 tau: float=.1,
                 actions_noise_sigma: float=-1,
                 use_vel: bool=False,
                 guiding: bool=True):
        
        super().__init__()

        state_n = 22 if use_vel else 9
        self.observation_space = spaces.Box(low=-2., high=2., shape=(state_n,), dtype=np.float32)
        self.action_space = spaces.Box(low=-stepsize, high=stepsize, shape=(6,), dtype=np.float32)

        self.max_steps = max_steps
        self.stepsize = stepsize
        self.tau = tau
        self.actions_noise_sigma = actions_noise_sigma
        self.use_vel = use_vel
        self.guiding = guiding
        self.reward = None

        # Setup sim
        self.start_config_idx = start_config_idx
        self.reset()
        
        # Get target cost to compute cost
        De = RndConfigs("data/twoFingers.g", "data/rnd_twoFingers.h5")
        De.set_config(target_config_idx)
        sim_ = MjSim(open('data/twoFingers.xml', 'r').read(), De.C, view=False, verbose=0)
        self.target_state = sim_.getState()[0][self.relevant_frames_idxs, :3].flatten()
        del sim_

        if self.guiding:
            data_path = f"./data/results/{start_config_idx}_{target_config_idx}.npy"
            trajectory_data = np.load(data_path, allow_pickle=True)
            self.guiding_path = [t.action for t in trajectory_data]
            self.max_steps = int(len(self.guiding_path) * 1.5)

    def getState(self) -> np.ndarray:
        self.state = self.sim.getState()[0][self.relevant_frames_idxs, :3].flatten()
        if self.use_vel:
            self.state = np.concatenate((self.sim.getState()[1], self.state))
        return self.state

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self.C = ry.Config()
        self.C.addFile(ry.raiPath("../rai-robotModels/scenarios/pandasTable.g"))

        self.C.addFrame("ball") \
            .setShape(ry.ST.sphere, [.035]) \
            .setColor([.5, .7, 1.]) \
            .setPosition([0., 0., 1.]) \
            .setMass(.004)

        self.sim = MjSim(open('data/twoFingers.xml', 'r').read(), self.C, view=False, verbose=0)

        self.iter = 0

        # Relevant frame indices for cost computing
        relevant_frames = ["ball", "l_gripper", "r_gripper"]
        self.relevant_frames_idxs = [self.C.getFrameNames().index(rf) for rf in relevant_frames]

        return self.getState(), {}

    def step(self, action: np.ndarray):
        
        if self.actions_noise_sigma != -1:
            action += np.random.randn(action.shape[-1]) * self.actions_noise_sigma
        action = self.sim.getState()[1][:6] + action
        
        time_offset = self.tau * self.iter
        self.sim.resetSplineRef(time_offset)
        self.sim.setSplineRef(action.reshape(1,-1), [self.tau], append=False)
        self.sim.step([], self.tau, ry.ControlMode.spline, .0)
        
        self.iter += 1

        self.getState()

        if self.use_vel:
            self.reward = -.1 * np.linalg.norm(self.state[13:] - self.target_state)
        else:
            self.reward = -.1 * np.linalg.norm(self.state - self.target_state)
        
        if self.guiding and self.iter < len(self.guiding_path):
            guiding_step = self.guiding_path[self.iter].reshape(-1)
            self.reward += -1. * np.linalg.norm(action - guiding_step)

        self.reward = -1. * (self.reward**2)

        terminated = self.iter >= self.max_steps
        truncated = self.iter >= self.max_steps
        info = {}

        return self.state, self.reward, terminated, truncated, info

    def render(self, mode='human'):
        print("Iter: ", self.iter, "Reward: ", self.reward)
        if self.iter == 0:
            self.Ds.C.view(True)
        elif self.iter >= self.max_steps-1:
            self.Ds.C.view(True)
        elif (self.iter+1) % 5 == 0:
            self.Ds.C.view(True)
        else:
            self.Ds.C.view()
            time.sleep(.1)
