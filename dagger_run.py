import torch
import numpy as np
from tqdm import trange
from torch.utils.data import TensorDataset

from expert import Expert
from models import ReluMLP
from datasets import FingerBallsDataset
from FingerBallsEnv import FingerBallsEnv
from flow import train_conditional_flow_model, sample_conditional_flow_model


expert_prob = .95

# env = FingerBallsEnv(1, 0, use_vel=False, actions_noise_sigma=.01, max_steps=30)
env = FingerBallsEnv(1, 0, use_vel=False, max_steps=30)
print(env.reset()[0])

output_dim = 6
input_dim = env.getState().shape[0] + output_dim + 1
student_policy = ReluMLP(input_dim, output_dim, hidden_dim=64, hidden_count=2).float()
expert_policy = Expert(1, 0)

dataset = FingerBallsDataset("data/results",
                             horizon=1,
                             history=0,
                             error_thresh=0.04,
                             state_sigma=.0,
                             goal_condition=False,
                             episodes=["1_0.npy"],
                             flatten_data=True) # Contains initial expert trajectory

all_states = []
all_actions = []
for i in range(len(dataset)):
    s, a = dataset[i]
    all_states.append(s)
    all_actions.append(a)

all_states = torch.tensor(np.array(all_states))
all_actions = torch.tensor(np.array(all_actions))
dataset = TensorDataset(all_states, all_actions)

print(len(dataset))
state, action = dataset[0]
print(state.shape, action.shape)

# Initialize model
student_policy = train_conditional_flow_model(student_policy, dataset, epochs=256, device="cuda", verbose=1)

dagger_run_count = 100
sample_trajectories_count = 1
pbar = trange(dagger_run_count, desc="DAgger", unit="iter")

for i in pbar:

    beta = expert_prob**i

    pbar.set_postfix(beta=beta, dataset_size=len(dataset))

    use_expert = np.random.random() < beta

    states = []
    actions = []
    for ep in range(sample_trajectories_count):
        
        if use_expert:
            # Use expert to gather data
            ep_states, ep_actions = expert_policy.forward(env.get_config())

        else:
            ep_states = []
            ep_actions = []

            # Use student to gather data
            state, _ = env.reset()
            
            done = False
            while not done:
                action, _, _ = sample_conditional_flow_model(student_policy,
                                                            torch.tensor(state.reshape(1, -1)),
                                                            n_steps=10,
                                                            n_samples=1,
                                                            device="cuda")
                action = action.detach().cpu().numpy()[0]
    
                # Correct student predictions
                ep_s, ep_a = expert_policy.forward(env.get_config())
                if len(ep_s):
                    ep_states.append(state)
                    ep_actions.append(ep_a[0])

                state, _, done, _, _ = env.step(action)

        if len(ep_states):
            states.extend(ep_states)
            actions.extend(ep_actions)
    
    if not (len(states) and len(actions)): continue

    states = torch.tensor(np.array(states))
    actions = torch.tensor(np.array(actions))

    all_states = torch.concat([all_states, states], axis=0).float()
    all_actions = torch.concat([all_actions, actions], axis=0).float()
    dataset = TensorDataset(all_states, all_actions)
    
    # Retrain with new data
    student_policy = ReluMLP(input_dim, output_dim, hidden_dim=64, hidden_count=2).float()
    student_policy = train_conditional_flow_model(student_policy, dataset, epochs=256, device="cuda", verbose=1)

# Store the final student and check performance
torch.save(student_policy.state_dict(), "DAgger_student_100_1_p95.pth")

student_policy.load_state_dict(torch.load("DAgger_student_100_1_p95.pth"))
model = student_policy.float().to("cuda")
model.eval()

state, _ = env.reset()
done = False
while not done:
    action, _, _ = sample_conditional_flow_model(student_policy,
                                                torch.tensor(state.reshape(1, -1)),
                                                n_steps=10,
                                                n_samples=1,
                                                device="cuda")
    action = action.detach().cpu().numpy()[0]
    state, _, done, _, _ = env.step(action)
    env.render()
