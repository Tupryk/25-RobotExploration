import torch
from models import ReluMLP
from trainers import train
from utils import play_model_mlp
from datasets import FingerBallsDataset

device = "cuda"
dataset = FingerBallsDataset("data/results",
                             horizon=4,
                             history=1,
                             error_thresh=0.04,
                             state_sigma=.03,
                             goal_condition=True,
                             flatten_data=True)

print(len(dataset))
state, action = dataset[1]
print(state.shape, action.shape)

model = ReluMLP(state.shape[0], action.shape[0], hidden_dim=128, hidden_count=4)

# model = train(model, dataset, epochs=1024, batch_size=512, device=device, verbose=1, save_every=100)
# torch.save(model.state_dict(), "model_state-sigma.pth")

model.load_state_dict(torch.load("model.pth"))
model = model.float().to(device)
model.eval()

config_idx = 1
target_config_idx = 0
play_model_mlp(model, config_idx, target_config_idx, steps=50)
