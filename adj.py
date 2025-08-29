import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from rnd_configs import RndConfigs

stable_config_count = 100
costs = np.zeros((stable_config_count, stable_config_count))
D = RndConfigs("configs/twoFingers.g", "configs/rnd_twoFingers.h5")

for start_idx in tqdm(range(stable_config_count)):
    for end_idx in range(stable_config_count):

        if end_idx == start_idx: continue

        start_state = D.positions[start_idx]
        end_state = D.positions[end_idx]

        cost = np.linalg.norm(start_state - end_state)

        costs[start_idx, end_idx] = cost

print(costs.min(), costs.max())

plt.imshow(costs, cmap="Blues", interpolation="nearest", vmin=0.0, vmax=2.0)
plt.colorbar(label="Cost")
plt.title("Distance Between Configs")
plt.xlabel("Config")
plt.ylabel("Config")

plt.show()
