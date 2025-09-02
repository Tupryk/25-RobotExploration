import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from rnd_configs import RndConfigs

stable_config_count = 100
costs = np.zeros((stable_config_count, stable_config_count))
D = RndConfigs("configs/twoFingers.g", "configs/rnd_twoFingers.h5")

epsilon = 5e-2

plt.ion()
fig, ax = plt.subplots()

im = ax.imshow(costs, cmap="Blues", interpolation="nearest", vmin=0.0, vmax=2.0)

green_cmap = ListedColormap(["red"])
overlay = ax.imshow(np.full_like(costs, np.nan), cmap=green_cmap, interpolation="nearest", alpha=0.6)

plt.colorbar(im, ax=ax, label="Cost")
ax.set_title("Distance Between Configs")
ax.set_xlabel("Config")
ax.set_ylabel("Config")

for start_idx in tqdm(range(stable_config_count)):
    for end_idx in range(stable_config_count):
        if end_idx == start_idx:
            continue

        start_state = D.positions[start_idx]
        end_state = D.positions[end_idx]

        cost = np.linalg.norm(start_state - end_state)
        costs[start_idx, end_idx] = cost

    im.set_data(costs)
    mask = costs < epsilon
    overlay.set_data(np.where(mask, 1, np.nan))

    plt.pause(0.01)

plt.ioff()
plt.show()
