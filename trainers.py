import torch
import numpy as np
from torch import nn
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader


def train(model: nn.Module,
          dataset: Dataset,
          epochs: int=100,
          batch_size: int=128,
          device: str="cpu",
          save_every: int=-1,
          verbose: int=0) -> nn.Module:
    
    # log_every = epochs // 10
    log_every = 1
    
    # Prepare model
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    
    # Prepare datasets
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    loss_func = nn.MSELoss()

    losses = []
    for epoch in range(epochs):
        losses_epoch = []
        for X, y in loader:

            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()

            # Forward pass
            out = model(X)

            # Bwd pass
            loss = loss_func(out, y)
            loss.backward()
            optimizer.step()

            losses_epoch.append(loss.detach().cpu().numpy())

        if verbose and (epoch+1) % log_every == 0:
            mean_loss = np.mean(np.array(losses_epoch))
            losses.append(mean_loss)
            losses_epoch = []
            print("Epoch %d,\t Loss %f " % (epoch+1, mean_loss))
        
        if save_every != -1 and (epoch+1) % save_every == 0:
            torch.save(model.state_dict(), f"model_epoch{epoch+1}.pth")
    
    plt.plot(losses)
    plt.show()
    return model
