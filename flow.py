import torch
import numpy as np
from torch import nn
from tqdm import trange
from torch.utils.data import DataLoader, Dataset


def train_conditional_flow_model(model: nn.Module,
                                 dataset: Dataset,
                                 epochs: int=1_000,
                                 batch_size: int=128,
                                 device: str="cpu",
                                 verbose: int=0) -> nn.Module:
    
    log_every = epochs // 10
    
    # Prepare model
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # Prepare datasets
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    losses = []
    pbar = trange(epochs, desc="Training Conditional Flow", unit="epoch")
    for epoch in pbar:
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()

            # Genrate inputs
            t = torch.rand(size=(y.shape[0], 1), device=device)
            noise = torch.randn(*y.shape, device=device)
            model_in = y * t + noise * (torch.ones(y.shape, device=device) - t)
            
            # Forward pass
            model_in = torch.concat([model_in, x, t], axis=-1)
            out = model(model_in)
            target = y - noise
            loss = torch.mean((target - out)**2)
            losses.append(loss.detach().cpu().numpy())

            # Bwd pass
            loss.backward()
            optimizer.step()

        if verbose and (epoch+1) % log_every == 0:
            mean_loss = np.mean(np.array(losses))
            losses = []
            pbar.set_postfix(loss=mean_loss)
            
    return model


def sample_conditional_flow_model(model: nn.Module,
                                  x: torch.Tensor,
                                  n_steps: int=100,
                                  n_samples: int=50,
                                  device: str="cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    model.to(device)
    indices = torch.multinomial(torch.ones(x.shape[0]), n_samples, replacement=True)
    sampled_x = x[indices].float().to(device)
    
    y_t = torch.randn((n_samples, model.output_dim)).to(device)
    initial_noise = y_t.clone()

    step_size = 1 / n_steps

    for i in range(n_steps):

        t = torch.full((n_samples, 1), i * step_size).to(device)
        model_in = torch.concat([y_t, sampled_x, t], axis=-1)
        noise_prediction = model(model_in)
        y_t += step_size * noise_prediction

    return y_t, initial_noise, sampled_x
