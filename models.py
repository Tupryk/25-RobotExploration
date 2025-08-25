import torch.nn as nn


class ReluMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim: int=16, hidden_count: int=2):
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        layers = [nn.Linear(input_dim, hidden_dim)]
        for _ in range(hidden_count):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.linears = nn.ModuleList(layers)

        # Init using kaiming
        # Only use this when working with relu activations (for exploding/vanishing gradients)
        for layer in self.linears:
            nn.init.kaiming_uniform_(layer.weight)

    def forward(self, x):
        for l in self.linears[:-1]:
            x = nn.ReLU()(l(x))
        return self.linears[-1](x)
    