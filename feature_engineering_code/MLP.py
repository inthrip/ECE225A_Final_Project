import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MLP(nn.Module):
    def __init__(self, dimensions_arr):
        super().__init__()

        self.hidden_layers = nn.ModuleList()

        for i in range(1, len(dimensions_arr)):
            input_dim = dimensions_arr[i - 1]
            output_dim = dimensions_arr[i]

            h = nn.Linear(input_dim, output_dim)
            self.hidden_layers.append(h)

    def forward(self, x):
        for h in self.hidden_layers[:-1]:
            x = F.relu(h(x))

        x = self.hidden_layers[-1](x)

        return x