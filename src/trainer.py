"""
Implements a base trainer class for image generation models.
With FID calculation in the validation loop.
Logging using wandb.
Multi-GPU support with accelerate.
"""

import torch


class Trainer():
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def setup(self):
        # initialize model, optimizer, dataloaders, etc.
        pass

    def init_model(self):
        