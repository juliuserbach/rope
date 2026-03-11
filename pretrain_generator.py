"""Hydra entrypoint for generator pre-training.

Deprecated alias: prefer `train_generator.py` or `train_mar_generator.py`.
"""

import hydra
from omegaconf import DictConfig

from src.training.generator_trainer import GeneratorTrainer


@hydra.main(config_path="config", config_name="default", version_base=None)
def main(cfg: DictConfig) -> None:
    GeneratorTrainer(cfg).train()


if __name__ == "__main__":
    main()
