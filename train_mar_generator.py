"""Hydra entrypoint for MAR generator pre-training."""

import hydra
from omegaconf import DictConfig

from src.training.generator_trainer import GeneratorTrainer


@hydra.main(config_path="config", config_name="train_mar_generator", version_base=None)
def main(cfg: DictConfig) -> None:
    GeneratorTrainer(cfg).train()


if __name__ == "__main__":
    main()
