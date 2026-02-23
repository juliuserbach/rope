"""Hydra entrypoint for policy GRPO training."""

import hydra
from omegaconf import DictConfig

from src.training.policy_trainer import PolicyTrainer


@hydra.main(config_path="config", config_name="policy_train", version_base=None)
def main(cfg: DictConfig) -> None:
    PolicyTrainer(cfg).train()


if __name__ == "__main__":
    main()
