"""Unified evaluation scheduler for train loops."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationSchedule:
    eval_interval: int
    log_interval: int
    start_step: int = 1

    def should_eval(self, step: int) -> bool:
        if self.eval_interval <= 0:
            return False
        return step == self.start_step or (step % self.eval_interval == 0)

    def should_log(self, step: int) -> bool:
        if self.log_interval <= 0:
            return False
        return step == self.start_step or (step % self.log_interval == 0)
