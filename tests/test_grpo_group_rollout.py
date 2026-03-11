import unittest

import torch

from src.grpo import collect_episode


class _DummyGenerator:
    def __init__(self, dim_patch: int = 4) -> None:
        self.dim_patch = dim_patch

    def init_kv_cache(self):
        return object()


class _DummyPolicy:
    def __init__(self, num_actions: int, cache_enabled: bool = True) -> None:
        self.num_actions = num_actions
        self._cache_enabled = cache_enabled

    def init_kv_cache(self):
        if not self._cache_enabled:
            return None
        return object()

    def __call__(
        self,
        history,
        history_idx,
        candidate_mask,
        condition,
        *,
        history_mask=None,
        cache=None,
    ):
        logits = torch.zeros(
            history.shape[0], candidate_mask.shape[1], device=history.device
        )
        logits = logits.masked_fill(~candidate_mask.to(torch.bool), -1e9)
        dist = torch.distributions.Categorical(logits=logits)
        value = torch.zeros(history.shape[0], device=history.device)
        return dist, value


class _DummyEnv:
    def __init__(
        self,
        *,
        batch_size: int,
        num_actions: int,
        target_steps,
        non_uniform: bool = False,
        history_mask_override: torch.Tensor | None = None,
    ):
        self.seq_len = 5
        self.group_size = 1
        self.diffusion_reward_mode = "per_step"
        self.diffusion_reward = False
        self.diffusion_reward_scale = 0.0
        self.generator = _DummyGenerator(dim_patch=4)
        self._batch_size = batch_size
        self._num_actions = num_actions
        self._target_steps = torch.tensor(target_steps, dtype=torch.long)
        self._non_uniform = non_uniform
        self._history_mask_override = history_mask_override
        self.given_ratio = torch.zeros(batch_size, dtype=torch.float32)

    def reset(self, given_ratio=0.0, group_size=1):
        self.group_size = int(group_size)
        bsz = self._batch_size
        self.given_ratio = (
            given_ratio.clone()
            if torch.is_tensor(given_ratio)
            else torch.zeros(bsz, dtype=torch.float32)
        )
        if not torch.is_tensor(self.given_ratio):
            self.given_ratio = torch.full((bsz,), float(given_ratio), dtype=torch.float32)
        if self.given_ratio.numel() == 1:
            self.given_ratio = self.given_ratio.expand(bsz).clone()
        if self._history_mask_override is not None:
            history_mask = self._history_mask_override.clone().to(torch.bool)
            if history_mask.ndim != 2 or history_mask.shape[0] != bsz:
                raise ValueError("history_mask_override must have shape (batch_size, K).")
            k = history_mask.shape[1]
            history = torch.zeros(bsz, k, 4)
            history_idx = torch.zeros(bsz, k, dtype=torch.long).masked_fill(
                ~history_mask, -1
            )
        elif self._non_uniform:
            history_mask = torch.tensor(
                [[True, False], [True, True]], dtype=torch.bool
            )
            history = torch.zeros(bsz, 2, 4)
            history_idx = torch.tensor([[0, -1], [0, 1]], dtype=torch.long)
        else:
            history_mask = torch.ones(bsz, 1, dtype=torch.bool)
            history = torch.zeros(bsz, 1, 4)
            history_idx = torch.zeros(bsz, 1, dtype=torch.long)
        return {
            "mask": torch.ones(bsz, self._num_actions, dtype=torch.bool),
            "gt_image": torch.zeros(bsz, 1, 1, 1),
            "gt": torch.zeros(bsz, 1, 1, 1),
            "gt_patches": torch.zeros(bsz, self._num_actions, 4),
            "condition": None,
            "gt_digits": None,
            "given_mask": torch.zeros(bsz, self._num_actions, dtype=torch.bool),
            "given_ratio": self.given_ratio.clone(),
            "history": history,
            "history_latent": history.clone(),
            "history_idx": history_idx,
            "history_mask": history_mask,
            "kv_cache": self.generator.init_kv_cache(),
            "solution_set": None,
            "solution_mask": None,
            "valid": torch.ones(bsz, dtype=torch.bool),
            "done_mask": torch.zeros(bsz, dtype=torch.bool),
            "accumulated_log_probs": torch.zeros(bsz),
            "log_prob_per_patch": torch.zeros(bsz, self._num_actions),
            "log_prob_noise_by_index": None,
            "progress": torch.zeros(bsz, dtype=torch.long),
            "target_steps": self._target_steps.clone(),
            "final_l1": None,
        }

    def step(self, state, action, t, *, fast_rollout=False, timing=None):
        del fast_rollout, timing
        done_mask = state["done_mask"].clone()
        active = ~done_mask
        progress = state["progress"].clone()
        progress = progress + active.to(torch.long)
        target_steps = state["target_steps"]
        done_mask = progress >= target_steps

        query_idx = action.unsqueeze(1).to(torch.long)
        new_patch = torch.zeros(state["mask"].shape[0], 1, 4)
        state["history"] = torch.cat([state["history"], new_patch], dim=1)
        state["history_latent"] = torch.cat([state["history_latent"], new_patch], dim=1)
        appended_idx = torch.where(
            active.unsqueeze(1),
            query_idx,
            torch.full_like(query_idx, -1),
        )
        state["history_idx"] = torch.cat([state["history_idx"], appended_idx], dim=1)
        state["history_mask"] = torch.cat(
            [state["history_mask"], active.unsqueeze(1)], dim=1
        )
        state["mask"] = state["mask"].clone()
        state["mask"].scatter_(1, query_idx, False)
        state["done_mask"] = done_mask
        state["progress"] = progress
        state["valid"] = torch.ones_like(done_mask, dtype=torch.bool)
        state["final_l1"] = torch.zeros_like(progress, dtype=torch.float32)
        reward = torch.zeros_like(progress, dtype=torch.float32)
        return state, reward, bool(done_mask.all()), None


class TestGroupRollout(unittest.TestCase):
    def test_collect_episode_raises_for_non_uniform_cached_group(self):
        env = _DummyEnv(batch_size=2, num_actions=4, target_steps=[1, 1], non_uniform=True)
        policy = _DummyPolicy(num_actions=4, cache_enabled=True)
        with self.assertRaisesRegex(ValueError, "Non-uniform history lengths"):
            collect_episode(
                env,
                policy,
                device=torch.device("cpu"),
                given_ratio=torch.tensor([0.2, 0.2]),
                group_size=2,
            )

    def test_collect_episode_group_concat_preserves_order(self):
        env = _DummyEnv(
            batch_size=4,
            num_actions=4,
            target_steps=[1, 1, 2, 2],
            non_uniform=False,
        )
        policy = _DummyPolicy(num_actions=4, cache_enabled=True)
        given_ratio = torch.tensor([0.1, 0.1, 0.6, 0.6], dtype=torch.float32)
        traj = collect_episode(
            env,
            policy,
            device=torch.device("cpu"),
            given_ratio=given_ratio,
            group_size=2,
        )

        self.assertEqual(tuple(traj["rewards"].shape), (2, 4))
        self.assertTrue(torch.equal(traj["active"][0], torch.ones(4, dtype=torch.bool)))
        self.assertTrue(
            torch.equal(
                traj["active"][1],
                torch.tensor([False, False, True, True], dtype=torch.bool),
            )
        )
        self.assertTrue(torch.equal(traj["given_ratio"], given_ratio))

    def test_collect_episode_trims_global_prefill_padding_per_group(self):
        # Simulate env.reset padding history to a global max prefill width:
        # first group has 0 givens (all False), second group has 2 givens.
        history_mask = torch.tensor(
            [
                [False, False],
                [False, False],
                [True, True],
                [True, True],
            ],
            dtype=torch.bool,
        )
        env = _DummyEnv(
            batch_size=4,
            num_actions=4,
            target_steps=[1, 1, 1, 1],
            non_uniform=False,
            history_mask_override=history_mask,
        )
        policy = _DummyPolicy(num_actions=4, cache_enabled=True)
        traj = collect_episode(
            env,
            policy,
            device=torch.device("cpu"),
            given_ratio=torch.tensor([0.0, 0.0, 0.5, 0.5], dtype=torch.float32),
            group_size=2,
        )

        self.assertEqual(tuple(traj["rewards"].shape), (1, 4))
        history_mask_full = traj["history_mask_full"].to(torch.bool)
        non_prefix_rows = (
            (~history_mask_full[:, :-1]) & history_mask_full[:, 1:]
        ).any(dim=1)
        self.assertFalse(bool(non_prefix_rows.any()))


if __name__ == "__main__":
    unittest.main()
