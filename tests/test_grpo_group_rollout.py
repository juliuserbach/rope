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
        log_prob_noise_num_samples: int | None = None,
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
        self._log_prob_noise_num_samples = log_prob_noise_num_samples
        self.given_ratio = torch.zeros(batch_size, dtype=torch.float32)

    def reset(self, given_ratio=0.0, group_size=1):
        self.group_size = int(group_size)
        base_bsz = self._batch_size
        bsz = base_bsz * self.group_size
        given_ratio_tensor = (
            given_ratio.clone().to(dtype=torch.float32).view(-1)
            if torch.is_tensor(given_ratio)
            else torch.tensor([float(given_ratio)], dtype=torch.float32)
        )
        if given_ratio_tensor.numel() == 1:
            given_ratio_tensor = given_ratio_tensor.expand(bsz).clone()
        elif given_ratio_tensor.numel() == base_bsz and self.group_size > 1:
            given_ratio_tensor = given_ratio_tensor.repeat_interleave(self.group_size)
        elif given_ratio_tensor.numel() != bsz:
            raise ValueError(
                f"given_ratio must have {base_bsz} or {bsz} values for this test env."
            )
        self.given_ratio = given_ratio_tensor
        if self._history_mask_override is not None:
            history_mask = self._history_mask_override.clone().to(torch.bool)
            if history_mask.ndim != 2:
                raise ValueError("history_mask_override must have shape (batch_size, K).")
            if history_mask.shape[0] == base_bsz and self.group_size > 1:
                history_mask = history_mask.repeat_interleave(self.group_size, dim=0)
            elif history_mask.shape[0] != bsz:
                raise ValueError(
                    "history_mask_override must match base batch or expanded batch size."
                )
            k = history_mask.shape[1]
            history = torch.zeros(bsz, k, 4)
            history_idx = torch.zeros(bsz, k, dtype=torch.long).masked_fill(
                ~history_mask, -1
            )
        elif self._non_uniform:
            history_mask_base = torch.tensor(
                [[True, False], [True, True]], dtype=torch.bool
            )
            history_idx_base = torch.tensor([[0, -1], [0, 1]], dtype=torch.long)
            if history_mask_base.shape[0] != base_bsz:
                raise ValueError("non_uniform test fixture requires batch_size=2.")
            if self.group_size > 1:
                history_mask = history_mask_base.repeat_interleave(self.group_size, dim=0)
                history_idx = history_idx_base.repeat_interleave(self.group_size, dim=0)
            else:
                history_mask = history_mask_base
                history_idx = history_idx_base
            history = torch.zeros(bsz, 2, 4)
        else:
            history_mask = torch.ones(bsz, 1, dtype=torch.bool)
            history = torch.zeros(bsz, 1, 4)
            history_idx = torch.zeros(bsz, 1, dtype=torch.long)
        log_prob_noise_by_index = None
        if self._log_prob_noise_num_samples is not None:
            log_prob_noise_by_index = torch.randn(
                self._log_prob_noise_num_samples,
                bsz,
                self.seq_len,
                self.generator.dim_patch,
            )

        target_steps = self._target_steps
        if target_steps.numel() == base_bsz and self.group_size > 1:
            target_steps = target_steps.repeat_interleave(self.group_size)
        elif target_steps.numel() != bsz:
            raise ValueError("target_steps must match base or expanded batch size.")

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
            "log_prob_noise_by_index": log_prob_noise_by_index,
            "progress": torch.zeros(bsz, dtype=torch.long),
            "target_steps": target_steps.clone(),
            "final_l1": None,
        }

    def step(self, state, action, t, *, fast_rollout=False, timing=None):
        del fast_rollout, timing
        if self._log_prob_noise_num_samples is not None:
            noise = state.get("log_prob_noise_by_index")
            if not torch.is_tensor(noise):
                raise ValueError("Expected log_prob_noise_by_index tensor.")
            if noise.shape[0] != self._log_prob_noise_num_samples:
                raise ValueError("log_prob_noise_by_index num_samples mismatch.")
            if noise.shape[1] != state["mask"].shape[0]:
                raise ValueError("log_prob_noise_by_index batch size mismatch.")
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


class _RewritingEnv(_DummyEnv):
    def step(self, state, action, t, *, fast_rollout=False, timing=None):
        next_state, reward, done, extra = super().step(
            state, action, t, fast_rollout=fast_rollout, timing=timing
        )
        # Illegally rewrite a previously cached valid token.
        if next_state["history_idx"].shape[1] > 0:
            next_state["history_idx"][:, 0] = 3
        return next_state, reward, done, extra


class TestGroupRollout(unittest.TestCase):
    def test_collect_episode_allows_non_prefix_group_history(self):
        env = _DummyEnv(
            batch_size=2,
            num_actions=4,
            target_steps=[1, 1],
            non_uniform=False,
            history_mask_override=torch.tensor(
                [[False, True], [True, True]], dtype=torch.bool
            ),
        )
        policy = _DummyPolicy(num_actions=4, cache_enabled=True)
        traj = collect_episode(
            env,
            policy,
            device=torch.device("cpu"),
            given_ratio=torch.tensor([0.2, 0.2]),
            group_size=2,
        )
        self.assertEqual(tuple(traj["rewards"].shape), (1, 4))

    def test_collect_episode_raises_on_cached_history_rewrite(self):
        env = _RewritingEnv(
            batch_size=2,
            num_actions=4,
            target_steps=[2, 2],
            non_uniform=False,
        )
        policy = _DummyPolicy(num_actions=4, cache_enabled=True)
        with self.assertRaisesRegex(ValueError, "rewrites cached"):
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

        self.assertEqual(tuple(traj["rewards"].shape), (2, 8))
        self.assertTrue(torch.equal(traj["active"][0], torch.ones(8, dtype=torch.bool)))
        self.assertTrue(
            torch.equal(
                traj["active"][1],
                torch.tensor(
                    [False, False, False, False, True, True, True, True],
                    dtype=torch.bool,
                ),
            )
        )
        self.assertTrue(
            torch.equal(
                traj["given_ratio"],
                torch.tensor(
                    [0.1, 0.1, 0.1, 0.1, 0.6, 0.6, 0.6, 0.6], dtype=torch.float32
                ),
            )
        )

    def test_collect_episode_keeps_ragged_history_masks(self):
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

        self.assertEqual(tuple(traj["rewards"].shape), (1, 8))
        history_mask_full = traj["history_mask_full"].to(torch.bool)
        non_prefix_rows = (
            (~history_mask_full[:, :-1]) & history_mask_full[:, 1:]
        ).any(dim=1)
        self.assertTrue(bool(non_prefix_rows.any()))
        self.assertTrue(bool(history_mask_full[:, -1].all()))

    def test_collect_episode_handles_noise_tensor_when_base_batch_is_one(self):
        env = _DummyEnv(
            batch_size=1,
            num_actions=4,
            target_steps=[1],
            log_prob_noise_num_samples=1,
        )
        policy = _DummyPolicy(num_actions=4, cache_enabled=True)
        traj = collect_episode(
            env,
            policy,
            device=torch.device("cpu"),
            given_ratio=torch.tensor([0.3], dtype=torch.float32),
            group_size=3,
        )
        self.assertEqual(tuple(traj["rewards"].shape), (1, 3))


if __name__ == "__main__":
    unittest.main()
