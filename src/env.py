from types import SimpleNamespace
from typing import TYPE_CHECKING

import lpips
import torch
from torch.utils.data import DataLoader, Dataset

if TYPE_CHECKING:
    from src.decoder_generator import ArbitraryOrderGenerator

class Environment():
    """
    Reinforcement learning environment class for image generation.
    """
    def __init__(self, generator: "ArbitraryOrderGenerator", dataloader, config):
        self.generator = generator
        self.dataloader = dataloader
        self.lpips_fn = lpips.LPIPS(net='alex').to(config.device)
        # prepare dataloader iterator
        self.data_iter = iter(self.dataloader)
        self.config = config
        # sequence length for each episode (n patches to generate)
        # N_patches = H * W / patch_size**2
        self.seq_len = (config.image_size // config.patch_size) ** 2
    
    def reset(self):
        try:
            sample = next(self.data_iter)
        except StopIteration:
            self.data_iter = iter(self.dataloader)
            sample = next(self.data_iter)

        gt, condition = self._split_sample(sample)

        device = self.config.device
        gt = gt.to(device)
        if condition is not None and hasattr(condition, "to"):
            condition = condition.to(device=device, dtype=torch.long)

        batch_size = gt.shape[0]
        img_channels = self.generator.dim_patch // (self.generator.patch_size ** 2)
        if gt.ndim == 4 and gt.shape[1] == img_channels:
            gt_bchw = gt
            gt_bhwc = gt.permute(0, 2, 3, 1).contiguous()
        elif gt.ndim == 4 and gt.shape[-1] == img_channels:
            gt_bhwc = gt
            gt_bchw = gt.permute(0, 3, 1, 2).contiguous()
        else:
            raise ValueError(f"Unexpected ground-truth shape {gt.shape} for image channels {img_channels}.")

        gt_patches = self.generator.patchify(gt_bhwc, self.generator.patch_size)

        if self.config.latent and getattr(self.generator, "vae", None) is not None:
            generator_device = next(self.generator.parameters()).device
            gt_image_decoded = self.generator.decode(
                gt_bchw.to(generator_device),
                output_range="normalized",
            ).to(gt_bchw.device)
        else:
            gt_image_decoded = gt_bchw

        # mask to indicate which patches have been generated already (0 = generated, 1 = not generated)
        mask = torch.ones(batch_size, self.seq_len, device=device)
        history = torch.empty(batch_size, 0, self.generator.dim_patch, device=device)
        history_latent = torch.empty(batch_size, 0, self.config.dim_latent, device=device)
        history_idx = torch.empty(batch_size, 0, dtype=torch.long, device=device)

        self.mask = mask
        state = {
            'mask': mask,
            'gt_image': gt_image_decoded,
            'gt': gt_bchw,
            'gt_patches': gt_patches,
            'condition': condition,
            'history': history,
            'history_latent': history_latent,
            'history_idx': history_idx,
        }
        return state

    @staticmethod
    def _split_sample(sample):
        """
        Split a dataset sample into (images, condition). Supports tuples, mappings and simple dataclasses.
        """
        if isinstance(sample, dict):
            image = (
                sample.get("image")
                or sample.get("images")
                or sample.get("gt")
                or sample.get("input")
            )
            condition = (
                sample.get("condition")
                or sample.get("label")
                or sample.get("labels")
                or sample.get("y")
            )
            if image is None:
                raise ValueError("Could not find image tensor in dataset batch.")
            return image, condition

        if isinstance(sample, (list, tuple)):
            if not sample:
                raise ValueError("Received empty batch from dataloader.")
            image = sample[0]
            condition = sample[1] if len(sample) > 1 else None
            return image, condition

        image_attr = getattr(sample, "image", None)
        if image_attr is not None:
            condition = getattr(sample, "condition", None)
            if condition is None:
                condition = getattr(sample, "label", None)
            if condition is None:
                condition = getattr(sample, "labels", None)
            return image_attr, condition

        return sample, None

    def step(self, state, action, t):
        """
        Take a step in the environment by applying the action (which patch to generate)
        at time step t to the canvas.
        """
        # action is the patch index to generate
        # mask saves which patches are still to be generated (1 = not generated, 0 = generated)
        # history are the patches generated so far (in latent space)
        # history_idx are the indices of the generated patches
        mask = state['mask']
        history_latent = state['history_latent']
        history = state['history']
        history_idx = state['history_idx']
        condition = state['condition']

        if action.dim() == 1:
            query_idx = action.unsqueeze(1)
        else:
            query_idx = action
        query_idx = query_idx.long()

        # predict the next patch conditioning
        sampled_patch, sampled_patch_latent = self.generator.generate(
            history_latent,
            history_idx,
            query_idx=query_idx,
            condition=condition
        )
        # update mask: set the generated patch to 0
        batch_indices = torch.arange(mask.shape[0], device=mask.device)
        flat_query_idx = query_idx.squeeze(-1)
        if flat_query_idx.ndim == 0:
            flat_query_idx = flat_query_idx.unsqueeze(0)
        mask[batch_indices, flat_query_idx] = 0
        # update history
        history = torch.cat([history, sampled_patch], dim=1)
        history_latent = torch.cat([history_latent, sampled_patch_latent], dim=1)
        history_idx = torch.cat([history_idx, query_idx], dim=1)

        # per-step patch reward (negative MSE of the generated tile)
        target_patches = state['gt_patches']
        target_patch = target_patches[batch_indices, flat_query_idx]
        predicted_patch = sampled_patch.squeeze(1)
        patch_mse = torch.nn.functional.mse_loss(predicted_patch, target_patch)
        reward = -patch_mse

        done = (t == self.seq_len - 1)
        if done:
            # permute to canocical order
            canvas = self.generator.scatter_to_canonical(history, history_idx)
            canvas = self.generator.unpatchify(
                canvas,
                self.generator.patch_size,
                self.config.image_size,
                self.config.image_size,
            )
            # compute reward (MSE, LPIPS, etc.) between generated image and gt
            if self.config.latent:
                # decode
                canvas = self.generator.decode(canvas)
            if canvas.ndim == 4 and canvas.shape[1] != state['gt_image'].shape[1]:
                generated_bchw = canvas.permute(0, 3, 1, 2).contiguous()
            else:
                generated_bchw = canvas
            mse = torch.nn.functional.mse_loss(generated_bchw, state['gt_image'])
            reward += -mse  # negative MSE as reward
            if self.config.use_lpips:
                lpips_score = self.lpips_fn(generated_bchw, state['gt_image']).mean()
                reward += -lpips_score  # negative LPIPS as reward

        next_state = {
            'history': history,
            'history_latent': history_latent,
            'history_idx': history_idx,
            'mask': mask,
            'gt_image': state['gt_image'],
            'gt': state['gt_image'],
            'gt_patches': state['gt_patches'],
            'condition': condition,
        }

        self.mask = mask
        return next_state, reward, done
    
    def rand_action(self):
        """
        Sample a random action (patch index) from the available patches.
        """
        mask = self.mask
        batch_size = mask.shape[0]
        device = mask.device
        actions = []
        for b in range(batch_size):
            available = torch.nonzero(mask[b] > 0, as_tuple=False).squeeze(-1)
            if available.numel() == 0:
                raise RuntimeError("No available actions remaining to sample.")
            rand_idx = torch.randint(0, available.size(0), (1,), device=device)
            actions.append(available[rand_idx])
        return torch.stack(actions, dim=0).squeeze(-1)
