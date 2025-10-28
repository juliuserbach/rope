from types import SimpleNamespace
from typing import TYPE_CHECKING, Optional
from src.vae import AutoencoderKL

import lpips
import torch
from torch.utils.data import DataLoader, Dataset

if TYPE_CHECKING:
    from src.decoder_generator import ArbitraryOrderGenerator

class Environment():
    """
    Reinforcement learning environment class for image generation.
    """
    def __init__(self, generator: "ArbitraryOrderGenerator", 
                 dataloader, 
                 vae: Optional[AutoencoderKL],
                 device, 
                 patch_size,
                 image_size,
                 config):
        self.generator = generator
        self.dataloader = dataloader
        self.device = device
        self.lpips_fn = lpips.LPIPS(net='alex').to(device)
        # prepare dataloader iterator
        self.data_iter = iter(self.dataloader)
        self.config = config
        # sequence length for each episode (n patches to generate)
        # N_patches = H * W / patch_size**2
        self.image_size = image_size
        self.seq_len = (image_size // patch_size) ** 2
        self.diffusion_reward = config["reward"].get("diffusion_reward", False)
        self.diffusion_reward_scale = config["reward"].get("diffusion_reward_scale", 0.1)
    
    def reset(self):
        try:
            sample = next(self.data_iter)
        except StopIteration:
            self.data_iter = iter(self.dataloader)
            sample = next(self.data_iter)

        gt, condition = sample

        device = self.device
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

        # generator.patchify now expects canonical B,C,H,W - pass gt_bchw
        gt_patches = self.generator.patchify(gt_bchw, self.generator.patch_size)

        # if self.generator.latent and getattr(self.generator, "vae", None) is not None:
        #     generator_device = next(self.generator.parameters()).device
        #     gt_image_decoded = self.generator.decode(
        #         gt_bchw.to(generator_device),
        #         output_range="normalized",
        #     ).to(gt_bchw.device)
        # else:
        gt_image_decoded = gt_bchw

        # mask to indicate which patches have been generated already (0 = generated, 1 = not generated)
        mask = torch.ones(batch_size, self.seq_len, device=device)
        history = torch.empty(batch_size, 0, self.generator.dim_patch, device=device)
        history_latent = torch.empty(batch_size, 0, self.generator.dim_latent, device=device)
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

        # per-step patch reward (negative MSE of the generated tile)
        target_patches = state['gt_patches']
        target_patch = target_patches[batch_indices, flat_query_idx]
        predicted_patch = sampled_patch.squeeze(1)
        patch_mse = torch.nn.functional.mse_loss(predicted_patch, target_patch)
        reward = -patch_mse * self.config["reward"]["mse_weight"]

        if self.diffusion_reward:
            # compute diffusion model reward for the generated patch
            diffusion_loss = self.generator.train_step(
                history_latent,
                history_idx,
                query_idx,
                condition=condition,
                target=target_patch.unsqueeze(1),
                deterministic_loss=True,
            )
            reward -= diffusion_loss * self.config["reward"]["diffusion_reward_scale"]
        
        
        # update history
        history = torch.cat([history, sampled_patch], dim=1)
        history_latent = torch.cat([history_latent, sampled_patch_latent], dim=1)
        history_idx = torch.cat([history_idx, query_idx], dim=1)

        done = (t == self.seq_len - 1)
        if done:
            # scatter history back to spatial order and unpatchify. The generator
            # now returns images in canonical B,C,H,W order.
            canvas = self.generator.scatter_to_canonical(history, history_idx)
            canvas = self.generator.unpatchify(
                canvas,
                self.generator.patch_size,
                self.image_size,
                self.image_size,
            )
            # compute reward (MSE, LPIPS, etc.) between generated image and gt
            generated_bchw = canvas  # already B,C,H,W
            mse = torch.nn.functional.mse_loss(generated_bchw, state['gt_image'])
            reward += -mse  # negative MSE as reward
            if self.config.reward.lpips_weight > 0.0:
                lpips_score = self.lpips_fn(generated_bchw, state['gt_image']).mean()
                reward += -lpips_score * self.config.reward.lpips_weight # negative LPIPS as reward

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
