from types import SimpleNamespace
from typing import TYPE_CHECKING, Optional
from src.vae import AutoencoderKL

import lpips
import torch
from torch.utils.data import DataLoader, Dataset
from src.utils import decode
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
                 online_encode,
                 config):
        self.generator = generator
        self.dataloader = dataloader
        self.device = device
        self.vae = vae
        self.online_encode = online_encode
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
        self.generator_trainable = any(p.requires_grad for p in self.generator.parameters())
    
    def reset(self, given_ratio: float = 0.0):
        self.given_ratio = given_ratio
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
        

        if self.vae is not None and self.online_encode:
            # encode ground-truth images to latent space
            with torch.no_grad():
                gt = self.vae.encode(gt).sample() * self.vae.scale_factor
            
        gt_patches = self.generator.patchify(
            gt,
            self.generator.patch_size,
        )  # B, N_patches, dim_patch

        if given_ratio > 0.0:
            # randomly select patches which are given (not to be generated)
            num_given = int(self.seq_len * given_ratio)
            permutations = torch.argsort(torch.rand(batch_size, self.seq_len, device=device), dim=-1)
            history_idx = permutations[:, :num_given]  # B, num_given
            history = torch.gather(
                gt_patches,
                1,
                history_idx.unsqueeze(-1).expand(-1, -1, gt_patches.shape[-1]),
            )  # B, num_given, dim_patch
            # encode given patches to latent space
            history_latent = self.generator.to_latent(history)
            mask = torch.ones(batch_size, self.seq_len, device=device)
            batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
            mask[batch_indices, history_idx] = 0  # mark given patches as generated
        else:
            history = torch.empty(batch_size, 0, self.generator.dim_patch, device=device)
            history_latent = torch.empty(batch_size, 0, self.generator.dim_latent, device=device)
            history_idx = torch.empty(batch_size, 0, dtype=torch.long, device=device)
            mask = torch.ones(batch_size, self.seq_len, device=device)

        # init kv-cache 
        kv_cache = self.generator.init_kv_cache()


        self.mask = mask
        state = {
            'mask': mask,
            'gt_image': gt,
            'gt': gt,
            'gt_patches': gt_patches,
            'condition': condition,
            'history': history,
            'history_latent': history_latent,
            'history_idx': history_idx,
            'kv_cache': kv_cache,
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
        kv_cache = state.get('kv_cache', None)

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
            condition=condition,
            cache=kv_cache,
        )
        # update mask: set the generated patch to 0
        batch_indices = torch.arange(mask.shape[0], device=mask.device)
        flat_query_idx = query_idx.squeeze(-1)
        if flat_query_idx.ndim == 0:
            flat_query_idx = flat_query_idx.unsqueeze(0)
        mask[batch_indices, flat_query_idx] = 0

        # per-step reward kept per sample (B,)
        batch_size = mask.shape[0]
        target_patches = state['gt_patches']
        target_patch = target_patches[batch_indices, flat_query_idx]
        predicted_patch = sampled_patch.squeeze(1)
        reward = torch.zeros(batch_size, device=mask.device, dtype=predicted_patch.dtype)
        diffusion_loss = None

        if self.diffusion_reward or self.generator_trainable:
            # compute diffusion model reward for the generated patch
            diffusion_loss = self.generator.train_step(
                history_latent,
                history_idx,
                query_idx,
                condition=condition,
                target=target_patch.unsqueeze(1),
                deterministic_loss=False,
            )
            if self.diffusion_reward:
                reward = reward - diffusion_loss * self.config["reward"]["diffusion_reward_scale"]
        if self.config["reward"].get("accuracy", 0.0) > 0.0 or (self.config["reward"].get("positive_accuracy_reward", 0.0) > 0.0 and t == self.seq_len - 1):
            # measure time to compute accuracy reward
            generated_patches = torch.ones(
                history.shape[0],
                self.seq_len,
                self.generator.dim_patch,
                device=mask.device,
                dtype=history.dtype,
            ) * 0.5
            # fill in generated patches in generation order
            num_history = history.shape[1]
            if num_history > 0:
                generated_patches[:, :num_history, :] = history
            generated_patches[:, num_history, :] = predicted_patch
            # build permutation covering all patch positions
            all_indices = torch.arange(self.seq_len, device=mask.device).unsqueeze(0).expand(history.shape[0], -1)
            permutation = all_indices.clone()
            if num_history > 0:
                permutation[:, :num_history] = history_idx
            permutation[:, num_history] = flat_query_idx
            remaining_mask = torch.ones_like(permutation, dtype=torch.bool)
            if num_history > 0:
                remaining_mask.scatter_(1, history_idx, False)
            remaining_mask.scatter_(1, flat_query_idx.unsqueeze(1), False)
            remaining_count = self.seq_len - (num_history + 1)
            if remaining_count > 0:
                remaining_indices = all_indices[remaining_mask].view(history.shape[0], remaining_count)
                permutation[:, num_history + 1:] = remaining_indices
            # decode all patches to images
            generated_images = self.generator.scatter_to_canonical(
                generated_patches,
                permutation,
            )
            generated_images = self.generator.unpatchify(
                generated_images,
                self.generator.patch_size,
                self.image_size,
                self.image_size,
            )
            # decode if vae is used
            if self.vae is not None:
                with torch.no_grad():
                    generated_images = decode(self.vae, generated_images, output_range="unit")
            # predict numbers on generated images
            from src.mnist_sudoku_evaluation import MNISTSudokuEvaluation, get_classifier
            if not hasattr(self, "sudoku_evaluator"):
                classifier_path = "pretrained_models/classifiers/mnist_classifier.pth"
                self.sudoku_evaluator = MNISTSudokuEvaluation(
                    classifier_path,
                    device=self.device,
                )
            pred_digits = self.sudoku_evaluator.classify_digits(
                generated_images
            )  # B,9,9
            # mask to 9x9
            mask_grid = mask.view(mask.shape[0], 9, 9) # B,9,9
            valid, _, dist = self.sudoku_evaluator._sudoku_distance_and_mask(
                pred_digits-1,
                (1-mask_grid).to(torch.bool)
            )  # B,9,9
            valid_per_sample = valid.float() # (B,)
            # compute weight depending on given ratio
            intermediate_reward_weight = self.config.reward.accuracy / ((1-self.given_ratio) * self.seq_len)
            # intermediate_reward_weight = self.config.reward.accuracy
            reward = reward + valid_per_sample * intermediate_reward_weight
        # update history
        if self.config.teacher_forcing:
            history = torch.cat([history, target_patch.unsqueeze(1)], dim=1)
            # encode target patch to latent space
            target_latent_patch = self.generator.to_latent(target_patch.unsqueeze(1))
            history_latent = torch.cat([history_latent, target_latent_patch], dim=1)
        else: 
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
            # terminal reward: only accuracy bonus when enabled
            if self.config.reward.positive_accuracy_reward:
                valid_per_sample = valid.float()
                reward = reward + valid_per_sample * self.config.reward.positive_accuracy_reward

        next_state = {
            'history': history,
            'history_latent': history_latent,
            'history_idx': history_idx,
            'mask': mask,
            'gt_image': state['gt_image'],
            'gt': state['gt_image'],
            'gt_patches': state['gt_patches'],
            'condition': condition,
            'kv_cache': kv_cache,
        }

        self.mask = mask
        return next_state, reward, done, diffusion_loss
    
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
