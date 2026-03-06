import math
import torch
import torch.nn as nn
from torch.func import functional_call, grad as func_grad, jacfwd, jacrev, vmap
from torch.utils.checkpoint import checkpoint


def logit_sample(size, mean, std, device):
    """ Sample from a standard Logit-Normal """
    u = mean + torch.randn(size, device=device) * std
    t = torch.sigmoid(u)
    return t

class FlowMatchLoss(nn.Module):
    """ Flow Matching Loss """
    def __init__(
        self,
        target_channels,
        z_channels,
        depth,
        width,
        num_sampling_steps,
        grad_checkpointing=False,
        logit_sampling: bool = False,
        logit_mean: float = 0.0,
        logit_std: float = 1.0,
        predict_uncertainty: bool = False,
        uncertainty_logvar_min: float = -7.0,
        uncertainty_logvar_max: float = 7.0,
        output_space: str = "v",
    ):
        super(FlowMatchLoss, self).__init__()
        self.in_channels = target_channels
        self.predict_uncertainty = bool(predict_uncertainty)
        self.uncertainty_logvar_min = float(uncertainty_logvar_min)
        self.uncertainty_logvar_max = float(uncertainty_logvar_max)
        raw_output_space = str(output_space).strip().lower()
        output_space_aliases = {
            "v": "v",
            "velocity": "v",
            "x": "x",
            "eps": "eps",
            "epsilon": "eps",
            "noise": "eps",
        }
        self.output_space = output_space_aliases.get(raw_output_space, raw_output_space)
        if self.output_space not in {"v", "x", "eps"}:
            raise ValueError(
                f"Unsupported output_space '{output_space}'. Expected one of: v, x, eps."
            )
        # Used only when output_space="x" to avoid singular conversion at t=0.
        self._x_to_v_t_min = 1e-4
        # Used only when output_space="eps" to avoid singular conversion at t=1.
        self._eps_to_v_one_minus_t_min = 1e-4
        if self.uncertainty_logvar_min > self.uncertainty_logvar_max:
            raise ValueError("uncertainty_logvar_min must be <= uncertainty_logvar_max.")
        out_channels = target_channels * (2 if self.predict_uncertainty else 1)
        self.net = SimpleMLPAdaLN(
            in_channels=target_channels,
            model_channels=width,
            out_channels=out_channels,
            z_channels=z_channels,
            num_res_blocks=depth,
            grad_checkpointing=grad_checkpointing
        )
        self.num_sampling_steps = num_sampling_steps
        self.logit_sampling = bool(logit_sampling)
        self.logit_mean = float(logit_mean)
        self.logit_std = float(logit_std)
        if self.logit_std <= 0.0:
            raise ValueError("logit_std must be > 0.")
        self._compiled_sample_with_log_prob = {}
        self._compiled_log_prob = {}

    def _split_model_output(self, model_out):
        if not self.predict_uncertainty:
            return model_out, None
        primary, logvar = model_out.chunk(2, dim=-1)
        logvar = logvar.clamp(self.uncertainty_logvar_min, self.uncertainty_logvar_max)
        return primary, logvar

    @staticmethod
    def _t_to_column(t):
        if t.ndim == 0:
            return t.reshape(1, 1)
        if t.ndim == 1:
            return t.unsqueeze(-1)
        if t.ndim == 2 and t.shape[1] == 1:
            return t
        raise ValueError(f"Expected t to have shape (B,) or (B, 1), got {tuple(t.shape)}.")

    def _to_velocity(self, prediction, x_t, t):
        if self.output_space == "v":
            return prediction
        t_col = self._t_to_column(t).to(device=prediction.device, dtype=prediction.dtype)
        if t_col.shape[0] != prediction.shape[0]:
            raise ValueError(
                "Time tensor batch dimension does not match prediction batch dimension."
            )
        if self.output_space == "x":
            safe_t = t_col.clamp_min(self._x_to_v_t_min)
            return (x_t - prediction) / safe_t
        safe_one_minus_t = (1.0 - t_col).clamp_min(self._eps_to_v_one_minus_t_min)
        return (prediction - x_t) / safe_one_minus_t

    def _predict_velocity(self, x, t, z):
        model_out = self.net(x, t, z)
        prediction, _ = self._split_model_output(model_out)
        return self._to_velocity(prediction, x, t)
    
    def flow_step(self, x, t, z):
        # noise the input x
        eps = torch.randn_like(x)
        xt = t * eps + (1 - t) * x  # x_t
        model_out = self.net(xt, t, z)
        # compute flow matching loss
        # conditional velocity
        u = eps - x
        prediction, logvar = self._split_model_output(model_out)
        velocity = self._to_velocity(prediction, xt, t)
        sq_error = (velocity - u) ** 2
        if logvar is None:
            loss = sq_error
        else:
            loss = 0.5 * (torch.exp(-logvar) * sq_error + logvar)
        return loss.mean(dim=-1)  # mean over channels
    
    def forward(self, target, z, loss_weight, deterministic=False, reduction: str = "mean"):
        """
        In case a loss_weight is provided it is used to weight the loss per element.
        """
        orig_batch = target.shape[0]
        # sample t
        if deterministic:
            # repeat along batch dimension self.num_sampling_steps times
            t = torch.linspace(0.0, 1.0, self.num_sampling_steps+2, device=target.device)[1:-1]  # exclude 0 and 1
            t = t.unsqueeze(1).repeat(1, target.shape[0]).view(-1, 1)
            target = target.repeat(self.num_sampling_steps, 1).view(-1, target.shape[1])
            z = z.repeat(self.num_sampling_steps, 1).view(-1, z.shape[1])
        else:
            if self.logit_sampling:
                t = logit_sample(
                    target.shape[0],
                    mean=self.logit_mean,
                    std=self.logit_std,
                    device=target.device,
                ).unsqueeze(-1)
            else:
                t = torch.rand(target.shape[0], 1, device=target.device)
        loss = self.flow_step(target, t, z)
        if deterministic:
            loss = loss.view(self.num_sampling_steps, orig_batch).mean(dim=0)
        if loss_weight is not None:
            loss = loss * loss_weight
            if reduction == "mean":
                return loss.sum() / loss_weight.sum().clamp_min(1.0)
            if reduction == "none":
                return loss
            raise ValueError(f"Unsupported reduction: {reduction}")
        if reduction == "mean":
            return loss.mean()
        if reduction == "none":
            return loss
        raise ValueError(f"Unsupported reduction: {reduction}")

    def sample(self, z, cfg=1.0):
        device = z.device
        if cfg != 1.0:
            half = max(z.shape[0] // 2, 1)
            noise = torch.randn(half, self.in_channels, device=device)
            noise = torch.cat([noise, noise], dim=0)
            model_kwargs = dict(c=z, cfg_scale=cfg)
            sample_fn = self.net.forward_with_cfg
        else:
            noise = torch.randn(z.shape[0], self.in_channels, device=device)
            model_kwargs = dict(c=z)
            sample_fn = self.net.forward

        x = noise
        # init timesteps
        t = torch.linspace(1.0, 0.0, self.num_sampling_steps + 1, device=device)
        for i in range(self.num_sampling_steps):
            t_cur, t_next = t[i], t[i+1]
            t_batch = t_cur * torch.ones(x.shape[0], device=x.device)
            with torch.no_grad():
                model_out = sample_fn(x, t_batch, **model_kwargs)
                prediction, _ = self._split_model_output(model_out)
                velocity = self._to_velocity(prediction, x, t_batch)
                # Euler step
                x = x + (t_next - t_cur) * velocity
        return x

    def _exact_divergence(self, x, t, z, use_jacfwd: bool = True):
        """
        Compute exact divergence Tr(dv/dx) for each sample in the batch.
        """
        def single_vf(x_single, t_single, z_single):
            x_single = x_single.unsqueeze(0)
            t_single = t_single.view(1)
            z_single = z_single.unsqueeze(0)
            return self._predict_velocity(x_single, t_single, z_single).squeeze(0)

        jac_fn = jacfwd if use_jacfwd else jacrev
        jac = vmap(jac_fn(single_vf), in_dims=(0, 0, 0))(x, t, z)
        return jac.diagonal(dim1=-2, dim2=-1).sum(-1)

    def _hutchinson_divergence(self, x, t, z, num_samples: int = 1, noise_type: str = "rademacher"):
        """
        Compute divergence approximation using Hutchinson's trace estimator.

        Uses the identity: Tr(J) = E[v^T J v] where v ~ N(0, I) or Rademacher
        This allows computing div(f) = Tr(df/dx) without forming the full Jacobian.

        Args:
            x: Input tensor [batch_size, channels]
            t: Time tensor [batch_size]
            z: Conditioning tensor [batch_size, z_channels]
            num_samples: Number of random samples for Hutchinson estimator
            noise_type: Type of noise to use ("gaussian" or "rademacher")

        Returns:
            divergence: Approximated divergence [batch_size]
        """
        if noise_type == "rademacher":
            # Rademacher: uniform {-1, +1}
            v = torch.randint(
                0, 2, (num_samples, *x.shape), device=x.device, dtype=x.dtype
            ) * 2 - 1
        elif noise_type == "gaussian":
            # Gaussian: N(0, I)
            v = torch.randn((num_samples, *x.shape), device=x.device, dtype=x.dtype)
        else:
            raise ValueError(f"Unknown noise_type: {noise_type}. Use 'gaussian' or 'rademacher'.")

        x = x.detach()
        t = t.detach()
        z = z.detach()

        params = dict(self.net.named_parameters())
        buffers = dict(self.net.named_buffers())
        params_and_buffers = {**params, **buffers}

        def net_fn(x_in, t_in, z_in):
            model_out = functional_call(self.net, params_and_buffers, (x_in, t_in, z_in))
            prediction, _ = self._split_model_output(model_out)
            velocity = self._to_velocity(prediction, x_in, t_in)
            return velocity

        def v_dot_velocity(x_in, t_in, z_in, v_in):
            return (v_in * net_fn(x_in, t_in, z_in)).sum()

        vjp_fn = func_grad(v_dot_velocity, argnums=0)
        vjp = vmap(vjp_fn, in_dims=(None, None, None, 0))(x, t, z, v)
        div_estimate = (v * vjp).sum(dim=-1)
        return div_estimate.mean(dim=0)

    def sample_with_log_prob(self, z, cfg: float = 1.0, use_jacfwd: bool = True,
                            divergence_method: str = "exact", hutchinson_noise_type: str = "rademacher",
                            hutchinson_samples: int = 1, noise: torch.Tensor | None = None):
        """
        Sample from the flow and compute log p(x|z) via divergence computation.

        Args:
            z: Conditioning tensor
            cfg: Classifier-free guidance scale (only 1.0 supported for log_prob)
            use_jacfwd: If True, use jacfwd for exact divergence, else jacrev
            divergence_method: "exact" for full Jacobian trace, "hutchinson" for stochastic estimator
            hutchinson_noise_type: "rademacher" or "gaussian" (only used if divergence_method="hutchinson")
            hutchinson_samples: Number of samples for Hutchinson estimator (only used if divergence_method="hutchinson")
            noise: Optional initial noise tensor matching (B, in_channels) for shared randomness.
        """
        if cfg != 1.0:
            raise ValueError("Exact log_prob only supported for cfg=1.0.")
        device = z.device
        if noise is None:
            x = torch.randn(z.shape[0], self.in_channels, device=device)
        else:
            if noise.shape != (z.shape[0], self.in_channels):
                raise ValueError("noise must have shape (B, in_channels).")
            x = noise.to(device=device)
        log2pi = math.log(2.0 * math.pi)
        logp = -0.5 * (x.pow(2).sum(dim=-1) + self.in_channels * log2pi)
        t = torch.linspace(1.0, 0.0, self.num_sampling_steps + 1, device=device)
        for i in range(self.num_sampling_steps):
            t_cur, t_next = t[i], t[i + 1]
            t_batch = t_cur.expand(x.shape[0])
            with torch.enable_grad():
                if divergence_method == "exact":
                    trace = self._exact_divergence(x, t_batch, z, use_jacfwd=use_jacfwd)
                elif divergence_method == "hutchinson":
                    trace = self._hutchinson_divergence(x, t_batch, z,
                                                       num_samples=hutchinson_samples,
                                                       noise_type=hutchinson_noise_type)
                else:
                    raise ValueError(f"Unknown divergence_method: {divergence_method}. Use 'exact' or 'hutchinson'.")
            with torch.no_grad():
                model_out = self._predict_velocity(x, t_batch, z)
            dt = t_next - t_cur
            logp = logp + dt * (-trace)
            x = x + dt * model_out
        return x, logp

    def sample_with_log_prob_compiled(
        self,
        z,
        cfg: float = 1.0,
        use_jacfwd: bool = True,
        divergence_method: str = "exact",
        hutchinson_noise_type: str = "rademacher",
        hutchinson_samples: int = 1,
        noise: torch.Tensor | None = None,
        *,
        compile_mode: str = "reduce-overhead",
        fullgraph: bool = False,
    ):
        """
        Compile a specialization of sample_with_log_prob for fixed divergence settings.
        Caches compiled variants keyed by (settings, noise_is_none, compile options).
        """
        # torch.compile is currently incompatible with functorch forward-mode AD
        # in this path (exact divergence + jacfwd), especially through LayerNorm.
        # Fallback to eager execution to avoid runtime failures.
        if divergence_method == "exact" and use_jacfwd:
            return self.sample_with_log_prob(
                z=z,
                cfg=cfg,
                use_jacfwd=use_jacfwd,
                divergence_method=divergence_method,
                hutchinson_noise_type=hutchinson_noise_type,
                hutchinson_samples=hutchinson_samples,
                noise=noise,
            )

        noise_is_none = noise is None
        key = (
            cfg,
            use_jacfwd,
            divergence_method,
            hutchinson_noise_type,
            int(hutchinson_samples),
            noise_is_none,
            compile_mode,
            bool(fullgraph),
        )
        compiled = self._compiled_sample_with_log_prob.get(key)
        if compiled is None:
            if not hasattr(torch, "compile"):
                compiled = None
            else:
                if noise_is_none:
                    def compiled(z_in):
                        return self.sample_with_log_prob(
                            z=z_in,
                            cfg=cfg,
                            use_jacfwd=use_jacfwd,
                            divergence_method=divergence_method,
                            hutchinson_noise_type=hutchinson_noise_type,
                            hutchinson_samples=hutchinson_samples,
                            noise=None,
                        )
                else:
                    def compiled(z_in, noise_in):
                        return self.sample_with_log_prob(
                            z=z_in,
                            cfg=cfg,
                            use_jacfwd=use_jacfwd,
                            divergence_method=divergence_method,
                            hutchinson_noise_type=hutchinson_noise_type,
                            hutchinson_samples=hutchinson_samples,
                            noise=noise_in,
                        )
                try:
                    compiled = torch.compile(compiled, mode=compile_mode, fullgraph=fullgraph)
                except Exception:
                    # Fallback to eager if compilation fails.
                    pass
            self._compiled_sample_with_log_prob[key] = compiled
        if compiled is None:
            return self.sample_with_log_prob(
                z=z,
                cfg=cfg,
                use_jacfwd=use_jacfwd,
                divergence_method=divergence_method,
                hutchinson_noise_type=hutchinson_noise_type,
                hutchinson_samples=hutchinson_samples,
                noise=noise,
            )
        if noise_is_none:
            return compiled(z)
        return compiled(z, noise)

    def log_prob(self, x, z, use_jacfwd: bool = True,
                 divergence_method: str = "exact", hutchinson_noise_type: str = "rademacher",
                 hutchinson_samples: int = 1):
        """
        Compute log p(x|z) for a given x at t=0 by integrating the flow to t=1.
        """
        device = z.device
        x = x.to(device=device).clone()
        t = torch.linspace(0.0, 1.0, self.num_sampling_steps + 1, device=device)
        logp_correction = torch.zeros(x.shape[0], device=device, dtype=x.dtype)
        for i in range(self.num_sampling_steps):
            t_cur, t_next = t[i], t[i + 1]
            t_batch = t_cur.expand(x.shape[0])
            with torch.enable_grad():
                if divergence_method == "exact":
                    trace = self._exact_divergence(x, t_batch, z, use_jacfwd=use_jacfwd)
                elif divergence_method == "hutchinson":
                    trace = self._hutchinson_divergence(x, t_batch, z,
                                                        num_samples=hutchinson_samples,
                                                        noise_type=hutchinson_noise_type)
                else:
                    raise ValueError(f"Unknown divergence_method: {divergence_method}. Use 'exact' or 'hutchinson'.")
            dt = t_next - t_cur
            logp_correction = logp_correction + dt * trace
            with torch.no_grad():
                model_out = self._predict_velocity(x, t_batch, z)
                x = x + dt * model_out
        log2pi = math.log(2.0 * math.pi)
        logp_noise = -0.5 * (x.pow(2).sum(dim=-1) + self.in_channels * log2pi)
        return logp_noise + logp_correction

    def log_prob_compiled(
        self,
        x,
        z,
        use_jacfwd: bool = True,
        divergence_method: str = "exact",
        hutchinson_noise_type: str = "rademacher",
        hutchinson_samples: int = 1,
        *,
        compile_mode: str = "reduce-overhead",
        fullgraph: bool = False,
    ):
        """
        Compile a specialization of log_prob for fixed divergence settings.
        Caches compiled variants keyed by (settings, compile options).
        """
        # Same compile limitation as sample_with_log_prob_compiled:
        # exact divergence with jacfwd must run in eager mode.
        if divergence_method == "exact" and use_jacfwd:
            return self.log_prob(
                x=x,
                z=z,
                use_jacfwd=use_jacfwd,
                divergence_method=divergence_method,
                hutchinson_noise_type=hutchinson_noise_type,
                hutchinson_samples=hutchinson_samples,
            )

        key = (
            use_jacfwd,
            divergence_method,
            hutchinson_noise_type,
            int(hutchinson_samples),
            compile_mode,
            bool(fullgraph),
        )
        compiled = self._compiled_log_prob.get(key)
        if compiled is None:
            if not hasattr(torch, "compile"):
                compiled = None
            else:
                def compiled(x_in, z_in):
                    return self.log_prob(
                        x=x_in,
                        z=z_in,
                        use_jacfwd=use_jacfwd,
                        divergence_method=divergence_method,
                        hutchinson_noise_type=hutchinson_noise_type,
                        hutchinson_samples=hutchinson_samples,
                    )
                try:
                    compiled = torch.compile(compiled, mode=compile_mode, fullgraph=fullgraph)
                except Exception:
                    # Fallback to eager if compilation fails.
                    pass
            self._compiled_log_prob[key] = compiled
        if compiled is None:
            return self.log_prob(
                x=x,
                z=z,
                use_jacfwd=use_jacfwd,
                divergence_method=divergence_method,
                hutchinson_noise_type=hutchinson_noise_type,
                hutchinson_samples=hutchinson_samples,
            )
        return compiled(x, z)
    
def modulate(x, shift, scale):
    return x * (1 + scale) + shift

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb
    
class ResBlock(nn.Module):
    """
    A residual block that can optionally change the number of channels.
    :param channels: the number of input channels.
    """

    def __init__(
        self,
        channels
    ):
        super().__init__()
        self.channels = channels

        self.in_ln = nn.LayerNorm(channels, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels, bias=True),
            nn.SiLU(),
            nn.Linear(channels, channels, bias=True),
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(channels, 3 * channels, bias=True)
        )

    def forward(self, x, y):
        shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(y).chunk(3, dim=-1)
        h = modulate(self.in_ln(x), shift_mlp, scale_mlp)
        h = self.mlp(h)
        return x + gate_mlp * h


class FinalLayer(nn.Module):
    """
    The final layer adopted from DiT.
    """
    def __init__(self, model_channels, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(model_channels, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(model_channels, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(model_channels, 2 * model_channels, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x
    

class SimpleMLPAdaLN(nn.Module):
    """
    The MLP for Diffusion Loss.
    :param in_channels: channels in the input Tensor.
    :param model_channels: base channel count for the model.
    :param out_channels: channels in the output Tensor.
    :param z_channels: channels in the condition.
    :param num_res_blocks: number of residual blocks per downsample.
    """

    def __init__(
        self,
        in_channels,
        model_channels,
        out_channels,
        z_channels,
        num_res_blocks,
        grad_checkpointing=False
    ):
        super().__init__()

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.grad_checkpointing = grad_checkpointing

        self.time_embed = TimestepEmbedder(model_channels)
        self.cond_embed = nn.Linear(z_channels, model_channels)

        self.input_proj = nn.Linear(in_channels, model_channels)

        res_blocks = []
        for i in range(num_res_blocks):
            res_blocks.append(ResBlock(
                model_channels,
            ))

        self.res_blocks = nn.ModuleList(res_blocks)
        self.final_layer = FinalLayer(model_channels, out_channels)

        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize timestep embedding MLP
        nn.init.normal_(self.time_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embed.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers
        for block in self.res_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, x, t, c):
        """
        Apply the model to an input batch.
        :param x: an [N x C] Tensor of inputs.
        :param t: a 1-D batch of timesteps.
        :param c: conditioning from AR transformer.
        :return: an [N x C] Tensor of outputs.
        """
        x = self.input_proj(x)
        if t.ndim == 2 and t.shape[1] == 1:
            t = t.squeeze(-1)
        t = self.time_embed(t)
        c = self.cond_embed(c)

        y = t + c

        if self.grad_checkpointing and not torch.jit.is_scripting():
            for block in self.res_blocks:
                x = checkpoint(block, x, y)
        else:
            for block in self.res_blocks:
                x = block(x, y)

        return self.final_layer(x, y)

    def forward_with_cfg(self, x, t, c, cfg_scale):
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, c)
        eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)
