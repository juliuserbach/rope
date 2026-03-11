import math
import torch
import torch.nn as nn
from torch.func import functional_call, grad as func_grad, jacfwd, jacrev, jvp as func_jvp, vmap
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

class MeanFlowLoss(FlowMatchLoss):
    """MeanFlow regression head with JVP-based target construction."""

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
        t_r_distribution: str = "logit-normal",
        ratio_r_not_equal_t: float = 1.0,
        condition_on: str = "t_delta",
        adaptive_loss_p: float = 0.0,
        adaptive_loss_c: float = 1e-3,
        guidance_enabled: bool = False,
        guidance_omega: float = 1.0,
        guidance_kappa: float = 0.0,
        guidance_uncond_prob: float = 0.1,
    ):
        super().__init__(
            target_channels=target_channels,
            z_channels=z_channels,
            depth=depth,
            width=width,
            num_sampling_steps=num_sampling_steps,
            grad_checkpointing=grad_checkpointing,
            logit_sampling=logit_sampling,
            logit_mean=logit_mean,
            logit_std=logit_std,
            predict_uncertainty=predict_uncertainty,
            uncertainty_logvar_min=uncertainty_logvar_min,
            uncertainty_logvar_max=uncertainty_logvar_max,
            output_space=output_space,
        )
        if self.output_space != "v":
            raise ValueError("MeanFlowLoss currently supports only output_space='v'.")
        cond_mode = str(condition_on).strip().lower()
        cond_mode_aliases = {
            "t_delta": "t_delta",
            "t-delta": "t_delta",
            "t,delta": "t_delta",
            "t_dt": "t_delta",
            "r_t": "r_t",
            "r-t": "r_t",
            "r,t": "r_t",
            "r_t_delta": "r_t_delta",
            "r_t_dt": "r_t_delta",
            "r,t,delta": "r_t_delta",
        }
        self.condition_on = cond_mode_aliases.get(cond_mode, cond_mode)
        if self.condition_on not in {"t_delta", "r_t", "r_t_delta"}:
            raise ValueError(
                "Unsupported meanflow conditioning mode "
                f"'{condition_on}'. Expected one of: t_delta, r_t, r_t_delta."
            )
        if self.condition_on == "t_delta":
            self._extra_cond_dims = 2
        elif self.condition_on == "r_t":
            self._extra_cond_dims = 2
        else:
            self._extra_cond_dims = 3

        self._base_z_channels = int(z_channels)
        out_channels = target_channels * (2 if self.predict_uncertainty else 1)
        # MeanFlow conditioning includes z plus explicit time features.
        self.net = SimpleMLPAdaLN(
            in_channels=target_channels,
            model_channels=width,
            out_channels=out_channels,
            z_channels=self._base_z_channels + self._extra_cond_dims,
            num_res_blocks=depth,
            grad_checkpointing=grad_checkpointing,
        )

        sampler_mode = str(t_r_distribution).strip().lower().replace("_", "-")
        sampler_mode_aliases = {
            "logit-normal": "logit-normal",
            "logitnorm": "logit-normal",
            "lognorm": "logit-normal",
            "uniform": "uniform",
        }
        self.t_r_distribution = sampler_mode_aliases.get(sampler_mode, sampler_mode)
        if self.t_r_distribution not in {"logit-normal", "uniform"}:
            raise ValueError(
                "Unsupported t_r_distribution "
                f"'{t_r_distribution}'. Expected one of: logit-normal, uniform."
            )
        self.ratio_r_not_equal_t = float(ratio_r_not_equal_t)
        if not 0.0 <= self.ratio_r_not_equal_t <= 1.0:
            raise ValueError("ratio_r_not_equal_t must be in [0, 1].")
        self.adaptive_loss_p = float(adaptive_loss_p)
        self.adaptive_loss_c = float(adaptive_loss_c)
        if self.adaptive_loss_p < 0.0:
            raise ValueError("adaptive_loss_p must be >= 0.")
        if self.adaptive_loss_c <= 0.0:
            raise ValueError("adaptive_loss_c must be > 0.")
        self.guidance_enabled = bool(guidance_enabled)
        self.guidance_omega = float(guidance_omega)
        self.guidance_kappa = float(guidance_kappa)
        self.guidance_uncond_prob = float(guidance_uncond_prob)
        if not 0.0 <= self.guidance_uncond_prob <= 1.0:
            raise ValueError("guidance_uncond_prob must be in [0, 1].")

    def _augment_condition(self, z, t, r):
        t_col = self._t_to_column(t).to(device=z.device, dtype=z.dtype)
        r_col = self._t_to_column(r).to(device=z.device, dtype=z.dtype)
        if self.condition_on == "t_delta":
            extra = torch.cat([t_col, t_col - r_col], dim=-1)
        elif self.condition_on == "r_t":
            extra = torch.cat([r_col, t_col], dim=-1)
        else:
            extra = torch.cat([r_col, t_col, t_col - r_col], dim=-1)
        if z.ndim != 2:
            raise ValueError(f"Expected z to have shape (B, D), got {tuple(z.shape)}.")
        if z.shape[0] != t_col.shape[0]:
            raise ValueError(
                "Batch size mismatch between z and timestep tensors in MeanFlow conditioning."
            )
        return torch.cat([z, extra], dim=-1)

    def _predict_u(self, x, t, r, z):
        model_out = self.net(x, t, self._augment_condition(z, t, r))
        return self._split_model_output(model_out)

    def _loss_from_delta(self, delta, logvar):
        sq_error = delta.pow(2)
        if logvar is None:
            per_dim_loss = sq_error
        else:
            per_dim_loss = 0.5 * (torch.exp(-logvar) * sq_error + logvar)
        loss = per_dim_loss.mean(dim=-1)
        if self.adaptive_loss_p > 0.0:
            with torch.no_grad():
                delta_norm_sq = sq_error.mean(dim=-1)
                w = 1.0 / (delta_norm_sq + self.adaptive_loss_c).pow(self.adaptive_loss_p)
            loss = loss * w
        return loss

    def _meanflow_loss_from_xt(self, x_t, t, r, z, drift):
        def fn(x_in, r_in, t_in):
            u_pred, _ = self._predict_u(x_in, t_in, r_in, z)
            return u_pred

        tangent = (drift, torch.zeros_like(r), torch.ones_like(t))
        u_pred, du_dt = func_jvp(fn, (x_t, r, t), tangent)
        _, logvar = self._predict_u(x_t, t, r, z)
        u_tgt = drift - (t - r) * du_dt
        delta = u_pred - u_tgt.detach()
        return self._loss_from_delta(delta, logvar)

    def _sample_t_r(self, batch_size, device):
        if self.t_r_distribution == "uniform":
            a = torch.rand(batch_size, 1, device=device)
            b = torch.rand(batch_size, 1, device=device)
        else:
            a = logit_sample(
                batch_size,
                mean=self.logit_mean,
                std=self.logit_std,
                device=device,
            ).unsqueeze(-1)
            b = logit_sample(
                batch_size,
                mean=self.logit_mean,
                std=self.logit_std,
                device=device,
            ).unsqueeze(-1)
        t = torch.maximum(a, b)
        r = torch.minimum(a, b)
        if self.ratio_r_not_equal_t < 1.0:
            keep_not_equal = (
                torch.rand(batch_size, 1, device=device) < self.ratio_r_not_equal_t
            )
            r = torch.where(keep_not_equal, r, t)
        return t, r

    def mean_flow_step(self, x, t, r, z):
        eps = torch.randn_like(x)
        x_t = t * eps + (1 - t) * x
        v_t = eps - x
        return self._meanflow_loss_from_xt(x_t, t, r, z, drift=v_t)

    def _prepare_t_r(self, target, z, deterministic):
        orig_batch = target.shape[0]
        if deterministic:
            t = torch.linspace(
                0.0, 1.0, self.num_sampling_steps + 2, device=target.device
            )[1:-1].unsqueeze(-1)
            t = t.repeat(1, target.shape[0]).view(-1, 1)
            r = t.clone()
            target = target.repeat(self.num_sampling_steps, 1).view(-1, target.shape[1])
            z = z.repeat(self.num_sampling_steps, 1).view(-1, z.shape[1])
        else:
            t, r = self._sample_t_r(target.shape[0], target.device)
        return target, z, t, r, orig_batch, deterministic

    def _reduce_loss(self, loss, loss_weight, reduction):
        if loss_weight is not None:
            loss_weight = loss_weight.reshape(-1)
            if loss_weight.shape[0] == loss.shape[0] * 2:
                half = loss_weight.shape[0] // 2
                w_first = loss_weight[:half]
                w_second = loss_weight[half:]
                loss_weight = 0.5 * (w_first + w_second)
            if loss_weight.shape[0] != loss.shape[0]:
                raise ValueError(
                    "loss_weight shape mismatch in MeanFlowLoss. "
                    f"Expected {loss.shape[0]} or {2 * loss.shape[0]} elements, "
                    f"got {loss_weight.shape[0]}."
                )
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

    def _forward_guidance_pair(self, target, z, loss_weight, deterministic=False, reduction="mean"):
        if not self.guidance_enabled:
            raise ValueError("guidance_pair=True requires guidance_enabled=True for MeanFlowLoss.")
        if target.shape[0] != z.shape[0]:
            raise ValueError("target and z must have matching batch size.")
        if target.shape[0] % 2 != 0:
            raise ValueError(
                "guidance_pair=True expects concatenated [cond;uncond] inputs with even batch size."
            )

        half = target.shape[0] // 2
        target_cond = target[:half]
        z_cond = z[:half]
        z_uncond = z[half:]

        target_cond, z_cond, t, r, orig_batch, was_deterministic = self._prepare_t_r(
            target_cond, z_cond, deterministic
        )
        if deterministic:
            z_uncond = z_uncond.repeat(self.num_sampling_steps, 1).view(-1, z_uncond.shape[1])

        eps = torch.randn_like(target_cond)
        x_t = t * eps + (1 - t) * target_cond
        v_t = eps - target_cond

        u_tt_cond, _ = self._predict_u(x_t, t, t, z_cond)
        u_tt_uncond, _ = self._predict_u(x_t, t, t, z_uncond)
        v_tilde = (
            self.guidance_omega * v_t
            + self.guidance_kappa * u_tt_cond
            + (1.0 - self.guidance_omega - self.guidance_kappa) * u_tt_uncond
        )

        cond_loss = self._meanflow_loss_from_xt(x_t, t, r, z_cond, drift=v_tilde)
        uncond_loss = self._meanflow_loss_from_xt(x_t, t, r, z_uncond, drift=v_t)
        if self.guidance_uncond_prob > 0.0:
            drop_mask = torch.rand(cond_loss.shape[0], device=cond_loss.device) < self.guidance_uncond_prob
            loss = torch.where(drop_mask, uncond_loss, cond_loss)
        else:
            loss = cond_loss

        if was_deterministic:
            loss = loss.view(self.num_sampling_steps, orig_batch).mean(dim=0)
        return self._reduce_loss(loss, loss_weight, reduction)

    def forward(
        self,
        target,
        z,
        loss_weight,
        deterministic=False,
        reduction: str = "mean",
        guidance_pair: bool = False,
    ):
        if guidance_pair:
            return self._forward_guidance_pair(
                target=target,
                z=z,
                loss_weight=loss_weight,
                deterministic=deterministic,
                reduction=reduction,
            )

        target, z, t, r, orig_batch, was_deterministic = self._prepare_t_r(
            target, z, deterministic
        )

        loss = self.mean_flow_step(target, t, r, z)
        if was_deterministic:
            loss = loss.view(self.num_sampling_steps, orig_batch).mean(dim=0)
        return self._reduce_loss(loss, loss_weight, reduction)

    def sample(self, z, cfg=1.0):
        device = z.device
        if self.guidance_enabled and cfg != 1.0:
            raise ValueError(
                "MeanFlow guidance-enabled heads should sample with cfg=1.0. "
                "Guidance is already baked into the trained field."
            )
        if cfg != 1.0:
            half = max(z.shape[0] // 2, 1)
            x = torch.randn(half, self.in_channels, device=device)
            x = torch.cat([x, x], dim=0)
            sample_fn = self.net.forward_with_cfg
        else:
            x = torch.randn(z.shape[0], self.in_channels, device=device)
            sample_fn = self.net.forward

        t_schedule = torch.linspace(1.0, 0.0, self.num_sampling_steps + 1, device=device)
        for i in range(self.num_sampling_steps):
            t_cur = t_schedule[i]
            t_next = t_schedule[i + 1]
            t_batch = t_cur.expand(x.shape[0])
            r_batch = t_next.expand(x.shape[0])
            cond = self._augment_condition(z, t_batch, r_batch)
            with torch.no_grad():
                if cfg != 1.0:
                    model_out = sample_fn(x, t_batch, c=cond, cfg_scale=cfg)
                else:
                    model_out = sample_fn(x, t_batch, c=cond)
                u_pred, _ = self._split_model_output(model_out)
                dt = t_next - t_cur
                x = x + dt * u_pred
        return x

    def sample_with_log_prob(self, *args, **kwargs):
        raise NotImplementedError("sample_with_log_prob is not implemented for MeanFlowLoss.")

    def log_prob(self, *args, **kwargs):
        raise NotImplementedError("log_prob is not implemented for MeanFlowLoss.")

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
