import copy
import torch


class EMA:
    """
    Simple EMA wrapper that keeps a shadow copy of a model's weights.

    Notes:
    - The previous implementation attempted to re-instantiate the model via
      `model.__class__(**model._init_kwargs)`, which is brittle because
      user models may not expose `_init_kwargs`. Instead we deepcopy the
      provided model instance to create an EMA copy.
    - Pass a device to move the EMA model to (e.g. the training device).
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999, device=None):
        # Deepcopy the provided model to create an independent EMA model.
        # deepcopy preserves the module structure without requiring a
        # constructor signature from the user's model class.
        self.ema_model = copy.deepcopy(model)
        target_device = device or next(model.parameters()).device
        self.ema_model.to(target_device)
        self.decay = float(decay)
        self.num_updates = 0

        # Disable gradient computation for EMA model
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        # backup storage for swap/restore when temporarily applying EMA weights
        self._backup: dict | None = None

    def update(self, model: torch.nn.Module) -> None:
        """Update EMA weights from `model` in-place.

        `model` should be the current training model (unwrapped from DDP if
        necessary). We iterate over named parameters so that keys align.
        """
        self.num_updates += 1
        # Use a simple bias-corrected decay schedule as before.
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        with torch.no_grad():
            ema_params = dict(self.ema_model.named_parameters())
            model_params = dict(model.named_parameters())
            for name, ema_p in ema_params.items():
                model_p = model_params.get(name)
                if model_p is None:
                    # Skip parameters not present in the source model.
                    continue
                ema_p.mul_(decay).add_(model_p, alpha=1.0 - decay)

    def state_dict(self) -> dict:
        """Return a serializable state for the EMA wrapper.

        The returned dict contains the EMA model parameters under 'model'
        and metadata (`decay`, `num_updates`) to support exact restoration.
        For backward compatibility, callers expecting only a raw state_dict
        for the model can extract the 'model' field.
        """
        return {
            "model": self.ema_model.state_dict(),
            "decay": float(self.decay),
            "num_updates": int(self.num_updates),
        }

    def load_state_dict(self, state_dict) -> None:
        """Load state produced by `state_dict()` or a raw model state dict.

        Accepts either the new wrapper dict (with 'model' key) or a raw
        state-dict mapping for the underlying model for backward compatibility.
        """
        if state_dict is None:
            return

        # New-format: wrapper dict with metadata
        if isinstance(state_dict, dict) and "model" in state_dict:
            self.ema_model.load_state_dict(state_dict["model"])
            self.decay = float(state_dict.get("decay", self.decay))
            self.num_updates = int(state_dict.get("num_updates", self.num_updates))
        else:
            # Old-format: assume it's directly a model state dict
            self.ema_model.load_state_dict(state_dict)

    def to(self, device):
        self.ema_model.to(device)

    def eval(self):
        self.ema_model.eval()

    # Convenience helpers for evaluation using EMA weights
    def store(self, model: torch.nn.Module) -> None:
        """Store a copy of `model`'s current state for later restoration."""
        # Clone tensors to avoid aliasing; keep them on the same device/dtype
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def copy_to(self, model: torch.nn.Module) -> None:
        """Copy EMA weights into `model` in-place.

        This does not modify the EMA copy; use `store()` before calling this
        if you plan to restore the original weights later.
        """
        model.load_state_dict(self.ema_model.state_dict(), strict=False)

    def restore(self, model: torch.nn.Module) -> None:
        """Restore previously stored model weights into `model`.

        Raises a RuntimeError if no backup is available.
        """
        if self._backup is None:
            raise RuntimeError("No stored parameters to restore. Call store() before restore().")
        model.load_state_dict(self._backup, strict=False)
        self._backup = None

    def apply_to(self, model: torch.nn.Module) -> None:
        """Convenience: store model weights and copy EMA weights into it."""
        self.store(model)
        self.copy_to(model)

    def swap_parameters(self, model: torch.nn.Module) -> None:
        """Swap parameters between `model` and the EMA model in-place.

        This performs an in-place swap of parameter tensors (where possible) so
        that the model receives EMA weights and the EMA copy receives the
        original model weights. This avoids extra allocations but relies on
        parameter key alignment.
        """
        with torch.no_grad():
            ema_sd = self.ema_model.state_dict()
            model_sd = model.state_dict()
            for k in ema_sd.keys():
                if k in model_sd:
                    # swap contents
                    tmp = ema_sd[k].detach().clone()
                    ema_sd[k].copy_(model_sd[k])
                    model_sd[k].copy_(tmp)