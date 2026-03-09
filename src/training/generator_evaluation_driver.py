"""Generator evaluation driver with explicit phase hooks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import torch
import torch.distributed as dist

from .distributed import barrier_if_distributed


@dataclass(frozen=True)
class GeneratorEvaluationPlan:
    should_eval: bool
    should_log_images: bool
    should_log_vae_images: bool
    phase_uses_generator: bool
    phase_trains_vae: bool


@dataclass(frozen=True)
class GeneratorEvaluationInputs:
    model: Optional[torch.nn.Module]
    ema_model: Any
    vae: Optional[torch.nn.Module]
    vae_ema_model: Any
    val_loader: Any
    vae_eval_loader: Any
    data_cfg: Any
    log_eval_given_numbers_cfg: Any
    device: torch.device
    samples_dir: Path
    wandb_run: Any
    amp_context: Any
    num_patches: int
    dim_patch: int
    patch_size: int
    img_size: int
    num_classes: int
    latent_mode: bool
    online_encoding: bool
    online_encoding_use_mode: bool
    vae_scale_factor: float
    num_eval_images: int
    num_fid_eval_images: int
    eval_batch_size: int
    num_vae_eval_images: int
    num_rfid_eval_images: int
    eval_metrics: Dict[str, Any]
    generator_eval_enabled: bool
    vae_eval_enabled: bool
    fid_reference_path: Optional[str]
    fid_tmp_dir: Optional[str]
    fid_cache_root: Optional[str]
    fid_real_cache_name: Optional[str]
    fid_samples_find_deep: bool
    fid_distributed: bool
    log_attention_heatmaps: bool
    save_eval_samples_to_disk: bool
    sudoku_evaluator: Any
    distributed: bool
    is_main_process: bool
    scheduler: Any
    scheduler_interval: str
    scheduler_monitor: Optional[str]
    vae_eval_lpips_model: Optional[torch.nn.Module]
    run_diag_stage: Callable[..., Any]


class GeneratorEvaluationDriver:
    """Runs generator evaluation through explicit pre/metric/artifact/post phases."""

    def __init__(self, inputs: GeneratorEvaluationInputs) -> None:
        self._inputs = inputs

    def _resolve_given_numbers(self) -> tuple[Any, Any]:
        from src.patch_utils import resolve_log_eval_given_numbers, resolve_sudoku_given_numbers

        given_sudoku_numbers = resolve_sudoku_given_numbers(self._inputs.data_cfg)
        given_for_samples = resolve_log_eval_given_numbers(
            self._inputs.log_eval_given_numbers_cfg
        )
        if given_for_samples is None:
            given_for_samples = resolve_log_eval_given_numbers(given_sudoku_numbers)
        return given_sudoku_numbers, given_for_samples

    def _maybe_build_eval_batch(self) -> Any:
        if self._inputs.val_loader is None:
            return None
        try:
            batch = next(iter(self._inputs.val_loader))
            if self._inputs.online_encoding and self._inputs.latent_mode:
                from src.evaluation.generator_eval import _encode_for_generator

                images, labels = batch
                model_dtype = (
                    next(self._inputs.model.parameters()).dtype
                    if self._inputs.model is not None
                    else images.dtype
                )
                images = images.to(
                    device=self._inputs.device,
                    dtype=model_dtype,
                )
                with torch.no_grad():
                    images = _encode_for_generator(
                        self._inputs.vae,
                        images,
                        vae_scale_factor=self._inputs.vae_scale_factor,
                        use_mode=self._inputs.online_encoding_use_mode,
                    )
                batch = (images, labels)
            return batch
        except Exception:
            return None

    def run(
        self,
        *,
        global_step: int,
        plan: GeneratorEvaluationPlan,
        images: torch.Tensor,
        reconstructions: Optional[torch.Tensor],
    ) -> None:
        inp = self._inputs
        logged_images_this_step = False

        if (
            plan.should_log_vae_images
            and inp.is_main_process
            and plan.phase_trains_vae
            and reconstructions is not None
        ):
            from src.evaluation.generator_eval import log_vae_reconstructions

            inp.run_diag_stage(
                global_step,
                "log_vae_reconstructions",
                lambda: log_vae_reconstructions(
                    global_step=global_step,
                    originals=images,
                    reconstructions=reconstructions,
                    save_dir=inp.samples_dir,
                    num_images=inp.num_eval_images,
                    wandb_run=inp.wandb_run,
                    save_to_disk=inp.save_eval_samples_to_disk,
                ),
                force=True,
            )

        if plan.should_eval:
            local_val_loss: Optional[float] = None

            if plan.phase_uses_generator and inp.generator_eval_enabled:
                if inp.model is None:
                    raise RuntimeError("Generator eval requested, but model is not initialized.")
                from .ema_helpers import select_model_for_eval
                from src.evaluation.generator_eval import evaluate, log_eval_samples

                logged_images_this_step = True
                ema_eval_model = select_model_for_eval(inp.model, inp.ema_model)
                given_sudoku_numbers, given_for_samples = self._resolve_given_numbers()

                metrics = inp.run_diag_stage(
                    global_step,
                    "evaluate_generator_metrics",
                    lambda: evaluate(
                        ema_eval_model,
                        inp.val_loader,
                        inp.device,
                        num_images=inp.num_fid_eval_images,
                        vae=inp.vae,
                        real_dataset_path=inp.fid_reference_path,
                        metrics=inp.eval_metrics,
                        img_height=inp.img_size,
                        img_width=inp.img_size,
                        batch_size=inp.eval_batch_size,
                        online_encoding=inp.online_encoding,
                        online_encoding_use_mode=inp.online_encoding_use_mode,
                        vae_scale_factor=inp.vae_scale_factor,
                        fid_tmp_dir=inp.fid_tmp_dir,
                        fid_cache_root=inp.fid_cache_root,
                        fid_real_cache_name=inp.fid_real_cache_name,
                        fid_samples_find_deep=inp.fid_samples_find_deep,
                        fid_distributed=inp.fid_distributed,
                        given_sudoku_numbers=given_sudoku_numbers,
                    ),
                    force=True,
                )
                fid = metrics.get("fid", None)
                inception_score_mean = metrics.get("inception_score_mean", None)
                inception_score_std = metrics.get("inception_score_std", None)
                accuracy = metrics.get("accuracy", None)
                if inp.is_main_process:
                    if fid is not None:
                        print(f"[Eval] Step {global_step}: FID = {fid:.6f}")
                    if inception_score_mean is not None:
                        print(
                            f"[Eval] Step {global_step}: Inception Score = "
                            f"{inception_score_mean:.6f} ± {inception_score_std:.6f}"
                        )
                    if accuracy is not None:
                        for difficulty, acc_value in accuracy.items():
                            print(
                                f"[Eval] Step {global_step}: Sudoku Accuracy "
                                f"({difficulty}) = {acc_value:.6f}"
                            )
                    if inp.wandb_run is not None:
                        if fid is not None:
                            inp.run_diag_stage(
                                global_step,
                                "wandb_log_eval_fid",
                                lambda: inp.wandb_run.log(
                                    {"eval/FID": fid}, step=global_step
                                ),
                            )
                        if inception_score_mean is not None:
                            inp.run_diag_stage(
                                global_step,
                                "wandb_log_eval_inception",
                                lambda: inp.wandb_run.log(
                                    {
                                        "eval/Inception_Score": inception_score_mean,
                                        "eval/Inception_Score_Std": inception_score_std,
                                    },
                                    step=global_step,
                                ),
                            )
                        if accuracy is not None:
                            for difficulty, acc_value in accuracy.items():
                                inp.run_diag_stage(
                                    global_step,
                                    f"wandb_log_eval_accuracy_{difficulty}",
                                    lambda difficulty=difficulty, acc_value=acc_value: inp.wandb_run.log(
                                        {f"eval/Accuracy_{difficulty}": acc_value},
                                        step=global_step,
                                    ),
                                )
                    if inp.num_eval_images > 0:
                        batch = self._maybe_build_eval_batch()
                        inp.run_diag_stage(
                            global_step,
                            "log_eval_samples_during_eval",
                            lambda: log_eval_samples(
                                global_step=global_step,
                                model=ema_eval_model,
                                vae=inp.vae,
                                device=inp.device,
                                num_patches=inp.num_patches,
                                dim_patch=inp.dim_patch,
                                patch_size=inp.patch_size,
                                img_size=inp.img_size,
                                save_dir=inp.samples_dir,
                                num_images=inp.num_eval_images,
                                batch_size=4,
                                batch=batch,
                                num_classes=inp.num_classes,
                                amp_context=inp.amp_context,
                                wandb_run=inp.wandb_run,
                                latent_mode=inp.latent_mode,
                                online_encoding=inp.online_encoding,
                                online_encoding_use_mode=inp.online_encoding_use_mode,
                                vae_scale_factor=inp.vae_scale_factor,
                                given_sudoku_numbers=given_for_samples,
                                log_attention_heatmaps=inp.log_attention_heatmaps,
                                sudoku_evaluator=inp.sudoku_evaluator,
                                save_to_disk=inp.save_eval_samples_to_disk,
                            ),
                            force=True,
                        )

            if plan.phase_trains_vae and inp.vae_eval_enabled:
                from .ema_helpers import select_model_for_eval
                from src.evaluation.vae_eval import evaluate_vae_reconstruction

                vae_eval_model = select_model_for_eval(inp.vae, inp.vae_ema_model)
                vae_metrics: dict[str, float] = {}
                if bool(inp.eval_metrics.get("rfid", False)) and inp.num_rfid_eval_images > 0:
                    rfid_metrics = inp.run_diag_stage(
                        global_step,
                        "evaluate_vae_rfid",
                        lambda: evaluate_vae_reconstruction(
                            vae=vae_eval_model,
                            loader=inp.vae_eval_loader,
                            device=inp.device,
                            num_images=inp.num_rfid_eval_images,
                            metrics={"rfid": True},
                            lpips_model=None,
                            fid_tmp_dir=inp.fid_tmp_dir,
                            fid_cache_root=inp.fid_cache_root,
                            fid_real_cache_name=inp.fid_real_cache_name,
                            fid_samples_find_deep=inp.fid_samples_find_deep,
                        ),
                        force=True,
                    )
                    vae_metrics.update(rfid_metrics)
                want_psnr_or_lpips = bool(inp.eval_metrics.get("psnr", False)) or bool(
                    inp.eval_metrics.get("lpips", False)
                )
                if want_psnr_or_lpips and inp.num_vae_eval_images > 0:
                    quality_metrics: dict[str, Any] = {
                        "psnr": bool(inp.eval_metrics.get("psnr", False)),
                        "lpips": bool(inp.eval_metrics.get("lpips", False)),
                    }
                    psnr_lpips_metrics = inp.run_diag_stage(
                        global_step,
                        "evaluate_vae_psnr_lpips",
                        lambda: evaluate_vae_reconstruction(
                            vae=vae_eval_model,
                            loader=inp.vae_eval_loader,
                            device=inp.device,
                            num_images=inp.num_vae_eval_images,
                            metrics=quality_metrics,
                            lpips_model=(
                                inp.vae_eval_lpips_model if quality_metrics["lpips"] else None
                            ),
                            fid_tmp_dir=inp.fid_tmp_dir,
                            fid_cache_root=inp.fid_cache_root,
                            fid_real_cache_name=inp.fid_real_cache_name,
                            fid_samples_find_deep=inp.fid_samples_find_deep,
                        ),
                        force=True,
                    )
                    vae_metrics.update(psnr_lpips_metrics)
                if inp.is_main_process:
                    rfid_value = vae_metrics.get("rfid", None)
                    psnr_value = vae_metrics.get("psnr", None)
                    lpips_value = vae_metrics.get("lpips", None)
                    if rfid_value is not None:
                        print(f"[Eval] Step {global_step}: rFID = {rfid_value:.6f}")
                    if psnr_value is not None:
                        print(f"[Eval] Step {global_step}: PSNR = {psnr_value:.6f}")
                    if lpips_value is not None:
                        print(f"[Eval] Step {global_step}: LPIPS = {lpips_value:.6f}")
                    if inp.wandb_run is not None:
                        to_log: dict[str, float] = {}
                        if rfid_value is not None:
                            to_log["eval/rFID"] = float(rfid_value)
                        if psnr_value is not None:
                            to_log["eval/PSNR"] = float(psnr_value)
                        if lpips_value is not None:
                            to_log["eval/LPIPS"] = float(lpips_value)
                        if to_log:
                            inp.run_diag_stage(
                                global_step,
                                "wandb_log_eval_vae_metrics",
                                lambda: inp.wandb_run.log(to_log, step=global_step),
                            )

            if inp.distributed:
                loss_tensor = torch.full(
                    (1,), float("nan"), device=inp.device, dtype=torch.float32
                )
                if local_val_loss is not None and inp.is_main_process:
                    loss_tensor.fill_(float(local_val_loss))
                inp.run_diag_stage(
                    global_step,
                    "broadcast_eval_loss",
                    lambda: dist.broadcast(loss_tensor, src=0),
                    force=True,
                )
                value = float(loss_tensor.item())
                synced_val_loss = None if math.isnan(value) else value
            else:
                synced_val_loss = local_val_loss

            if inp.scheduler is not None:
                from .scheduling import step_scheduler_on_epoch

                scheduler_metrics: dict[str, float] = {}
                if inp.scheduler_monitor is None:
                    if synced_val_loss is not None:
                        scheduler_metrics["val_loss"] = synced_val_loss
                else:
                    if synced_val_loss is not None:
                        scheduler_metrics["val_loss"] = synced_val_loss
                if inp.scheduler_monitor is None or synced_val_loss is not None:
                    step_scheduler_on_epoch(
                        scheduler=inp.scheduler,
                        interval=inp.scheduler_interval,
                        monitor=inp.scheduler_monitor,
                        metrics=scheduler_metrics,
                    )

            if inp.distributed:
                inp.run_diag_stage(
                    global_step,
                    "post_eval_barrier",
                    lambda: barrier_if_distributed(inp.device),
                    force=True,
                )

        if plan.should_log_images and not logged_images_this_step:
            if inp.model is None:
                raise RuntimeError("Image logging requested, but generator model is not initialized.")
            from .ema_helpers import select_model_for_eval
            from src.evaluation.generator_eval import log_eval_samples

            ema_eval_model = select_model_for_eval(inp.model, inp.ema_model)
            if inp.is_main_process:
                batch = self._maybe_build_eval_batch()
                _given_sudoku_numbers, given_for_samples = self._resolve_given_numbers()
                inp.run_diag_stage(
                    global_step,
                    "log_eval_samples_periodic",
                    lambda: log_eval_samples(
                        global_step=global_step,
                        model=ema_eval_model,
                        vae=inp.vae,
                        device=inp.device,
                        num_patches=inp.num_patches,
                        dim_patch=inp.dim_patch,
                        patch_size=inp.patch_size,
                        img_size=inp.img_size,
                        save_dir=inp.samples_dir,
                        num_images=inp.num_eval_images,
                        batch_size=4,
                        batch=batch,
                        num_classes=inp.num_classes,
                        amp_context=inp.amp_context,
                        wandb_run=inp.wandb_run,
                        latent_mode=inp.latent_mode,
                        online_encoding=inp.online_encoding,
                        online_encoding_use_mode=inp.online_encoding_use_mode,
                        vae_scale_factor=inp.vae_scale_factor,
                        given_sudoku_numbers=given_for_samples,
                        log_attention_heatmaps=inp.log_attention_heatmaps,
                        sudoku_evaluator=inp.sudoku_evaluator,
                        save_to_disk=inp.save_eval_samples_to_disk,
                    ),
                    force=True,
                )
