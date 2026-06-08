from collections.abc import Sequence
import dataclasses
import logging
import pathlib
from typing import Any

import jax.numpy as jnp
import safetensors.torch
import torch

import openpi.models.model as _model
import openpi.policies.policy as _policy
import openpi.shared.download as download
from openpi.shared import transformers_rlinf_patch
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
import openpi.transforms as transforms


@dataclasses.dataclass
class PolicyConfig:
    model: _model.BaseModel
    norm_stats: dict[str, transforms.NormStats]

    input_layers: Sequence[transforms.DataTransformFn]
    output_layers: Sequence[transforms.DataTransformFn]

    model_type: _model.ModelType = _model.ModelType.PI0
    default_prompt: str | None = None
    sample_kwargs: dict[str, Any] | None = None


def _load_norm_stats_from_checkpoint(checkpoint_dir: pathlib.Path, asset_id: str):
    """OpenPI Orbax releases use ``assets/<asset_id>/``; RLinf HF uploads use ``<asset_id>/`` at the repo root."""
    assets_subdir = checkpoint_dir / "assets" / asset_id
    flat_subdir = checkpoint_dir / asset_id
    if assets_subdir.is_dir() and (assets_subdir / "norm_stats.json").exists():
        return _checkpoints.load_norm_stats(checkpoint_dir / "assets", asset_id)
    if flat_subdir.is_dir() and (flat_subdir / "norm_stats.json").exists():
        return _checkpoints.load_norm_stats(checkpoint_dir, asset_id)
    raise FileNotFoundError(
        f"Could not find norm_stats.json for asset_id={asset_id!r} under {checkpoint_dir} "
        f"(tried {assets_subdir} and {flat_subdir})."
    )


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    pytorch_device: str | None = None,
) -> _policy.Policy:
    """Create a policy from a trained checkpoint.

    Args:
        train_config: The training config to use to create the model.
        checkpoint_dir: The directory to load the model from.
        repack_transforms: Optional transforms that will be applied before any other transforms.
        sample_kwargs: The kwargs to pass to the ``sample_actions`` method. If not provided, the default
            kwargs will be used.
        default_prompt: The default prompt to use for the policy. Will inject the prompt into the input
            data if it doesn't already exist.
        norm_stats: The norm stats to use for the policy. If not provided, the norm stats will be loaded
            from the checkpoint directory.
        pytorch_device: Device for PyTorch Pi0 (RLinf HF checkpoints). If ``None``, uses CUDA when available
            else CPU.
    """
    repack_transforms = repack_transforms or transforms.Group()
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))
    checkpoint_dir = pathlib.Path(checkpoint_dir)
    logging.info("Checkpoint directory: %s", checkpoint_dir)

    is_pytorch_ckpt = (checkpoint_dir / "model.safetensors").is_file()
    # RLinf PyTorch checkpoints need patched Hugging Face modules. Copy patches, then drop any already-imported
    # ``transformers`` tree so ``data.create`` (tokenizer) and ``PI0Pytorch`` load the patched code from disk.
    if is_pytorch_ckpt:
        transformers_rlinf_patch.ensure_rlinf_transformers_patched()
        transformers_rlinf_patch.purge_transformers_imports()

    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_stats is None:
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats = _load_norm_stats_from_checkpoint(checkpoint_dir, data_config.asset_id)

    weight_path = checkpoint_dir / "model.safetensors"
    if weight_path.is_file():
        from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

        logging.info("Loading PyTorch Pi0 weights from %s", weight_path)
        model = PI0Pytorch(train_config.model)
        safetensors.torch.load_model(model, str(weight_path), strict=False)
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")

        if pytorch_device is None:
            if torch.cuda.is_available():
                pytorch_device = "cuda"
            elif hasattr(torch, "npu") and torch.npu.is_available():  # type: ignore[attr-defined]
                pytorch_device = "npu"
            else:
                pytorch_device = "cpu"

        return _policy.Policy(
            model,
            transforms=[
                *repack_transforms.inputs,
                transforms.InjectDefaultPrompt(default_prompt),
                *data_config.data_transforms.inputs,
                transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
                *data_config.model_transforms.inputs,
            ],
            output_transforms=[
                *data_config.model_transforms.outputs,
                transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
                *data_config.data_transforms.outputs,
                *repack_transforms.outputs,
            ],
            sample_kwargs=sample_kwargs,
            metadata=train_config.policy_metadata,
            is_pytorch=True,
            pytorch_device=pytorch_device,
        )

    logging.info("Loading JAX Pi0 params from %s", checkpoint_dir / "params")
    model = train_config.model.load(_model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16))

    return _policy.Policy(
        model,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
    )
