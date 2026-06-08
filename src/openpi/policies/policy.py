from collections.abc import Sequence
import logging
import pathlib
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import torch
from openpi_client import base_policy as _base_policy
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: Any,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
            self.action_dim = model.action_dim
            self.action_horizon = model.action_horizon
        else:
            self._model = model
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)
            self.action_dim = model.action_dim
            self.action_horizon = model.action_horizon
            self._get_prefix_rep = nnx_utils.module_jit(model.get_prefix_rep)

    @override
    def infer(self, obs: dict, noise: jnp.ndarray | None = None) -> dict:  # type: ignore[misc]
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)

        if not self._is_pytorch_model:
            if inputs["state"].ndim > 1:
                batch_size = inputs["state"].shape[0]

                def _add_batch_dim(x):
                    return jnp.broadcast_to(x[jnp.newaxis, ...], (batch_size,) + x.shape)

                inputs = jax.tree.map(lambda x: jnp.asarray(x), inputs)
                for key in inputs:
                    if key not in ["image", "state"]:
                        inputs[key] = jax.tree.map(lambda x: _add_batch_dim(x), inputs[key])
            else:
                batch_size = 1
                inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)

            if noise is None:
                self._rng, sample_rng = jax.random.split(self._rng)
                noise = jax.random.normal(sample_rng, (batch_size, self.action_horizon, self.action_dim))
            outputs = {
                "state": inputs["state"],
                "actions": self._sample_actions(
                    _model.Observation.from_dict(inputs), noise=noise, **self._sample_kwargs
                ),
            }
            if batch_size == 1:
                outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
            return self._output_transform(outputs)

        # PyTorch path (RLinf-style safetensors checkpoints)
        def _numpy_to_torch_batch(x):
            arr = np.asarray(x)
            if not arr.flags.writeable:
                arr = arr.copy()
            return torch.from_numpy(arr).to(self._pytorch_device)[None, ...]

        inputs = jax.tree.map(_numpy_to_torch_batch, inputs)
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            # Copy: JAX arrays are often read-only; torch.from_numpy rejects non-writable buffers.
            noise_t = torch.from_numpy(np.asarray(noise, dtype=np.float32).copy()).to(self._pytorch_device)
            if noise_t.ndim == 2:
                noise_t = noise_t[None, ...]
            sample_kwargs["noise"] = noise_t

        # ``Observation`` is jaxtyped for JAX ``Array``; PyTorch Pi0 expects ``torch.Tensor`` leaves instead.
        with at.disable_typechecking():
            observation = _model.Observation.from_dict(inputs)
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(self._pytorch_device, observation, **sample_kwargs),
        }
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        return self._output_transform(outputs)

    @override
    def get_prefix_rep(self, obs: dict):
        if self._is_pytorch_model:
            raise NotImplementedError(
                "get_prefix_rep is only implemented for JAX Pi0. Use an Orbax checkpoint "
                "(e.g. s3://openpi-assets/checkpoints/pi0_libero) if you need prefix representations."
            )

        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        inputs = jax.tree.map(lambda x: jnp.asarray(x), inputs)
        if inputs["state"].ndim > 1:
            batch_size = inputs["state"].shape[0]

            def _add_batch_dim(x):
                return jnp.broadcast_to(x[jnp.newaxis, ...], (batch_size,) + x.shape)

            for key in inputs:
                if key not in ["image", "state"]:
                    inputs[key] = jax.tree.map(lambda x: _add_batch_dim(x), inputs[key])
        else:
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        return self._get_prefix_rep(_model.Observation.from_dict(inputs))

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
