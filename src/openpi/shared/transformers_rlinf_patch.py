"""Apply RLinf's vendored transformers model files (from their openpi fork) into the installed ``transformers`` package.

PyTorch Pi0 checkpoints (e.g. Hugging Face ``RLinf/RLinf-Pi0-LIBERO-Long-SFT``) rely on small overrides under
``openpi.models_pytorch.transformers_replace``. Those must live next to the real ``transformers`` install so that
``from transformers...`` picks up the patched modules. This runs once per process before constructing ``PI0Pytorch``.
"""

from __future__ import annotations

import importlib
import logging
import pathlib
import shutil
import sys

_PATCHED = False

logger = logging.getLogger(__name__)


def _transformers_install_dir() -> pathlib.Path:
    import transformers

    return pathlib.Path(transformers.__file__).resolve().parent


def _vendored_models_dir() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent / "models_pytorch" / "transformers_replace" / "models"


def purge_transformers_imports() -> None:
    """Remove every loaded ``transformers`` submodule so the next import reads patched files from disk.

    Must run after :func:`ensure_rlinf_transformers_patched` copies overrides into the install tree, and **before**
    any code that imports ``transformers`` (e.g. ``openpi.training.config``), if an earlier import already loaded an
    unpatched copy.
    """
    removed = 0
    for name in list(sys.modules):
        if name == "transformers" or name.startswith("transformers."):
            del sys.modules[name]
            removed += 1
    if removed:
        logger.info("Purged %d transformers-related entries from sys.modules", removed)
    importlib.invalidate_caches()


def ensure_rlinf_transformers_patched() -> None:
    """Copy RLinf override files into the active ``transformers`` install tree (idempotent)."""
    global _PATCHED
    if _PATCHED:
        return

    src_root = _vendored_models_dir()
    if not src_root.is_dir():
        raise FileNotFoundError(f"Missing vendored transformers overrides at: {src_root}")

    dst_root = _transformers_install_dir()
    for sub in ("siglip", "gemma", "paligemma"):
        src_dir = src_root / sub
        if not src_dir.is_dir():
            continue
        dst_dir = dst_root / "models" / sub
        dst_dir.mkdir(parents=True, exist_ok=True)
        for f in sorted(src_dir.iterdir()):
            if f.is_file():
                shutil.copy2(f, dst_dir / f.name)
                logger.info("Patched transformers file: %s -> %s", f.name, dst_dir)

    importlib.invalidate_caches()
    _PATCHED = True
