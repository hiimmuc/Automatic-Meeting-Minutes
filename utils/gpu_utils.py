"""GPU utilities for VRAM detection and model auto-sizing."""

import logging

logger = logging.getLogger(__name__)


def get_vram_gb() -> float:
    """Get available VRAM in GB. Return 0.0 if CUDA unavailable."""
    try:
        import torch

        if not torch.cuda.is_available():
            return 0.0
        total_bytes = torch.cuda.get_device_properties(0).total_memory
        return total_bytes / (1024**3)
    except Exception as e:
        logger.warning(f"Could not detect VRAM: {e}")
        return 0.0


def select_whisper_model(requested: str, headroom_gb: float = 2.0) -> str:
    """
    Auto-select Whisper model based on available VRAM.

    VRAM requirements:
      large-v3  → ~3.0 GB
      medium    → ~1.5 GB
      small     → ~0.9 GB
      base      → ~0.5 GB
      tiny      → ~0.3 GB

    Args:
        requested: Requested model name
        headroom_gb: Min VRAM to keep free (default 2.0 GB)

    Returns:
        Selected model name
    """
    vram_available = get_vram_gb()

    if vram_available == 0.0:
        logger.info(f"CUDA not available, using CPU mode with '{requested}'")
        return requested

    usable_vram = vram_available - headroom_gb

    model_requirements = {
        "large-v3": 3.0,
        "large": 3.0,
        "medium": 1.5,
        "small": 0.9,
        "base": 0.5,
        "tiny": 0.3,
    }

    if requested not in model_requirements:
        logger.warning(f"Unknown model '{requested}', using as-is")
        return requested

    required = model_requirements[requested]

    if usable_vram >= required:
        logger.info(
            f"Selected '{requested}' (requires {required}GB, available {usable_vram:.1f}GB)"
        )
        return requested

    # Auto-downgrade
    priority = ["large-v3", "medium", "small", "base", "tiny"]
    for model in priority:
        if model_requirements[model] <= usable_vram:
            logger.warning(
                f"Requested '{requested}' but insufficient VRAM. "
                f"Auto-downgrading to '{model}' ({model_requirements[model]}GB needed)"
            )
            return model

    logger.warning("Insufficient VRAM even for tiny model. Proceeding anyway (may crash).")
    return "tiny"


def log_gpu_info():
    """Log GPU information to console on startup."""
    try:
        import torch
    except ImportError:
        logger.warning("torch not installed — GPU info unavailable.")
        return

    if not torch.cuda.is_available():
        logger.info("⚠️  CUDA not available. Running in CPU mode (very slow).")
        return

    gpu_name = torch.cuda.get_device_name(0)
    total_vram = get_vram_gb()
    logger.info(f"✓ GPU: {gpu_name}")
    logger.info(f"✓ VRAM: {total_vram:.1f} GB")
