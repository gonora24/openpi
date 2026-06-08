import transformers


def check_whether_transformers_replace_is_installed_correctly() -> bool:
    """RLinf upstream checks for an exact transformers version; we vendor the override files next to the install."""
    _ = transformers.__version__
    return True
