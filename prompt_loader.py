"""
Prompt loader for the CXP AI classification service.

Prompts live in prompts/{version}.txt relative to this file. Loading
happens once at module import time in classifier.py so the service fails
fast at startup rather than silently degrading mid-request.

Versioning convention:
  civic_classifier_v1.txt   — original inline prompt (kept for reference)
  civic_classifier_v2.txt   — structured few-shot prompt with Hinglish support
  civic_classifier_v3.txt   — future prompt revision

To switch versions without a code change, set the PROMPT_VERSION env var in
Docker Compose and restart the AI service container.
"""

import logging
from pathlib import Path

logger = logging.getLogger("cxp.prompt_loader")

_PROMPTS_DIR = Path(__file__).parent / "prompts"

# The placeholder string that classify() replaces with the real complaint text.
# Double braces are used so the string cannot be confused with Python format
# syntax and will not collide with JSON examples inside the prompt file.
COMPLAINT_PLACEHOLDER = "{{COMPLAINT}}"


def load_prompt(version: str) -> str:
    """
    Read and return the prompt template for the given version string.

    Raises FileNotFoundError at call time (startup) if the file is missing.
    Raises ValueError if the file exists but lacks the complaint placeholder,
    which would mean every classification silently ignores the input text.

    Args:
        version: Stem of the prompt file, e.g. "civic_classifier_v2".

    Returns:
        The raw template string, including the {{COMPLAINT}} placeholder.
    """
    prompt_path = _PROMPTS_DIR / f"{version}.txt"

    if not prompt_path.is_file():
        available = _list_versions()
        raise FileNotFoundError(
            f"Prompt version '{version}' not found at {prompt_path}. "
            f"Available versions: {available if available else 'none — prompts/ directory may be empty'}"
        )

    template = prompt_path.read_text(encoding="utf-8")

    if COMPLAINT_PLACEHOLDER not in template:
        raise ValueError(
            f"Prompt file '{prompt_path}' is missing the required placeholder "
            f"'{COMPLAINT_PLACEHOLDER}'. The classifier would ignore all input text."
        )

    logger.info({
        "event": "prompt_loaded",
        "version": version,
        "path": str(prompt_path),
        "size_chars": len(template),
        "placeholder_position": template.index(COMPLAINT_PLACEHOLDER),
    })

    return template


def render_prompt(template: str, complaint: str) -> str:
    """
    Substitute the complaint text into the loaded template.

    Uses str.replace rather than str.format so that JSON braces inside the
    prompt file are never misinterpreted as Python format specifiers.

    Args:
        template: The string returned by load_prompt().
        complaint: The sanitised citizen complaint text.

    Returns:
        The fully rendered prompt string ready to send to Ollama.
    """
    return template.replace(COMPLAINT_PLACEHOLDER, complaint)


def _list_versions() -> list[str]:
    """Return stems of all .txt files in the prompts directory."""
    if not _PROMPTS_DIR.exists():
        return []
    return sorted(p.stem for p in _PROMPTS_DIR.glob("*.txt"))
