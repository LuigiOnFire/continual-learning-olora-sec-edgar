from __future__ import annotations

import math
import re
from typing import Optional


GSM8K_ANSWER_RE = re.compile(r"####\s*([-+]?\d+(?:\.\d+)?)")


def extract_gsm8k_answer(text: str) -> Optional[str]:
    """Extract the final numeric answer from a GSM8K solution string."""
    match = GSM8K_ANSWER_RE.search(text)
    if not match:
        return None
    return match.group(1).strip()


def perplexity_from_loss(mean_loss: float) -> float:
    """Compute perplexity from mean loss."""
    return math.exp(mean_loss)
