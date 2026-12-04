"""Repository-relative locations used by the method."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs"
AES_WEIGHTS = CONFIGS / "aes_weights.json"
THRESHOLDS = CONFIGS / "thresholds.json"
