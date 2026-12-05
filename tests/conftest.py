import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import os

# Unit tests never download the embedding model: retrieval runs keyword-only.
os.environ.setdefault("USE_EMBEDDINGS", "false")
