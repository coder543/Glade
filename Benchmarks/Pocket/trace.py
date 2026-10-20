"""Record Pocket placement with the shared Mac trace driver."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Device"))
from mac_trace import main

if __name__ == "__main__":
    main(default_codec_batch=8)
