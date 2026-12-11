import os
import sys
import pathlib

# Ensure core-engine root is importable under pytest regardless of CWD
CORE_ENGINE_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(CORE_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_ENGINE_DIR))
