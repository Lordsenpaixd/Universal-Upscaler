import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("UU_HOME", str(tmp_path / "uu_home"))
    models_src = os.environ.get("UU_TEST_MODELS")
    if models_src:
        dst = tmp_path / "uu_home" / "models"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(models_src, target_is_directory=True)
    yield
