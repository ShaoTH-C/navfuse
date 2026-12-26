import importlib.util
import os
import sys
from pathlib import Path

import pytest

if importlib.util.find_spec("navfuse") is None:
    sys.path.insert(0, str(Path(__file__).parents[1] / "python"))


@pytest.fixture
def nclt_session():
    folder = Path(os.environ.get("NAVFUSE_DATA", "data")) / "nclt/2012-06-15"
    if not folder.is_dir():
        pytest.skip("NCLT data not here")
    return folder
