import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture()
def tmp_runs(monkeypatch):
    d = tempfile.mkdtemp(prefix="agent-runs-")
    monkeypatch.setenv("AGENT_RUNS_DIR", d)
    return d
