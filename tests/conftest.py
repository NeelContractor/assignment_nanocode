"""Global pytest fixtures: ensure dummy keys are present before importing nanocode."""

import os
import sys

# Ensure we can import the local nanocode package (tests run from repo root too).
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
os.environ.setdefault("FIRECRAWL_API_KEY", "test-key")


import pytest
from nanocode import agent as _agent


@pytest.fixture(autouse=True)
def _reset_provider_state():
    """Reset the tools-unsupported flag between tests."""
    _agent._tools_unsupported = False
    yield
    _agent._tools_unsupported = False