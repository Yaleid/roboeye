import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

DEMO_DATA = ROOT / "demo" / "data"


@pytest.fixture(scope="session")
def demo_data():
    return DEMO_DATA


@pytest.fixture(scope="session")
def bundle():
    from roboeye import load_bundle
    return load_bundle(DEMO_DATA)
