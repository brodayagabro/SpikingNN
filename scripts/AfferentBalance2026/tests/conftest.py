"""Configure import paths for experiment tests."""
from pathlib import Path
import sys
import importlib.util
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


@pytest.fixture
def legacy_c():
    """Frozen table/quadratic C, used only by regression tests of old APIs."""
    path=Path(__file__).parent/'fixtures/c_legacy/experiment.py'
    spec=importlib.util.spec_from_file_location('legacy_c_experiment',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
