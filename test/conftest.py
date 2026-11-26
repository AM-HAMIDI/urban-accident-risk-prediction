import pytest

from accident_risk.common import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config()
