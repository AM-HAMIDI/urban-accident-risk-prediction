import os

# The test inputs are tiny. One thread per library is faster than several, and keeps torch, XGBoost and BLAS
# from fighting for the same cores. Must be set before those libraries are imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pytest  # noqa: E402

from accident_risk.common import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()
