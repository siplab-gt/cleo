import os

import brian2.only as b2
import matplotlib

# Default codegen target; overridable via --brian-target (see root conftest.py)
# or the CLEO_BRIAN_TARGET environment variable.
b2.prefs.codegen.target = os.environ.get("CLEO_BRIAN_TARGET", "cppyy")
matplotlib.use("Agg")  # to avoid GUI backend


def pytest_addoption(parser):
    parser.addoption("--seeds", help="run N different random seeds")


def pytest_generate_tests(metafunc):
    if "rand_seed" in metafunc.fixturenames:
        seeds = metafunc.config.getoption("seeds")
        if seeds:
            metafunc.parametrize("rand_seed", range(int(seeds)))
        else:
            metafunc.parametrize("rand_seed", [421])
