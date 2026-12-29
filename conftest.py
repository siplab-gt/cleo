import os

import brian2.only as b2


def pytest_addoption(parser):
    parser.addoption(
        "--brian-target",
        default=None,
        choices=["cppyy", "numpy", "cython", "rust"],
        metavar="{cppyy,numpy,cython,rust}",
        help=(
            "Brian2 codegen target for tests and tutorial notebooks "
            "(default: $CLEO_BRIAN_TARGET or 'cppyy')"
        ),
    )


def pytest_configure(config):
    target = config.getoption("brian_target")
    if target is not None:
        # Propagate to tutorial notebook kernels, which read the env var.
        os.environ["CLEO_BRIAN_TARGET"] = target
        b2.prefs.codegen.target = target
