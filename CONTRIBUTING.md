# How to contribute

## Installation
[Install poetry](https://python-poetry.org/docs/) and run `poetry install` from the repository root.

### cppyy branch (`cppyy-target`)
This branch runs everything (tests, tutorials, notebooks) with Brian2's
experimental `cppyy` codegen target instead of `numpy`/`cython`, using
[Legend101Zz/brian2](https://github.com/Legend101Zz/brian2) branch
`experimental-cppyy` (PyPI Brian2 has no `cppyy` target). To set up:

```bash
uv python install 3.12        # NOT a conda python: mixing conda's libstdc++
                              # into the source-built cppyy backend segfaults
                              # on `import cppyy`
uv venv --python-preference only-managed --python 3.12 .venv
git clone -b experimental-cppyy https://github.com/Legend101Zz/brian2.git ../brian2-experimental-cppyy
git -C ../brian2-experimental-cppyy remote add upstream https://github.com/brian-team/brian2.git
git -C ../brian2-experimental-cppyy fetch --tags --force upstream   # tags needed for setuptools_scm version
uv pip install "../brian2-experimental-cppyy[cppyy,test]"
uv pip install -e . --no-deps   # don't let PyPI replace the forked Brian2
uv pip install matplotlib scipy xarray "tklfp>=0.3,<0.4" "attrs>=23,<24" \
    "neo>=0.12,<0.13" wslfp jaxtyping dill pytest pytest-xdist nbmake \
    ipykernel myst-nb elephant cvxpy
uv pip install -e ../lqmpc     # CLOCTools/lqmpc, only needed by optimal_ctrl.ipynb
# optimal_ctrl.ipynb also needs ldsctrlest built for this Python; see
# ../lds-ctrl-est (cmake -DLDSCTRLEST_BUILD_PYTHON=ON, in a separate build dir)
```

Override the codegen target without editing files, e.g. to benchmark:

```bash
pytest --brian-target=numpy        # or: CLEO_BRIAN_TARGET=numpy pytest
```

`--brian-target` sets `CLEO_BRIAN_TARGET` for tutorial notebook kernels;
both default to `cppyy`.

Second fix needed in the Brian2 clone (`brian2/synapses/synapses.py`): in
`_add_synapses_array`/`_add_synapses_generator`, the non-cppyy branch must
sync `N_incoming`/`N_outgoing` Python-side `.size` from the actual arrays
after the code object runs. The cython templates resize/count in generated
code but never update `var.size` (upstream did this via
`_owner._update_synapse_numbers(...)` calls in the template); without the
sync, `Network.restore()` resizes those variables to 0 and then fails to
broadcast the stored values into them.

Known fix needed in the Brian2 clone: guard `_buffer_size`/`_flush_buffer`
in `brian2/codegen/runtime/cppyy_rt/templates/synapses_create_generator.cpp`
with `#ifndef _BRIAN_CPPYY_FLUSH_BUFFER`, otherwise the second
generator-style `Synapses.connect()` in a process fails with a C++
redefinition error. Reinstall Brian2 (`uv pip install --reinstall-package
brian2 --no-deps ../brian2-experimental-cppyy`) after patching.


## Testing
We use `pytest` and place tests in the `tests` directory parallel to the source package in the repository root.

For a fast test suite, run `pytest tests -m 'not slow'` and make sure to mark any new tests that run slowly with `@pytest.mark.slow`.

To run the tutorial notebooks as integration tests, you will probably want to use the parallel feature provided by pytest-xdist. Add `-n 5` to the pytest command to run on 5 threads, for example.
You may want to avoid some of the tutorials: the adaptive control tutorial requires `ldsctrlest` which can be hard to install and the video visualization tutorial takes about 3 minutes to run.

## Documentation

We use [NumPy/SciPy-style docstrings](https://numpydoc.readthedocs.io/en/latest/format.html), which are supported by Sphinx and will allow us to host the documentation with readthedocs.io. 

Use Sphinx references (e.g., `:func:`, `:class:`, `:meth:`, `:attr:`, `:ref:`) whenever possible, which creates links.

Try to keep docstring line width to 75 characters.

Example:
```python
my_function(a, b='B'):
    """A one-line summary that does not use variable names or the function name.

    An extended summary of functionality.

    Parameters
    ----------
    a : int or tuple of int
        Description of parameter a
    b : {'B', 'be', 'bee'}, optional
        Description of parameter b

    Returns
    -------
    x : int
        The answer
    
    Examples
    --------
    >>>my_function(1)
    42

    """

    # start coding here
```

## Style
We will use Black-style formatting, as implemented (faster) by Ruff.
The easiest way is to enable Ruff as the formatter in your IDE with auto-formatting on save.

## Linting
I was going to lint using flake8 but then I realized, this is a small research code package! We don't need super pretty, consistent code. Just try to follow Python conventions and use Black.

## Structure
We structure big modules like `ephys` as a folder with an `__init__.py` that imports from the submodules (`spiking`, `lfp`, etc.).
This allows us to structure the code nicely but still allow for short imports.
We can then test the shortcut imports by making sure to use them in the unit tests. However, we must use the full import path in the source code itself to avoid circular import errors. 

## Notebooks
Please use [nbdev for Git-friendly Jupyter](https://nbdev.fast.ai/tutorials/git_friendly_jupyter.html), especially `nbdev_clean` before committing Jupyter notebooks.

## Taskfile helpers
Install [Task](https://taskfile.dev/) to make use of the shortcuts in `Taskfile`, such as cleaning all notebooks, building docs, or running different subsets of tests.
Run `task -l` for details.