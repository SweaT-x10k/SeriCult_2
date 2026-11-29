"""Compatibility entry point for definitions in SeriCult.ipynb."""

import sys

import notebook_runtime as _runtime


sys.modules[__name__] = _runtime
