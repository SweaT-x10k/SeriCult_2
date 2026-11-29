"""Compatibility entry point for definitions in SeriCult.ipynb."""

import sys

import notebook_runtime as _runtime


if __name__ == "__main__":
    _runtime.field_yield_main()
else:
    sys.modules[__name__] = _runtime
