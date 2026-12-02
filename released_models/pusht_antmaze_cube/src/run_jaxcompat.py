#!/usr/bin/env python3
"""Run a script with a JAX unpickling shim: OGBench's expert checkpoints were pickled with an older JAX whose array
avals carried `named_shape`, which newer JAX rejects. Usage: run_jaxcompat.py SCRIPT [args...]"""
import runpy
import sys

import jax._src.core as jcore

_orig = jcore.ShapedArray.update


def _update(self, *a, **kw):
    kw.pop("named_shape", None)
    return _orig(self, *a, **kw)


jcore.ShapedArray.update = _update
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
