"""Stellar-mass black hole binaries in JAX: the backend ``bbhx_jax`` and its source.

* :mod:`bbhx.jax.backend`: the backend. ``force_backend="jax"`` takes it.
* :mod:`bbhx.jax.sources`: the source, :class:`~bbhx.jax.sources.sobbh.JaxSOBBHSource`.
* :mod:`bbhx.jax.wrappers`: the two classes with the interface of the C++ ones.

What is the same for every source is in :mod:`lisatools.jax`. Importing this package imports JAX, and ``import bbhx``
does not import this package. Without JAX it imports with an empty ``__all__``.
"""
from __future__ import annotations

try:
    import jax  # noqa: F401
    import jax.numpy as jnp  # noqa: F401
    _HAS_JAX = True
except (ImportError, ModuleNotFoundError):
    _HAS_JAX = False

if _HAS_JAX:
    from . import sources

    __all__ = ["sources"]
else:
    __all__ = []
