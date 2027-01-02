"""The backend ``bbhx_jax``: stellar-mass black hole binaries in JAX.

Its method table has the slots of the C++ backends (:class:`bbhx.cutils.BBHxBackendMethods`): the JAX
classes of lisatools, the two of :mod:`bbhx.jax.wrappers`, and for everything else, such as the
waveforms of massive black holes, a stand-in that raises ``NotImplementedError`` when it is used.
"""
from __future__ import annotations

from lisatools.jax.backend import JaxBackend, fill_table, jax_methods

from ..cutils import BBHxBackend, BBHxBackendMethods


class BBHxJaxBackend(JaxBackend, BBHxBackend):
    """JAX backend, registered as ``bbhx_jax``; there is no compiled module.

    Get it with ``bbhx.get_backend("jax")`` or pick it per object with ``force_backend="jax"``. JAX is
    imported when the backend is first asked for, and not with ``import bbhx``.

    Raises:
        gpubackendtools.gpubackendtools.MissingDependencies: JAX is not installed.

    Example:
        .. code-block:: python

            import bbhx

            bbhx.get_backend("jax").name   # "bbhx_jax"
    """

    _backend_name: str = "bbhx_backend_jax"
    _name = "bbhx_jax"

    def __init__(self, *args, **kwargs):
        methods = jax_methods()
        from .wrappers import SOBBHComputationGroupWrapJAX, SOBBHTDIonTheFlyWrapJAX

        methods = fill_table(
            BBHxBackendMethods, "bbhx", **methods,
            SOBBHTDIonTheFlyWrap=SOBBHTDIonTheFlyWrapJAX,
            SOBBHComputationGroupWrap=SOBBHComputationGroupWrapJAX,
        )
        JaxBackend.__init__(self, methods)
        BBHxBackend.__init__(self, methods)
