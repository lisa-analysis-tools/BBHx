"""Definition of BBHX package common exceptions.

:class:`BBHXException` is the root class. The module is star-imported by
:mod:`bbhx.cutils`, where :class:`CudaException`, :class:`CuPyException` and
:class:`MissingDependency` shadow the ``gpubackendtools.exceptions`` classes of the same
name.
``ExceptionGroup`` is re-exported (the ``exceptiongroup`` backport when installed, the
builtin otherwise).
"""

try:
    from exceptiongroup import ExceptionGroup
except (ImportError, ModuleNotFoundError):
    ExceptionGroup = ExceptionGroup


class BBHXException(Exception):
    """Base class for BBHX package exceptions."""

    pass


class CudaException(BBHXException):
    """Base class for CUDA-related exceptions."""

    pass


class CuPyException(BBHXException):
    """Base class for CuPy-related exceptions."""

    pass


class MissingDependency(BBHXException):
    """Exception raised when a required dependency is missing."""

    pass
