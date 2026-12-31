"""Check an installed CUDA plug-in wheel of bbhx on a machine without a GPU.

    python tools/smoke_cuda.py cuda12x

Needs the CPU wheels and the plug-ins of bbhx, lisaanalysistools and gpubackendtools, and
NVIDIA's libraries (from the system or from pip). It loads the plug-ins, which fails if a symbol
is supplied by nothing, fills the table of the backend, and checks that a CUDA error becomes a
Python exception. It does not run anything on a GPU.
"""

import ctypes
import dataclasses
import sys

from gpubackendtools.gpubackendtools import Cuda12xBackend, Cuda13xBackend
from lisatools.cutils import LISAToolsBackendMethods

import bbhx
from bbhx.cutils import BBHxCuda12xBackend, BBHxCuda13xBackend

# For each flavor: load NVIDIA's libraries, load the plug-ins
LOADERS = {
    "cuda12x": (
        Cuda12xBackend.cuda12x_dynlib_loader,
        BBHxCuda12xBackend.cuda12x_module_loader,
    ),
    "cuda13x": (
        Cuda13xBackend.cuda13x_dynlib_loader,
        BBHxCuda13xBackend.cuda13x_module_loader,
    ),
}


class DLTensor(ctypes.Structure):
    """``DLManagedTensor`` of the DLPack standard, flattened."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device_type", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("ndim", ctypes.c_int32),
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.c_void_p),
        ("byte_offset", ctypes.c_uint64),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]


KEEP = []  # the memory behind the capsules below


def pretended_gpu_array(size, kind):
    """DLPack capsule of an array on GPU 0 that does not exist."""
    shape = (ctypes.c_int64 * 1)(size)
    code, bits = {
        "float64": (2, 64),
        "int32": (0, 32),
        "int64": (0, 64),
        "complex128": (5, 128),
    }[kind]
    tensor = DLTensor(
        data=0x1000, device_type=2, ndim=1, code=code, bits=bits, lanes=1, shape=shape
    )
    KEEP.extend([shape, tensor])
    new_capsule = ctypes.pythonapi.PyCapsule_New
    new_capsule.restype = ctypes.py_object
    new_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    return new_capsule(ctypes.addressof(tensor), b"dltensor", None)


def main(flavor):
    print(f"bbhx {bbhx.__version__} in {bbhx.__file__}")
    load_nvidia_libraries, load_plugins = LOADERS[flavor]
    load_nvidia_libraries()
    methods = load_plugins()
    print(f"loaded {sys.modules[f'bbhx_backend_{flavor}.cbbhx'].__file__}")
    # The entries of this package; those of lisatools are checked there
    others = {field.name for field in dataclasses.fields(LISAToolsBackendMethods)}
    names = [f.name for f in dataclasses.fields(methods) if f.name not in others]
    missing = [name for name in names if getattr(methods, name) is None]
    assert not missing, f"the plug-in lacks {missing}"
    print(f"{len(names)} entries of the backend are filled")

    if bbhx.has_backend(flavor):
        print("this machine has a GPU: run the GPU tests here, too")
        return

    # Without a GPU the first CUDA call fails. The process must survive that.
    n = 4
    kinds = ["complex128"] * 3 + ["float64", "int64", "int32", "int32"]
    try:
        methods.direct_like_wrap(*[pretended_gpu_array(n, kind) for kind in kinds], n, 1, 3, 0)
    except RuntimeError as error:
        print(f"direct_like_wrap: RuntimeError: {error}")
    else:
        raise AssertionError("direct_like_wrap must fail without a GPU")
    print(f"{flavor} wheel ok (loaded; not run on a GPU)")


if __name__ == "__main__":
    main(sys.argv[1])
