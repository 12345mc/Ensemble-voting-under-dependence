"""Exercise the installed Windows CUDA runtime and cuBLAS without PyTorch."""

import ctypes as ct
import json
import os
from pathlib import Path


def function(library, name, *types):
    call = getattr(library, name)
    call.argtypes = types
    call.restype = ct.c_int
    return call


def checked(call, *args):
    result = call(*args)
    if result:
        raise RuntimeError(f"{call.__name__} returned CUDA/cuBLAS status {result}")


def main():
    if os.name != "nt":
        raise OSError("This probe uses the installed Windows CUDA Toolkit")
    directory = Path(os.environ["CUDA_PATH"]) / "bin/x64"
    pointer = ct.c_void_p
    integer = ct.c_int
    float_pointer = ct.POINTER(ct.c_float)
    with os.add_dll_directory(str(directory)):
        runtime = ct.CDLL(str(directory / "cudart64_13.dll"))
        blas = ct.CDLL(str(directory / "cublas64_13.dll"))
        count = integer()
        version = integer()
        checked(function(runtime, "cudaGetDeviceCount", ct.POINTER(integer)), ct.byref(count))
        if count.value == 0:
            raise RuntimeError("CUDA runtime found no devices")
        checked(function(runtime, "cudaSetDevice", integer), 0)
        checked(function(runtime, "cudaRuntimeGetVersion", ct.POINTER(integer)), ct.byref(version))

        allocate = function(runtime, "cudaMalloc", ct.POINTER(pointer), ct.c_size_t)
        release = function(runtime, "cudaFree", pointer)
        copy = function(runtime, "cudaMemcpy", pointer, pointer, ct.c_size_t, integer)
        destroy = function(blas, "cublasDestroy_v2", pointer)
        gemm = function(blas, "cublasSgemm_v2", pointer, integer, integer, integer, integer, integer,
                        float_pointer, pointer, integer, pointer, integer, float_pointer, pointer, integer)

        matrix = ct.c_float * 4
        left, right, output = matrix(1, 3, 2, 4), matrix(5, 7, 6, 8), matrix()
        buffers = [pointer() for _ in range(3)]
        handle = pointer()
        alpha, beta = ct.c_float(1), ct.c_float(0)
        try:
            checked(function(blas, "cublasCreate_v2", ct.POINTER(pointer)), ct.byref(handle))
            for address in buffers:
                checked(allocate, ct.byref(address), ct.sizeof(matrix))
            checked(copy, buffers[0], left, ct.sizeof(matrix), 1)
            checked(copy, buffers[1], right, ct.sizeof(matrix), 1)
            checked(gemm, handle, 0, 0, 2, 2, 2, ct.byref(alpha), buffers[0], 2,
                    buffers[1], 2, ct.byref(beta), buffers[2], 2)
            checked(function(runtime, "cudaDeviceSynchronize"))
            checked(copy, output, buffers[2], ct.sizeof(matrix), 2)
        finally:
            for address in buffers:
                if address.value:
                    release(address)
            if handle.value:
                destroy(handle)

    values = [[output[0], output[2]], [output[1], output[3]]]
    if values != [[19.0, 22.0], [43.0, 50.0]]:
        raise ArithmeticError(f"Incorrect cuBLAS matrix product {values}")
    print(json.dumps({"status": "passed", "devices": count.value, "runtime_version": version.value,
                      "operation": "cublasSgemm", "result": values}))


if __name__ == "__main__":
    main()
