from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os

CUDA_HOME = os.environ.get("CUDA_HOME", "/usr/local/cuda-12.4")

print("=== DEBUG BUILD ENVIRONMENT ===")
print(f"Python: {os.sys.executable}")
print(f"CUDA_HOME: {CUDA_HOME}")

setup(
    name='gridding',
    version='2.1.0',
    ext_modules=[
        CUDAExtension(
            'gridding',
            [
                'gridding_cuda.cpp',
                'gridding.cu',
                'gridding_reverse.cu'
            ],
            include_dirs=[f'{CUDA_HOME}/include'],
            library_dirs=[f'{CUDA_HOME}/lib64'],
            extra_compile_args={
                'cxx': ['-O2', '-std=c++17', '-fPIC'],
                'nvcc': [
                    '-O2',
                    '-std=c++17',
                    '--expt-relaxed-constexpr',
                    '-gencode=arch=compute_86,code=sm_86'
                ],
            }
        ),
    ],
    cmdclass={'build_ext': BuildExtension}
)
