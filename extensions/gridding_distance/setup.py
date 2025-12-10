from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='gridding_distance',
    ext_modules=[
        CUDAExtension(
            name='gridding_distance',
            sources=['gridding_distance.cpp', 'gridding_distance_kernel.cu'],
            extra_compile_args={
                'cxx': ['-O2'],
                'nvcc': ['-O2', '-Xfatbin', '-compress-all']
            }
        ),
    ],
    cmdclass={'build_ext': BuildExtension}
)
