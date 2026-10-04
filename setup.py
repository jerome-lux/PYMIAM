# -*- coding=utf-8

from setuptools import setup

setup(
    name='pymiam',
    version='1.0',
    author='Jerome Lux',
    description='Python Module for Image Analysis and Manipulation',
    author_email='jerome.lux@univ-lr.fr',
    # TODOconvert_from27_to_3 is a real subpackage holding the modules being
    # migrated from Python 2. Omitting it makes them uninstallable.
    packages=['pymiam', 'pymiam.TODOconvert_from27_to_3'],
    python_requires='>=3.9',
    install_requires=[
        'numpy',
        'scipy',
        'scikit-image',
        'h5py',
    ],
    extras_require={
        # numba compiles the ray-marching kernels. Required by
        # TODOconvert_from27_to_3.local_orientations.
        'kernels': ['numba>=0.61'],
        # Optional heavy backends. cupy is imported lazily inside
        # pymiam.analysis.granulo_cupy, and vtk/mayavi inside pymiam.io and
        # pymiam.vizu: these must stay optional.
        'gpu': ['cupy'],
        'vizu': ['vtk', 'mayavi'],
    },
)