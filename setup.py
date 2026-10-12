# -*- coding=utf-8

from setuptools import setup

setup(
    name="pymiam",
    version="1.0",
    author="Jerome Lux",
    description="Python Module for Image Analysis and Manipulation",
    author_email="jerome.lux@univ-lr.fr",
    packages=["pymiam"],
    python_requires=">=3.9",
    install_requires=[
        "numpy",
        "scipy",
        "scikit-image",
        "h5py",
        "numba>=0.61",
    ],
    extras_require={
        # Optional heavy backends. cupy is imported lazily inside
        "gpu": ["cupy"],
        "vizu": ["vtk", "pyvista"],
    },
)
