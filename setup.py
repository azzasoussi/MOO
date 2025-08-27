from setuptools import setup, find_packages

setup(
    name="nsga_vrp",
    version="0.1",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "deap",
        "matplotlib",
        "pandas"
    ]
) 