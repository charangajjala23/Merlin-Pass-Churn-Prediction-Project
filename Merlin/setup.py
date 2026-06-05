from setuptools import setup, find_packages

setup(
    name="merlin_churn",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "pandas>=1.5.0",
        "numpy>=1.22.0",
        "scikit-learn>=1.1.0",
        "xgboost>=1.6.0",
        "joblib>=1.2.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.12.0",
    ],
)
