from setuptools import setup, find_packages

setup(
name="NeuroDecode",
version="1.0.0",
author="Your Name",
description="EEG Signal Classification Using CNN and Transformer Networks",
packages=find_packages(),
install_requires=[
"numpy",
"pandas",
"matplotlib",
"seaborn",
"scikit-learn",
"tensorflow",
"keras",
"scipy",
"mne",
"joblib"
],
)
