# setup.py - Put this at the ROOT level of depression_rag_project
from setuptools import setup, find_packages
import os

def read_requirements():
    """Read requirements from requirements.txt"""
    try:
        with open('requirements.txt', 'r') as f:
            return [line.strip() for line in f if line.strip() and not line.startswith('#')]
    except FileNotFoundError:
        return []

setup(
    name="depression-rag-system",
    version="1.0.0",
    author="Mohd Ahad",
    author_email="mohdahad2807@gmail.com",
    description="RAG-Enhanced Depression Detection System with 66.7% F1-Score",
    long_description="""
    A novel approach combining Retrieval-Augmented Generation (RAG) with fine-tuned 
    language models for depression detection in text. Optimized for consumer hardware 
    (RTX 3050) using QLoRA fine-tuning. Achieved 66.7% F1-score with perfect precision.
    
    Features:
    - RAG-enhanced contextual analysis using psychology literature
    - Fine-tuned language model with LoRA
    - Advanced linguistic feature extraction
    - Real-time Streamlit demo
    - Complete research pipeline from data collection to evaluation
    """,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    install_requires=read_requirements(),
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science Apps",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Operating System :: OS Independent",
    ],
    entry_points={
        'console_scripts': [
            'depression-demo=demos.working_instant_demo:main',
            'depression-train=core.final_working_training:main',
        ],
    },
    project_urls={
        "Bug Reports": "https://github.com/yourusername/depression-rag-system/issues",
        "Source": "https://github.com/yourusername/depression-rag-system",
    },
)
