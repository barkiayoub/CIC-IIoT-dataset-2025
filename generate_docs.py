# Save this as generate_docs.py in your project root
import os
import subprocess
import sys
from pathlib import Path

def setup_docs_windows_fix():
    """Set up documentation with Windows compatibility fix."""
    
    docs_dir = Path("docs")
    docs_dir.mkdir(exist_ok=True)
    
    # Create source directory
    source_dir = docs_dir / "source"
    source_dir.mkdir(exist_ok=True)
    
    # Create conf.py with Windows-compatible configuration
    conf_content = '''"""
Configuration for ML Pipeline documentation.
"""
import os
import sys
sys.path.insert(0, os.path.abspath('..'))

project = 'ML Pipeline for CIC IIoT Dataset 2025'
copyright = '2025, BARKI Ayoub'
author = 'BARKI Ayoub'
release = '1.0'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx_autodoc_typehints',
    'autoapi.extension',
]

autoapi_type = 'python'
autoapi_dirs = ['../']
autoapi_root = 'api'
autoapi_keep_files = False

html_theme = 'sphinx_rtd_theme'
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

html_static_path = ['_static']
'''
    
    (source_dir / "conf.py").write_text(conf_content)
    
    # Create index.rst
    index_content = '''ML Pipeline for CIC IIoT Dataset 2025
=====================================

A complete machine learning pipeline for CIC IIoT Dataset 2025 with mixed data types support.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   api/mixed_data_ml_pipeline
   usage

Features
--------

* Automated preprocessing for numeric and categorical features
* Model comparison with LazyPredict
* Feature importance analysis
* Pipeline persistence

Quick Start
-----------

.. code-block:: python

   from mixed_data_ml_pipeline import main
   main()

API Reference
-------------

.. toctree::
   :maxdepth: 2

   api/mixed_data_ml_pipeline
'''
    (source_dir / "index.rst").write_text(index_content)
    
    # Create usage.rst
    usage_content = '''Usage Guide
===========

Basic Usage
-----------

1. Install dependencies:

.. code-block:: bash

   pip install lazypredict category_encoders joblib pandas numpy matplotlib seaborn scikit-learn

2. Run the pipeline:

.. code-block:: python

   from mixed_data_ml_pipeline import main
   main()

Configuration
-------------

Update the following variables in the script:

* ``target_column = 'your_target_column'``
* File path in ``load_and_explore_data()``

Advanced Features
-----------------

Model Comparison
~~~~~~~~~~~~~~~~

.. code-block:: python

   from mixed_data_ml_pipeline import run_lazypredict_comparison
   models_df, execution_time = run_lazypredict_comparison(X, y_encoded, preprocessor, 'classification')

Pipeline Persistence
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from mixed_data_ml_pipeline import save_pipeline, load_and_test_pipeline
   
   # Save
   save_pipeline(model, preprocessor, label_encoder, X, numeric_features, categorical_features, model_type, target_column, data.shape, training_time)
   
   # Load
   pipeline = load_and_test_pipeline('mixed_data_ml_pipeline.pkl')
'''
    (source_dir / "usage.rst").write_text(usage_content)
    
    print("Documentation setup complete!")

def build_docs():
    """Build the documentation."""
    os.chdir("docs")
    result = subprocess.run([sys.executable, "-m", "sphinx", "-b", "html", "source", "build"])
    os.chdir("..")
    return result.returncode

if __name__ == "__main__":
    print("Setting up documentation for ML Pipeline...")
    
    # Install required packages
    print("Installing documentation dependencies...")
    subprocess.run([sys.executable, "-m", "pip", "install", 
                   "sphinx", "sphinx-rtd-theme", "sphinx-autoapi", 
                   "sphinx-autodoc-typehints"])
    
    # Setup documentation
    setup_docs_windows_fix()
    
    # Build documentation
    print("Building documentation...")
    if build_docs() == 0:
        print("Documentation built successfully!")
        print("Open docs/build/index.html in your browser")
    else:
        print("Documentation build failed. Check the errors above.")