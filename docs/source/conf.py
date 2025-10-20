"""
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
