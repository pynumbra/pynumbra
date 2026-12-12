# SPDX-License-Identifier: Apache-2.0
"""Sphinx configuration for PyNumbra documentation."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent
REPO_ROOT = DOCS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
GENERATED_NB_DIR = DOCS_DIR / "_generated" / "notebooks"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pynumbra import __version__  # noqa: E402

# Stage canonical notebooks from examples/notebooks/ into gitignored docs/_generated/
GENERATED_NB_DIR.mkdir(parents=True, exist_ok=True)
for nb_file in sorted((REPO_ROOT / "examples" / "notebooks").glob("*.ipynb")):
    shutil.copy2(nb_file, GENERATED_NB_DIR / nb_file.name)

project = "PyNumbra"
author = "Amir Mina"
release = __version__
version = __version__
html_title = f"PyNumbra {release}"

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]

root_doc = "index"
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "adr/template.md",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "dollarmath",
    "tasklist",
]
myst_heading_anchors = 3
nb_execution_mode = "off"

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = True

autodoc_member_order = "bysource"
autodoc_typehints = "description"

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}

html_theme = "sphinx_book_theme"
html_static_path = ["_static"]
html_favicon = "_static/logo-mark.svg"
html_extra_path = ["CNAME"]
html_theme_options = {
    "logo": {
        "image_light": "_static/logo-light.svg",
        "image_dark": "_static/logo-dark.svg",
    },
    "repository_url": "https://github.com/pynumbra/pynumbra",
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_edit_page_button": False,
    "show_navbar_depth": 2,
    "home_page_in_toc": True,
}
