"""Tiny helper to write .ipynb files from Python cell lists (keeps notebooks diff-friendly to edit)."""
from __future__ import annotations

import textwrap

import nbformat

REPO = "https://github.com/Eiman-j/genai-policy-assistant"
BRANCH = "main"
DEV_BRANCH = "claude/project-thread-vhd2ki"


def badge(path: str) -> str:
    url = f"https://colab.research.google.com/github/Eiman-j/genai-policy-assistant/blob/{BRANCH}/{path}"
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


def setup_cell(groups: tuple, use_drive: bool = True) -> str:
    return textwrap.dedent(f'''\
        # ▶ Run me first: get the code (on Colab) and install what this notebook needs. No edits needed.
        import os, sys, subprocess
        REPO = "{REPO}.git"
        DEV_BRANCH = "{DEV_BRANCH}"   # used automatically until the code is merged into main
        if "google.colab" in sys.modules:
            if not os.path.exists("/content/genai-policy-assistant"):
                subprocess.run(["git", "clone", "-q", REPO, "/content/genai-policy-assistant"], check=True)
            os.chdir("/content/genai-policy-assistant")
            if not os.path.exists("colab_setup.py"):  # main doesn't have the code yet -> use the dev branch
                subprocess.run(["git", "fetch", "-q", "origin", DEV_BRANCH], check=True)
                subprocess.run(["git", "checkout", "-q", "-B", DEV_BRANCH, "FETCH_HEAD"], check=True)
        else:  # local Jupyter: walk up to the repo root
            while not os.path.exists("colab_setup.py"):
                os.chdir("..")
        sys.path.insert(0, os.getcwd())
        from colab_setup import setup
        ENV = setup(groups={groups!r}, use_drive={use_drive})  # use_drive=True keeps artifacts in Google Drive
        ART = ENV["artifacts"]''')


def write(path: str, cells: list[tuple[str, str]]):
    nb = nbformat.v4.new_notebook()
    nb.metadata = {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}}
    for kind, src in cells:
        src = textwrap.dedent(src).strip("\n")
        nb.cells.append(nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src))
    nbformat.write(nb, path)
    print("wrote", path)
