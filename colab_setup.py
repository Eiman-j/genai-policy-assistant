"""
Shared first-cell helper for every notebook.

- installs the packages a notebook needs (only on Colab, quietly)
- optionally mounts Google Drive so artifacts (index, adapter, results) survive the session
- reads the optional HF_TOKEN Colab secret
- returns the artifacts directory
"""
from __future__ import annotations

import os
import subprocess
import sys

IN_COLAB = "google.colab" in sys.modules

PACKAGES = {
    "base": ["matplotlib", "pandas"],
    "scrape": ["beautifulsoup4", "requests"],
    "rag": ["sentence-transformers>=3.0", "faiss-cpu", "rank_bm25", "transformers>=4.45", "accelerate>=0.33",
            "bitsandbytes>=0.43", "peft>=0.12"],
    "peft": ["transformers>=4.45", "accelerate>=0.33", "bitsandbytes>=0.43", "peft>=0.12", "trl>=0.11", "datasets"],
    "eval": ["bert-score"],
    "app": ["gradio>=4.40"],
}


def setup(groups=("base",), use_drive: bool = True) -> dict:
    root = os.path.dirname(os.path.abspath(__file__))
    if IN_COLAB:
        pkgs = sorted({p for g in groups for p in PACKAGES[g]})
        if pkgs:
            print("Installing:", " ".join(pkgs))
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    art = os.path.join(root, "artifacts")
    if IN_COLAB and use_drive:
        from google.colab import drive  # type: ignore

        drive.mount("/content/drive")
        art = "/content/drive/MyDrive/genai-policy-assistant/artifacts"
    os.makedirs(art, exist_ok=True)

    hf_token = os.environ.get("HF_TOKEN")
    if IN_COLAB:
        try:
            from google.colab import userdata  # type: ignore

            hf_token = userdata.get("HF_TOKEN")
        except Exception:  # secret not set or notebook access not granted - fine for public models
            hf_token = None
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        gpu = torch.cuda.get_device_name(0) if device == "cuda" else "none"
    except ImportError:
        device, gpu = "cpu", "none"
    print(f"root={root}\nartifacts={art}\ndevice={device} ({gpu})\nHF_TOKEN={'set' if hf_token else 'not set'}")
    return {"root": root, "artifacts": art, "hf_token": hf_token, "device": device}
