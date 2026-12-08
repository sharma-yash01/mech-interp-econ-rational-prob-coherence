"""Package roots independent of process working directory."""
from pathlib import Path


def source_root():
    return Path(__file__).resolve().parents[2]


def package_root():
    return source_root().parent
