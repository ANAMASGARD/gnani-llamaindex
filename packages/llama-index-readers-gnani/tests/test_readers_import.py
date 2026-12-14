from importlib import import_module
from importlib.metadata import version

from llama_index.core.readers.base import BaseReader


def test_package_import() -> None:
    assert import_module("llama_index.readers.gnani") is not None


def test_distribution() -> None:
    assert version("llama-index-readers-gnani")


def test_native_abstraction() -> None:
    assert isinstance(BaseReader, type)
