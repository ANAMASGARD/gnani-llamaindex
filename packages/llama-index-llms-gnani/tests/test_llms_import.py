from importlib import import_module
from importlib.metadata import version

from llama_index.llms.openai_like import OpenAILike


def test_package_import() -> None:
    assert import_module("llama_index.llms.gnani") is not None


def test_distribution() -> None:
    assert version("llama-index-llms-gnani")


def test_native_abstraction() -> None:
    assert isinstance(OpenAILike, type)
