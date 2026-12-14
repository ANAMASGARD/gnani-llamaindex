from importlib import import_module
from importlib.metadata import version

from llama_index.core.voice_agents.base import BaseVoiceAgent


def test_package_import() -> None:
    assert import_module("llama_index.voice_agents.gnani") is not None


def test_distribution() -> None:
    assert version("llama-index-voice-agents-gnani")


def test_native_abstraction() -> None:
    assert isinstance(BaseVoiceAgent, type)
