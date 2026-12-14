import os
from typing import Any

from llama_index.llms.openai_like import OpenAILike
from pydantic import Field


class Gnani(OpenAILike):
    """Evon Chat Completions with LlamaIndex chat, streaming and function calls."""

    api_key: str | None = Field(default=None, exclude=True, repr=False)

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        model: str | None = None,
        context_window: int = 65_536,
        **kwargs: Any,
    ) -> None:
        key = api_key if api_key is not None else os.getenv("GNANI_API_KEY", "")
        if not key.strip():
            raise ValueError("Pass api_key or set GNANI_API_KEY")
        if not api_base:
            host = (os.getenv("GNANI_BASE_URL") or "https://api.vachana.ai").rstrip("/")
            api_base = host if host.endswith("/v1") else f"{host}/v1"

        super().__init__(
            model=model or os.getenv("GNANI_LLM_MODEL", "evon-v3.5"),
            api_key=key.strip(),
            api_base=api_base,
            context_window=context_window,
            is_chat_model=True,
            is_function_calling_model=True,
            **kwargs,
        )

    @classmethod
    def class_name(cls) -> str:
        return "Gnani"

    def _get_model_kwargs(self, **kwargs: Any) -> dict[str, Any]:
        params = super()._get_model_kwargs(**kwargs)
        # OpenAILike only forwards this constructor option for OpenAI reasoning models.
        if self.reasoning_effort is not None:
            params.setdefault("reasoning_effort", self.reasoning_effort)
        if (
            params.get("tool_choice") == "required"
            and len(params.get("tools") or []) != 1
        ):
            raise ValueError(
                "Evon requires exactly one tool for tool_choice='required'"
            )
        return params
