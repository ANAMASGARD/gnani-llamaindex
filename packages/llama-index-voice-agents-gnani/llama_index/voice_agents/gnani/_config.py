import os


def credentials(api_key: str | None, base_url: str | None) -> tuple[str, str]:
    key = api_key if api_key is not None else os.getenv("GNANI_API_KEY", "")
    if not key.strip():
        raise ValueError("Pass api_key or set GNANI_API_KEY")
    host = base_url or os.getenv("GNANI_BASE_URL") or "https://api.vachana.ai"
    if not host.startswith(("https://", "http://")):
        raise ValueError("base_url must be an HTTP(S) origin")
    return key.strip(), host.rstrip("/")
