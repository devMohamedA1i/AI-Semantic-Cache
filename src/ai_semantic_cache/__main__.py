"""Run the proxy with ``python -m ai_semantic_cache``."""

from __future__ import annotations

import uvicorn

from ai_semantic_cache.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "ai_semantic_cache.proxy:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
    )


if __name__ == "__main__":
    main()
