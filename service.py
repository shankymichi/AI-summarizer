import os
from collections.abc import Coroutine
from typing import Any, Protocol

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

DEFAULT_MODEL = "gpt-5.6-luna"
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash-lite"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

_default_provider: tuple[AsyncOpenAI, str, bool] | None = None


class Summarizer(Protocol):
    def __call__(self, ticket: str) -> Coroutine[Any, Any, str]: ...


def _get_default_provider() -> tuple[AsyncOpenAI, str, bool]:
    global _default_provider
    if _default_provider is not None:
        return _default_provider

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        _default_provider = (
            AsyncOpenAI(api_key=openai_key),
            os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
            False,
        )
    else:
        gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not gemini_key:
            raise RuntimeError(
                "Set OPENAI_API_KEY, GEMINI_API_KEY, or GOOGLE_API_KEY in the .env file"
            )

        _default_provider = (
            AsyncOpenAI(api_key=gemini_key, base_url=GEMINI_BASE_URL),
            os.getenv("GEMINI_MODEL", GEMINI_DEFAULT_MODEL),
            True,
        )

    return _default_provider


async def close_default_provider() -> None:
    global _default_provider
    if _default_provider is not None:
        await _default_provider[0].close()
        _default_provider = None


async def summarize_ticket(
    ticket: str,
    *,
    client: AsyncOpenAI | None = None,
    model: str | None = None,
) -> str:
    if client is not None:
        openai_client = client
        default_model = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
        use_gemini = False
    else:
        openai_client, default_model, use_gemini = _get_default_provider()

    selected_model = model or default_model

    prompt = f"Summarize this support ticket in 2 lines : \n\n{ticket}"

    if use_gemini:
        response = await openai_client.chat.completions.create(
            model=selected_model,
            messages=[{"role": "user", "content": prompt}],
        )
        output_text = response.choices[0].message.content
    else:
        response = await openai_client.responses.create(
            model=selected_model,
            input=prompt,
            store=False,
        )
        output_text = response.output_text

    if not output_text:
        raise RuntimeError("The summarization provider returned an empty summary")

    return output_text