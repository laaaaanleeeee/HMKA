import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_BASE_URL = "https://api.vilao.ai/v1"
DEFAULT_MODEL = "jpt/gpt-5.6-luna"


class ChatLLM:
    """Client for any OpenAI-compatible chat completions API."""

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str | None = None,
        max_attempts: int = 3,
        timeout: float = 60.0,
    ) -> None:
        api_key = (os.getenv("LLM_API_KEY") or "").strip()

        if not api_key:
            raise ValueError("LLM_API_KEY is not set.")

        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")

        self.model_name = (
            model_name or os.getenv("LLM_MODEL") or DEFAULT_MODEL
        )

        # The SDK retries connection errors, 429 and 5xx with backoff.
        self.client = OpenAI(
            api_key=api_key,
            base_url=(
                base_url or os.getenv("LLM_BASE_URL") or DEFAULT_BASE_URL
            ),
            max_retries=max_attempts - 1,
            timeout=timeout,
        )

    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
        )

        answer = ""
        if response.choices:
            answer = (response.choices[0].message.content or "").strip()

        if not answer:
            raise RuntimeError("The LLM returned an empty response.")

        return answer
