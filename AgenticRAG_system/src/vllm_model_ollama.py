import asyncio
import os
from typing import AsyncGenerator, List

import requests
from async_timeout import timeout


class ChatLLM:
    """Local Ollama chat wrapper used by the Agentic-RAG generation module."""

    def __init__(
        self,
        model: str = "qwen3.5:9b",
        temperature: float = 0.2,
        top_p: float = 0.8,
        max_tokens: int = 3072,
        base_url: str = "http://127.0.0.1:11434",
    ):
        self.model = os.environ.get("GENERATION_MODEL", model)
        self.temperature = float(os.environ.get("GENERATION_TEMPERATURE", temperature))
        self.top_p = float(os.environ.get("GENERATION_TOP_P", top_p))
        self.max_tokens = int(os.environ.get("GENERATION_MAX_TOKENS", max_tokens))
        self.base_url = os.environ.get("OLLAMA_BASE_URL", base_url).rstrip("/")
        self.chunk_size = 20
        self.delay = 0.01
        self._session = requests.Session()
        self._session.trust_env = False
        self.last_usage = {}
        self.usage_events = []
        self.failed_calls = 0
        self._window_start = 0
        self._window_failed = 0

    def begin_usage_window(self) -> None:
        self._window_start = len(self.usage_events)
        self._window_failed = self.failed_calls

    def usage_since_window(self) -> dict:
        events = self.usage_events[self._window_start:]
        return {
            "calls": len(events),
            "failed_calls": self.failed_calls - self._window_failed,
            "prompt_tokens": sum(int(event.get("prompt_tokens") or 0) for event in events),
            "completion_tokens": sum(int(event.get("completion_tokens") or 0) for event in events),
            "total_tokens": sum(int(event.get("total_tokens") or 0) for event in events),
        }

    def _chat(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "num_predict": self.max_tokens,
            },
        }
        try:
            response = self._session.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=180,
            )
            response.raise_for_status()
        except Exception:
            self.failed_calls += 1
            raise
        data = response.json()
        self.last_usage = {
            "prompt_tokens": int(data.get("prompt_eval_count") or 0),
            "completion_tokens": int(data.get("eval_count") or 0),
            "total_tokens": int(data.get("prompt_eval_count") or 0) + int(data.get("eval_count") or 0),
            "prompt_eval_duration_ns": int(data.get("prompt_eval_duration") or 0),
            "eval_duration_ns": int(data.get("eval_duration") or 0),
            "total_duration_ns": int(data.get("total_duration") or 0),
            "load_duration_ns": int(data.get("load_duration") or 0),
        }
        self.usage_events.append(self.last_usage)
        return (data.get("message") or {}).get("content", "").strip()

    def infer(self, prompts: List[str]) -> List[str]:
        return [self._chat(prompt) for prompt in prompts]

    def single_infer(self, prompt: str) -> str:
        return self._chat(prompt)

    async def stream_generate(
        self,
        prompt: str,
        history: str = "",
        timeout_seconds: int = 180,
    ) -> AsyncGenerator[str, None]:
        try:
            async with timeout(timeout_seconds):
                full_prompt = (
                    f"Conversation history:\n{history}\n\nCurrent question:\n{prompt}"
                    if history
                    else prompt
                )
                response = await asyncio.to_thread(self.single_infer, full_prompt)
                buffer = ""
                for char in response:
                    buffer += char
                    if len(buffer) >= self.chunk_size:
                        yield buffer
                        buffer = ""
                        await asyncio.sleep(self.delay)
                if buffer:
                    yield buffer
        except asyncio.TimeoutError:
            yield "\n[Generation timeout]"
        except Exception as exc:
            yield f"\n[Generation error: {exc}]"

    def set_generation_params(
        self,
        chunk_size: int = None,
        delay: float = None,
    ):
        if chunk_size is not None:
            self.chunk_size = chunk_size
        if delay is not None:
            self.delay = delay
