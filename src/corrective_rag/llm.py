import json
import os
import time
from pathlib import Path

from dotenv import dotenv_values
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import ValidationError

from .contracts import T, Usage


REPO = Path(__file__).resolve().parents[2]


def error_summary(exc: Exception) -> str:
    if type(exc) is ValueError:
        return str(exc)
    if isinstance(exc, ValidationError):
        return "Ответ не соответствует контракту данных."
    current = exc
    names = []
    details = []
    while current is not None and type(current).__name__ not in names:
        names.append(type(current).__name__)
        details.append(str(current).casefold())
        current = current.__cause__ or current.__context__
    message = " ".join(details)
    if "getaddrinfo" in message or "name resolution" in message or "connectionerror" in message:
        return "Сетевое соединение с Gemini недоступно."
    if "429" in message or "resource_exhausted" in message:
        return "Gemini API вернул 429 (исчерпана квота или превышен лимит частоты)."
    if "api_key_invalid" in message or "401" in message or "403" in message:
        return "Gemini API отклонил учётные данные или доступ."
    if "timeout" in message or "timed out" in message:
        return "Превышено время ожидания ответа."
    return f"Ошибка выполнения ({' / '.join(names)})."


class CallSpacing:
    def __init__(self, seconds: float):
        self.seconds = seconds
        self.last_started = None

    def wait(self):
        if self.last_started is not None:
            remaining = self.seconds - (time.monotonic() - self.last_started)
            if remaining > 0:
                time.sleep(remaining)
        self.last_started = time.monotonic()


class GeminiModel:
    def __init__(
        self, model: str | None = None, env_file: Path | None = None,
        spacing: CallSpacing | None = None,
    ):
        config = {}
        for path in (REPO.parent / ".env", REPO / ".env", env_file):
            if path is not None and path.is_file():
                config.update(dotenv_values(path))
        api_key = (
            os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
            or config.get("GOOGLE_API_KEY") or config.get("GEMINI_API_KEY")
        )
        if not api_key:
            raise ValueError("Укажите GOOGLE_API_KEY или GEMINI_API_KEY в окружении или .env.")
        self.name = model or os.getenv("GEMINI_MODEL") or config.get("GEMINI_MODEL") or "gemini-3.1-flash-lite"
        self.spacing = spacing if spacing is not None else CallSpacing(float(
            os.getenv("GEMINI_MIN_DELAY") or config.get("GEMINI_MIN_DELAY") or "4.4"
        ))
        if self.spacing.seconds < 0:
            raise ValueError("GEMINI_MIN_DELAY должен быть неотрицательным.")
        self.client = ChatGoogleGenerativeAI(
            model=self.name, google_api_key=api_key, temperature=0, timeout=45, max_retries=2,
        )
        self._usage = Usage()
        self._runnables = {}

    def generate(self, schema: type[T], instruction: str, data: dict) -> T:
        if schema not in self._runnables:
            self._runnables[schema] = self.client.with_structured_output(
                schema, method="json_schema", include_raw=True,
            )
        self.spacing.wait()
        self._usage.calls += 1
        response = self._runnables[schema].invoke([
            ("system", instruction),
            ("human", json.dumps(data, ensure_ascii=False)),
        ])
        usage = response["raw"].usage_metadata or {}
        if usage:
            self._usage.calls_with_usage += 1
            self._usage.input_tokens += usage.get("input_tokens", 0)
            self._usage.output_tokens += usage.get("output_tokens", 0)
            self._usage.total_tokens += usage.get("total_tokens", 0)
        if response["parsed"] is None:
            raise ValueError(f"Gemini не вернул корректный структурированный ответ {schema.__name__}.")
        return schema.model_validate(response["parsed"])

    def usage(self) -> Usage:
        return self._usage.model_copy()
