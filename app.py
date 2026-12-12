"""POST /ask — прокси для OpenAI-совместимого Chat Completions API."""
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, field_validator


def setting(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Не задана переменная {name}")
    return value


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = setting("MODEL")
    base_url = setting("BASE_URL").rstrip("/")
    if not base_url.startswith(("https://", "http://")) or not httpx.URL(base_url).host:
        raise RuntimeError("Некорректный BASE_URL")
    async with httpx.AsyncClient(
        base_url=base_url + "/",
        headers={"Authorization": f"Bearer {setting('API_KEY')}"},
        timeout=httpx.Timeout(120, connect=10),
    ) as client:
        app.state.client = client
        yield


app = FastAPI(title="LLM proxy", lifespan=lifespan)


class Question(BaseModel):
    query: str = Field(min_length=1)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Пустой запрос")
        return value


class Answer(BaseModel):
    answer: str


@app.post("/ask")
async def ask(question: Question, request: Request) -> Answer:
    state = request.app.state
    try:
        response = await state.client.post(
            "chat/completions",
            json={
                "model": state.model,
                "messages": [{"role": "user", "content": question.query}],
                "stream": False,
            },
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty completion")
    except httpx.TimeoutException:
        raise HTTPException(504, "Истекло время ожидания модели") from None
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
        raise HTTPException(502, "Не удалось получить ответ модели") from None
    return Answer(answer=content)
