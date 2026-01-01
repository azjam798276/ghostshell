---
id: "openai_api_server_golden"
source_url: "https://github.com/bjj/exllamav2-openai-server"
source_repo: "bjj/exllamav2-openai-server"
tags: ["inference", "fastapi", "openai", "streaming", "sse"]
---

## Problem
Create an OpenAI-compatible inference server with SSE streaming.
- Implement /v1/chat/completions endpoint
- Support streaming and non-streaming responses
- Proper SSE formatting for OpenAI SDK compatibility
- Handle concurrent requests

## Solution
```python
# path: scripts/serve.py
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, AsyncIterator
import time
import uuid

app = FastAPI(title="Ghostshell API")


class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    temperature: float = 0.7
    max_tokens: int = 2048
    stream: bool = False


class ChatCompletionChunk(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: List[dict]


model_loader = None  # Global model


async def generate_stream(request: ChatCompletionRequest) -> AsyncIterator[str]:
    """Stream SSE-formatted chunks."""
    prompt = format_chat_prompt(request.messages)
    
    for token in model_loader.generate_stream(
        prompt=prompt,
        max_new_tokens=request.max_tokens,
        temperature=request.temperature,
    ):
        chunk = ChatCompletionChunk(
            id=f"chatcmpl-{uuid.uuid4().hex[:8]}",
            created=int(time.time()),
            model=request.model,
            choices=[{"index": 0, "delta": {"content": token}, "finish_reason": None}]
        )
        yield f"data: {chunk.model_dump_json()}\n\n"
    
    yield "data: [DONE]\n\n"


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """OpenAI-compatible chat endpoint."""
    if request.stream:
        return StreamingResponse(
            generate_stream(request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        )
    else:
        result = await generate_complete(request)
        return result


@app.get("/v1/models")
async def list_models():
    """List available models."""
    return {"object": "list", "data": [{"id": "ghostshell-12b", "object": "model"}]}


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}
```

## Key Techniques
- **SSE format**: `data: {json}\n\n` with `[DONE]` terminator for OpenAI SDK
- **Streaming response**: `text/event-stream` media type with no buffering
- **Pydantic models**: Type-safe request/response handling
- **Health endpoint**: For load balancer health checks
- **Nginx compatibility**: `X-Accel-Buffering: no` disables proxy buffering
