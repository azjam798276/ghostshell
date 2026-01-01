---
id: "20260101_inference_server"
difficulty: "hard"
tags: ["inference", "exllamav3", "api", "server"]
tech_stack: "Python 3.10+, ExLlamaV3, FastAPI, Uvicorn"
---

# User Story
As an inference engineer, I want an OpenAI-compatible inference server, so users can query the distilled model with standard tooling.

# Context & Constraints
**Interface Requirements:**
```
POST /v1/chat/completions
Content-Type: application/json

{
  "model": "ghostshell-12b",
  "messages": [{"role": "user", "content": "..."}],
  "max_tokens": 4096,
  "stream": true
}
```

**Response Format:**
```json
{
  "id": "chatcmpl-xxx",
  "object": "chat.completion",
  "choices": [{
    "message": {"role": "assistant", "content": "..."},
    "finish_reason": "stop"
  }]
}
```

**Performance Thresholds:**
| Metric | Threshold |
|--------|-----------|
| First token latency | <500ms |
| Generation speed | >30 tok/s |
| Max context | 65,000 tokens |
| VRAM usage | <30GB |

# Acceptance Criteria
- [ ] **Load Model:** Load EXL2 model with Q4 KV cache
- [ ] **API Endpoint:** Implement `/v1/chat/completions`
- [ ] **Streaming:** Support SSE streaming responses
- [ ] **Chunked Prefill:** Prevent OOM on long prompts
- [ ] **Concurrent Requests:** Handle 4+ simultaneous requests
- [ ] **Health Check:** Implement `/health` endpoint
- [ ] **Metrics:** Export Prometheus metrics
