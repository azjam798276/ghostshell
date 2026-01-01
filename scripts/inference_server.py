import os
import time
import uuid
import asyncio
import json
from typing import List, Optional, Union, Literal
from contextlib import asynccontextmanager

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, PlainTextResponse
from pydantic import BaseModel, Field

# ExLlamaV2 Imports
try:
    from exllamav2 import (
        ExLlamaV2,
        ExLlamaV2Config,
        ExLlamaV2Cache,
        ExLlamaV2Cache_Q4,
        ExLlamaV2Tokenizer,
    )
    from exllamav2.generator import (
        ExLlamaV2DynamicGenerator,
        ExLlamaV2DynamicJob,
        ExLlamaV2Sampler,
    )
except ImportError:
    print("Error: ExLlamaV2 not found. Please install it.")
    exit(1)

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
MODEL_DIR = os.getenv("MODEL_DIR", "models/ghostshell-12b-exl2")
MAX_SEQ_LEN = int(os.getenv("MAX_SEQ_LEN", "65536"))
ROPE_SCALE = float(os.getenv("ROPE_SCALE", "1.0"))
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "8"))
CACHE_Q4 = os.getenv("CACHE_Q4", "true").lower() == "true"
GPU_SPLIT = os.getenv("GPU_SPLIT", None)

# -----------------------------------------------------------------------------
# Data Models (OpenAI Compatible)
# -----------------------------------------------------------------------------
class Message(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 1024
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0

class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: Message
    finish_reason: Optional[str] = None

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionResponseChoice]
    usage: Optional[dict] = None

class DeltaMessage(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None

class ChatCompletionStreamChoice(BaseModel):
    index: int
    delta: DeltaMessage
    finish_reason: Optional[str] = None

class ChatCompletionStreamResponse(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: List[ChatCompletionStreamChoice]

# -----------------------------------------------------------------------------
# Inference Engine
# -----------------------------------------------------------------------------
class InferenceEngine:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.cache = None
        self.generator = None

    def load_model(self):
        print(f"Loading model from {MODEL_DIR}...")
        
        config = ExLlamaV2Config(MODEL_DIR)
        config.max_seq_len = MAX_SEQ_LEN
        config.scale_pos_emb = ROPE_SCALE
        config.max_batch_size = MAX_BATCH_SIZE
        
        self.model = ExLlamaV2(config)
        
        split = None
        if GPU_SPLIT:
            split = [float(x) for x in GPU_SPLIT.split(",")]
            
        self.model.load(gpu_split=split)
        
        self.tokenizer = ExLlamaV2Tokenizer(config)
        
        if CACHE_Q4:
            print(f"Initializing Q4 Cache (Max Context: {MAX_SEQ_LEN})...")
            self.cache = ExLlamaV2Cache_Q4(
                self.model, 
                max_seq_len=MAX_SEQ_LEN, 
                lazy=True
            )
        else:
            print(f"Initializing FP16 Cache (Max Context: {MAX_SEQ_LEN})...")
            self.cache = ExLlamaV2Cache(
                self.model, 
                max_seq_len=MAX_SEQ_LEN, 
                lazy=True
            )
            
        self.generator = ExLlamaV2DynamicGenerator(
            model=self.model,
            cache=self.cache,
            tokenizer=self.tokenizer,
        )
        print("Model loaded successfully.")

    def get_metrics(self):
        if not self.model:
            return {}
        return {
            "max_seq_len": MAX_SEQ_LEN,
            "current_batch_size": self.cache.current_batch_size if self.cache else 0,
            "allocated_vram_gb": torch.cuda.memory_allocated() / 1024**3,
            "reserved_vram_gb": torch.cuda.memory_reserved() / 1024**3,
        }

engine = InferenceEngine()

# -----------------------------------------------------------------------------
# Background Worker
# -----------------------------------------------------------------------------
async def generator_worker():
    """Background task to pump the ExLlamaV2 generator."""
    print("Starting generator worker...")
    while True:
        if engine.generator:
            # Iterate returns list of results, but we access job state directly
            engine.generator.iterate()
            await asyncio.sleep(0.001)
        else:
            await asyncio.sleep(1)

# -----------------------------------------------------------------------------
# API Server
# -----------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    if os.path.exists(MODEL_DIR):
        try:
            engine.load_model()
        except Exception as e:
            print(f"Failed to load model: {e}")
    else:
        print(f"WARNING: Model directory {MODEL_DIR} not found. Starting in standby.")
        
    task = asyncio.create_task(generator_worker())
    yield
    # Shutdown
    task.cancel()
    if engine.generator:
        # engine.generator.close() # if available
        pass

app = FastAPI(title="Ghostshell Inference API", lifespan=lifespan)

def format_prompt(messages: List[Message]) -> str:
    # Simple ChatML formatting
    formatted = ""
    for msg in messages:
        if msg.role == "system":
            formatted += f"<|im_start|>system\n{msg.content}<|im_end|>\n"
        elif msg.role == "user":
            formatted += f"<|im_start|>user\n{msg.content}<|im_end|>\n"
        elif msg.role == "assistant":
            formatted += f"<|im_start|>assistant\n{msg.content}<|im_end|>\n"
    formatted += "<|im_start|>assistant\n"
    return formatted

@app.get("/health")
async def health():
    status = "ok" if engine.model else "loading"
    return {"status": status}

@app.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    if not engine.model:
        return ""
    
    m = engine.get_metrics()
    lines = []
    lines.append("# HELP inference_vram_allocated_gb VRAM allocated in GB")
    lines.append("# TYPE inference_vram_allocated_gb gauge")
    lines.append(f"inference_vram_allocated_gb {m.get('allocated_vram_gb', 0):.2f}")
    
    lines.append("# HELP inference_vram_reserved_gb VRAM reserved in GB")
    lines.append("# TYPE inference_vram_reserved_gb gauge")
    lines.append(f"inference_vram_reserved_gb {m.get('reserved_vram_gb', 0):.2f}")
    
    lines.append("# HELP inference_batch_size Current batch size")
    lines.append("# TYPE inference_batch_size gauge")
    lines.append(f"inference_batch_size {m.get('current_batch_size', 0)}")
    
    return "\n".join(lines)

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    if not engine.generator:
         raise HTTPException(status_code=503, detail="Model not loaded")

    req_id = f"chatcmpl-{uuid.uuid4().hex}"
    prompt = format_prompt(request.messages)
    
    input_ids = engine.tokenizer.encode(prompt)
    
    settings = ExLlamaV2Sampler.Settings()
    settings.temperature = request.temperature
    settings.top_p = request.top_p
    
    stop_conditions = [engine.tokenizer.eos_token_id]
    if request.stop:
        if isinstance(request.stop, str):
            stop_conditions.append(request.stop)
        else:
            stop_conditions.extend(request.stop)

    job = ExLlamaV2DynamicJob(
        input_ids=input_ids,
        max_new_tokens=request.max_tokens,
        gen_settings=settings,
        stop_conditions=stop_conditions,
        token_healing=True,
        identifier=req_id
    )
    
    engine.generator.enqueue(job)
    
    if request.stream:
        return StreamingResponse(
            event_stream_generator(job, req_id, request.model),
            media_type="text/event-stream"
        )
    else:
        while not job.is_finished:
            await asyncio.sleep(0.01)
        
        content = job.generated_text
        
        return ChatCompletionResponse(
            id=req_id,
            created=int(time.time()),
            model=request.model,
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=Message(role="assistant", content=content),
                    finish_reason="stop"
                )
            ],
            usage={"prompt_tokens": input_ids.shape[-1], "completion_tokens": job.generated_tokens}
        )

async def event_stream_generator(job: ExLlamaV2DynamicJob, req_id: str, model: str):
    current_pos = 0
    
    while not job.is_finished:
        text = job.generated_text
        if len(text) > current_pos:
            new_text = text[current_pos:]
            current_pos = len(text)
            
            chunk = ChatCompletionStreamResponse(
                id=req_id,
                created=int(time.time()),
                model=model,
                choices=[
                    ChatCompletionStreamChoice(
                        index=0,
                        delta=DeltaMessage(content=new_text),
                        finish_reason=None
                    )
                ]
            )
            yield f"data: {chunk.model_dump_json()}\n\n"
        await asyncio.sleep(0.01)
        
    # Flush remaining
    text = job.generated_text
    if len(text) > current_pos:
        new_text = text[current_pos:]
        chunk = ChatCompletionStreamResponse(
            id=req_id,
            created=int(time.time()),
            model=model,
            choices=[
                ChatCompletionStreamChoice(
                    index=0,
                    delta=DeltaMessage(content=new_text),
                    finish_reason=None
                )
            ]
        )
        yield f"data: {chunk.model_dump_json()}\n\n"
        
    # Stop
    chunk = ChatCompletionStreamResponse(
        id=req_id,
        created=int(time.time()),
        model=model,
        choices=[
            ChatCompletionStreamChoice(
                index=0,
                delta=DeltaMessage(),
                finish_reason="stop"
            )
        ]
    )
    yield f"data: {chunk.model_dump_json()}\n\n"
    yield "data: [DONE]\n\n"

if __name__ == "__main__":
    uvicorn.run(
        "inference_server:app", 
        host="0.0.0.0", 
        port=8000, 
        log_level="info"
    )