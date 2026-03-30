# Ollama Minutes Generation Setup

## Quick Start

### 1. Install Ollama

```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

### 2. Pull a Qwen Model

```bash
# Recommended: qwen:7b (7B parameters, ~4.5 GB VRAM)
ollama pull qwen:7b

# Or: qwen:14b (14B parameters, ~10 GB VRAM, higher quality)
ollama pull qwen:14b

# Or: other local models (mistral, llama2, neural-chat, etc.)
```

### 3. Run Ollama Server

```bash
ollama serve
# Runs on http://localhost:11434 by default
```

The server stays running in a separate terminal/process.

### 4. Configure auto_mom

Update `config.yaml`:

```yaml
minutes:
  provider: "ollama"
  ollama:
    url: "http://localhost:11434"
    model: "qwen:7b"
    max_tokens: 2000
    temperature: 0.3
    chunk_tokens: 3000
```

### 5. Run auto_mom

```bash
python main.py
# or
streamlit run ui/streamlit_app.py
```

When recording ends and you're prompted to generate minutes, the system will:
1. Get the transcript from the store
2. Chunk it (if > 3000 tokens)
3. Send each chunk to Ollama
4. Merge summaries into final minutes
5. Save to `meeting_minutes.md`

---

## Model Selection Guide

| Model | VRAM | Speed | Quality | Use Case |
|-------|------|-------|---------|----------|
| qwen:7b | ~4.5 GB | Fast | Good | Recommended for most |
| qwen:14b | ~10 GB | Slower | Excellent | High-quality minutes |
| mistral:7b | ~4.5 GB | Fast | Good | Alternative |
| neural-chat:7b | ~4.5 GB | Fast | Good | Chat-optimized |
| llama2:7b | ~4.5 GB | Fast | Good | General purpose |

---

## Troubleshooting

### "Connection refused" at localhost:11434

Make sure Ollama server is running:

```bash
ollama serve  # in separate terminal
```

### Model not found

Pull the model first:

```bash
ollama pull qwen:7b
```

### Slow generation

- Use a smaller model (qwen:7b instead of qwen:14b)
- Run Ollama on GPU (check ollama status)
- Reduce `max_tokens` in config

### Out of VRAM

Choose a smaller model or reduce token limits:

```yaml
ollama:
  model: "mistral:7b"  # smaller
  max_tokens: 1000     # lower
```

---

## API Details

Ollama exposes a REST API. The minutes generator sends:

```json
POST http://localhost:11434/api/generate
{
  "model": "qwen:7b",
  "prompt": "...transcript...",
  "stream": false,
  "temperature": 0.3
}
```

Response:

```json
{
  "response": "# Meeting Minutes\n\n...",
  "model": "qwen:7b",
  "created_at": "...",
  "done": true,
  "total_duration": 12345,
  "load_duration": 567,
  "prompt_eval_count": 800,
  "eval_count": 150,
  "eval_duration": 9876
}
```

See Ollama docs: https://github.com/ollama/ollama/blob/main/docs/api.md
