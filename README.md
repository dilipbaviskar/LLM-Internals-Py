# llm-internals-python

This folder is a Python-based migration of the current TypeScript LLM internals demo.

The original app presents five interactive LLM-building demonstrations:

1. Simple pattern-matching chat
2. XOR neural net training
3. Byte-pair encoding (BPE) tokenizer
4. Skip-gram embedding training
5. GPT-style transformer training

The Python implementation keeps the same public concepts and event semantics in a lighter standard-library HTTP server.

## Environment

A virtual environment was created at:

`.venv/`

## Run

```powershell
.venv\Scripts\python.exe app.py
```

Or from the activated shell:

```powershell
python app.py
```
