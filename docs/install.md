# Install

## Requirements

- CUDA runtime: Linux x86_64, NVIDIA GPU, driver r580+ (CUDA 13)
- MLX runtime: Apple Silicon Mac running macOS
- Python >= 3.10, with [uv](https://docs.astral.sh/uv/) recommended (plain
  `pip` + `venv` works too)

## Method 1: Install from PyPI

```bash
uv venv && source .venv/bin/activate
uv pip install "freetoken[accel]"
```

CUDA kernels are JIT-compiled on first use, need a CUDA 13 toolkit with `nvcc` on PATH.

## Method 2: Install from source

```bash
git clone https://github.com/FlashML-org/FreeToken.git && cd FreeToken
uv venv && source .venv/bin/activate
uv pip install -e ".[accel]"
```

### Apple Silicon MLX runtime

The MLX runtime is currently installed from source. It does not install Torch,
CUDA, or compile the CUDA extensions on macOS:

```bash
git clone https://github.com/FlashML-org/FreeToken.git && cd FreeToken
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,mlx]"
```

The first MLX slice supports local `qwen2_moe` checkpoints and the text path of
indexed `qwen3_5_moe` JANG checkpoints. Batch size is one. Model identifiers do
not download automatically; pass an existing local snapshot directory.

Local generation:

```bash
ft generate --model /absolute/path/to/model \
  --prompt "Reply with OK" --max-tokens 8
```

Authenticated loopback server:

```bash
export FREETOKEN_API_KEY="$(openssl rand -hex 32)"
ft serve --runtime mlx --model /absolute/path/to/model \
  --served-model-name freetoken-mlx --host 127.0.0.1 --port 1919

curl http://127.0.0.1:1919/v1/models \
  -H "Authorization: Bearer $FREETOKEN_API_KEY"

curl http://127.0.0.1:1919/v1/chat/completions \
  -H "Authorization: Bearer $FREETOKEN_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"freetoken-mlx","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":8}'
```

The MLX server refuses non-loopback hosts. `/health` is open for process
liveness; every `/v1` route requires the bearer token.

## Verify the Linux NVIDIA CUDA runtime

```bash
source .venv/bin/activate
ft --version
ft serve --model ~/path/to/Qwen3.6-35B-A3B
curl http://127.0.0.1:1919/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.6-35B-A3B","messages":[{"role":"user","content":"hi"}]}'
```

## Verify the Apple Silicon MLX runtime

Use the authenticated loopback commands in the Apple Silicon section above.
The model alias in both the server command and request body must be exactly
`freetoken-mlx`. Intel Macs and Python processes running under Rosetta are not
supported; use a native arm64 Python process.

Then head to [quickstart.md](quickstart.md).
