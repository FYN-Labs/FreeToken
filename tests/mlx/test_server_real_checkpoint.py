from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest


MODEL_ENV = "FREETOKEN_MLX_SMOKE_MODEL"
REQUEST_TIMEOUT_SECONDS = 180


def _free_loopback_port() -> int:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        return int(server.getsockname()[1])


def _request(url: str, *, token: str | None = None, payload=None):
    headers = {}
    data = None
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    return urllib.request.urlopen(
        urllib.request.Request(url, headers=headers, data=data),
        timeout=REQUEST_TIMEOUT_SECONDS,
    )


@pytest.mark.slow
@pytest.mark.needs_weights
def test_real_checkpoint_openai_server_auth_stream_and_shutdown():
    model = os.environ.get(MODEL_ENV)
    if not model:
        pytest.skip(f"set {MODEL_ENV} to an existing local MLX checkpoint")
    model_path = Path(model).expanduser().resolve(strict=True)
    if not model_path.is_dir():
        pytest.fail(f"{MODEL_ENV} is not a directory: {model_path}")

    token = "freetoken-local-smoke"
    alias = "freetoken-smoke"
    port = _free_loopback_port()
    command = [
        sys.executable,
        "-m",
        "freetoken.cli",
        "serve",
        "--runtime",
        "mlx",
        "--model",
        str(model_path),
        "--served-model-name",
        alias,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-tokens",
        "1",
        "--moe-cache-size",
        "4",
        "--quiet-cache",
    ]
    if memory_gb := os.environ.get("FREETOKEN_MLX_SMOKE_MEMORY_GB"):
        command.extend(("--memory-limit-gb", memory_gb))
    if headroom_gb := os.environ.get("FREETOKEN_MLX_SMOKE_SYSTEM_HEADROOM_GB"):
        command.extend(("--system-headroom-gb", headroom_gb))

    environment = os.environ.copy()
    environment["FREETOKEN_API_KEY"] = token
    process = subprocess.Popen(
        command,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if process.poll() is not None:
                stdout, stderr = process.communicate()
                pytest.fail(
                    f"MLX server exited during startup ({process.returncode})\n"
                    f"stdout:\n{stdout}\nstderr:\n{stderr}"
                )
            try:
                with _request(f"{base_url}/health") as response:
                    if json.load(response).get("status") == "ok":
                        break
            except (OSError, urllib.error.URLError):
                time.sleep(0.25)
        else:
            pytest.fail("MLX server did not become ready within 180 seconds")

        with pytest.raises(urllib.error.HTTPError) as unauthorized:
            _request(f"{base_url}/v1/models")
        assert unauthorized.value.code == 401

        with _request(f"{base_url}/v1/models", token=token) as response:
            models = json.load(response)
        assert [model["id"] for model in models["data"]] == [alias]

        payload = {
            "model": alias,
            "messages": [{"role": "user", "content": "Reply with OK"}],
            "max_tokens": 1,
            "stream": False,
        }
        with _request(
            f"{base_url}/v1/chat/completions", token=token, payload=payload,
        ) as response:
            completion = json.load(response)
        assert completion["model"] == alias
        assert completion["usage"]["completion_tokens"] == 1

        payload["stream"] = True
        with _request(
            f"{base_url}/v1/chat/completions", token=token, payload=payload,
        ) as response:
            stream = response.read().decode()
        assert "data: [DONE]" in stream
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)

    assert process.returncode is not None
