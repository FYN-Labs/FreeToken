"""Loopback-only OpenAI server adapter for the FreeToken MLX backend."""

from __future__ import annotations

import argparse
import hmac
import json
import os
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Sequence
from urllib.parse import unquote, urlsplit

from mlx_lm import server as mlx_server

from freetoken.mlx_backend import (
    _add_mlx_runtime_arguments,
    _resolve_profile_options,
    _select_residency,
    _validated_jang_reader,
    load_model_with_freetoken_cache,
)
from freetoken.server.api_models import ModelCard


LOOPBACK_HOST = "127.0.0.1"
DEFAULT_PORT = 1919
DEFAULT_SERVED_MODEL_NAME = "freetoken-mlx"
FREETOKEN_API_KEY_ENV = "FREETOKEN_API_KEY"


class ModelProvider(mlx_server.ModelProvider):
    """Expose one local FreeToken model through mlx_lm's provider seam."""

    def __init__(self, cli_args: argparse.Namespace):
        model_path = Path(cli_args.model).expanduser()
        if not model_path.is_dir():
            raise FileNotFoundError(
                f"local model directory does not exist: {cli_args.model}"
            )

        served_model_name = cli_args.served_model_name.strip()
        if not served_model_name:
            raise ValueError("--served-model-name cannot be empty")

        self.cli_args = cli_args
        self.cli_args.served_model_name = served_model_name
        self.served_model_name = served_model_name
        self.model_path = str(model_path.resolve())
        self.model_key = None
        self.model = None
        self.tokenizer = None
        self.draft_model = None
        self.is_batchable = False
        self._model_map = {
            "default_model": self.model_path,
            served_model_name: self.model_path,
        }

    def _load(self) -> None:
        eval_interval, grouped_gemv, async_overlap = _resolve_profile_options(
            profile=self.cli_args.profile,
            eval_interval=self.cli_args.eval_interval,
            grouped_gemv=self.cli_args.grouped_gemv,
            async_overlap=self.cli_args.async_overlap,
        )
        model_path = Path(self.model_path)
        config = json.loads((model_path / "config.json").read_text())
        expert_reader = _validated_jang_reader(model_path, config)

        residency = _select_residency(
            self.cli_args,
            model_path,
            None,
            mlx_server.mx,
            expert_reader=expert_reader,
        )
        self.residency = residency
        loaded = load_model_with_freetoken_cache(
            self.model_path,
            self.cli_args.moe_cache_size,
            verbose=not self.cli_args.quiet_cache,
            memory_limit_gb=residency["memory_limit_bytes"] / (1 << 30),
            allocator_cache_mb=self.cli_args.allocator_cache_mb,
            shard_cache_size=self.cli_args.shard_cache_size,
            eval_interval=eval_interval,
            profile=self.cli_args.profile,
            detailed_timing=self.cli_args.detailed_timing,
            grouped_gemv=grouped_gemv,
            async_overlap=async_overlap,
            cache_policy=self.cli_args.cache_policy,
            expert_cache_budget_bytes=residency[
                "offload_expert_cache_budget_bytes"
            ],
            expert_reader=expert_reader,
        )
        self.model = loaded[2]
        self.tokenizer = loaded[3]
        self.model_key = (self.model_path, None, None)
        self.is_batchable = False

    def load_default(self) -> None:
        self.load(self.served_model_name)

    def load(
        self,
        model_path: str,
        adapter_path: str | None = None,
        draft_model_path: str | None = None,
    ):
        if model_path not in self._model_map:
            raise ValueError(f"model {model_path!r} is not served")
        if adapter_path is not None:
            raise ValueError("MLX server adapters are not supported")
        if draft_model_path not in (None, "default_model"):
            raise ValueError("MLX server draft models are not supported")

        model_key = (self._model_map[model_path], None, None)
        if self.model_key != model_key:
            self._load()
        return self.model, self.tokenizer


class APIHandler(mlx_server.APIHandler):
    """Require the environment bearer token and hide the Hugging Face cache."""

    def _request_path(self) -> str:
        return urlsplit(self.path).path

    def _is_protected_request(self) -> bool:
        return self._request_path() != "/health"

    def _send_json(
        self, status_code: int, payload: object, *, bearer: bool = False
    ) -> None:
        response = json.dumps(payload).encode()
        self._set_completion_headers(status_code)
        if bearer:
            self.send_header("WWW-Authenticate", "Bearer")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)
        self.wfile.flush()

    def _authorize_request(self) -> bool:
        if not self._is_protected_request():
            return True
        api_key = os.environ.get(FREETOKEN_API_KEY_ENV)
        authorization = self.headers.get("Authorization", "")
        if api_key and hmac.compare_digest(authorization, f"Bearer {api_key}"):
            return True
        self._send_json(401, {"error": "Unauthorized"}, bearer=True)
        return False

    def _authorize_if_needed(self) -> bool:
        if getattr(self, "_freetoken_authorized", False):
            return True
        return self._authorize_request()

    def parse_request(self) -> bool:
        """Authenticate before dispatch, including methods added by mlx-lm."""

        if not super().parse_request():
            return False
        if not self._authorize_request():
            return False
        self._freetoken_authorized = True
        return True

    def _validate_json_body_without_logging(self) -> bool:
        """Reject malformed JSON before mlx-lm can log the private raw body."""

        content_length = self.headers.get("Content-Length")
        if content_length is None:
            return True
        try:
            length = int(content_length)
        except ValueError:
            return True
        if length < 0:
            self._send_json(400, {"error": "Invalid Content-Length header"})
            return False

        raw_body = self.rfile.read(length)
        try:
            body = json.loads(raw_body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Invalid JSON in request body"})
            return False
        if not isinstance(body, dict):
            self._send_json(400, {"error": "Request should be a JSON dictionary"})
            return False

        self.rfile = BytesIO(raw_body)
        return True

    def do_OPTIONS(self):
        if self._authorize_if_needed():
            super().do_OPTIONS()

    def do_POST(self):
        if not self._authorize_if_needed():
            return
        path = self._request_path()
        if path == "/chat/completions":
            self._send_json(404, {"error": "Not Found"})
            return
        if path in ("/v1/completions", "/v1/chat/completions"):
            if not self._validate_json_body_without_logging():
                return
        super().do_POST()

    def do_GET(self):
        if not self._authorize_if_needed():
            return
        path = self._request_path()
        if path == "/v1/models":
            self.handle_models_request()
            return
        if path.startswith("/v1/models/"):
            self.handle_model_retrieve(path)
            return
        super().do_GET()

    def _model_payload(self) -> dict[str, object]:
        model_name = self.response_generator.cli_args.served_model_name
        return ModelCard(
            id=model_name,
            root=model_name,
            created=self.created,
        ).model_dump(exclude_none=True)

    def handle_models_request(self) -> None:
        self._send_json(
            200,
            {
                "object": "list",
                "data": [self._model_payload()],
            },
        )

    def handle_model_retrieve(self, path: str) -> None:
        requested_model = unquote(path.removeprefix("/v1/models/"))
        model_name = self.response_generator.cli_args.served_model_name
        if requested_model != model_name:
            self._send_json(404, {"error": "Model not found"})
            return
        self._send_json(200, self._model_payload())


class CooperativeResponseGenerator(mlx_server.ResponseGenerator):
    """Stop active request contexts before waiting for mlx-lm's worker."""

    def __init__(self, model_provider, prompt_cache):
        self._active_context_lock = Lock()
        self._active_contexts = {}
        self._shutting_down = False
        super().__init__(model_provider, prompt_cache)

    def generate(self, request, generation_args, progress_callback=None):
        context, responses = super().generate(
            request, generation_args, progress_callback,
        )
        with self._active_context_lock:
            if self._shutting_down:
                stop_now = True
            else:
                self._active_contexts[id(context)] = context
                stop_now = False
        if stop_now:
            context.stop()

        def tracked_responses():
            try:
                yield from responses
            finally:
                with self._active_context_lock:
                    self._active_contexts.pop(id(context), None)

        return context, tracked_responses()

    def stop_and_join(self):
        with self._active_context_lock:
            self._shutting_down = True
            contexts = tuple(self._active_contexts.values())
        for context in contexts:
            context.stop()
        super().stop_and_join()
        with self._active_context_lock:
            self._active_contexts.clear()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m freetoken.mlx_server",
        description="Serve one local FreeToken MLX model through mlx_lm.server.",
    )
    _add_mlx_runtime_arguments(parser)
    parser.add_argument(
        "--served-model-name",
        default=DEFAULT_SERVED_MODEL_NAME,
        help=f"stable API model id (default: {DEFAULT_SERVED_MODEL_NAME})",
    )
    parser.add_argument("--host", default=LOOPBACK_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--prompt-cache-size", type=int, default=1)
    parser.set_defaults(
        adapter_path=None,
        allowed_origins=[],
        chat_template="",
        chat_template_args={},
        decode_concurrency=32,
        draft_model=None,
        min_p=0.0,
        num_draft_tokens=0,
        pipeline=False,
        residency="offload",
        prefill_step_size=2048,
        prompt_cache_bytes=None,
        prompt_concurrency=8,
        temp=0.0,
        top_k=0,
        top_p=1.0,
        trust_remote_code=False,
        use_default_chat_template=False,
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.host != LOOPBACK_HOST:
        raise ValueError(f"MLX server host must be exactly {LOOPBACK_HOST}")
    if not 1 <= args.port <= 65535:
        raise ValueError("--port must be between 1 and 65535")
    if args.moe_cache_size < 1:
        raise ValueError("--moe-cache-size must be at least 1")
    if args.allocator_cache_mb < 0:
        raise ValueError("--allocator-cache-mb cannot be negative")
    if args.system_headroom_gb < 0:
        raise ValueError("--system-headroom-gb cannot be negative")
    if args.shard_cache_size is not None and args.shard_cache_size < 0:
        raise ValueError("--shard-cache-size cannot be negative")
    if args.eval_interval < 1:
        raise ValueError("--eval-interval must be at least 1")
    if args.max_tokens < 1:
        raise ValueError("--max-tokens must be at least 1")
    if args.prompt_cache_size < 1:
        raise ValueError("--prompt-cache-size must be at least 1")


def run(args: argparse.Namespace) -> None:
    """Start mlx_lm's generator and HTTP server with FreeToken seams."""

    _validate_args(args)
    if not os.environ.get(FREETOKEN_API_KEY_ENV):
        raise RuntimeError(f"{FREETOKEN_API_KEY_ENV} must be set")

    model_provider = ModelProvider(args)
    # Bind the port only after model and tokenizer validation succeeds. An
    # authenticated /v1/models response is therefore a real readiness proof.
    model_provider.load_default()
    group = mlx_server.mx.distributed.init()
    prompt_cache = mlx_server.LRUPromptCache(args.prompt_cache_size)
    response_generator = CooperativeResponseGenerator(model_provider, prompt_cache)
    try:
        if group.rank() == 0:
            mlx_server._run_http_server(
                args.host,
                args.port,
                response_generator,
                handler_class=APIHandler,
            )
        else:
            response_generator.join()
    finally:
        response_generator.stop_and_join()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "APIHandler",
    "DEFAULT_PORT",
    "DEFAULT_SERVED_MODEL_NAME",
    "FREETOKEN_API_KEY_ENV",
    "LOOPBACK_HOST",
    "ModelProvider",
    "build_parser",
    "main",
    "run",
]
