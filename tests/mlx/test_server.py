from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from io import BytesIO
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("mlx_lm.server", reason="MLX server tests require freetoken[mlx]")

from mlx_lm import server as mlx_server

from freetoken.mlx_server import (
    APIHandler,
    CooperativeResponseGenerator,
    DEFAULT_SERVED_MODEL_NAME,
    ModelProvider,
    build_parser,
    run,
)


def _handler(path: str, authorization: str | None = None) -> APIHandler:
    handler = object.__new__(APIHandler)
    handler.path = path
    handler.headers = {}
    if authorization is not None:
        handler.headers["Authorization"] = authorization
    handler.created = 123
    handler.response_generator = SimpleNamespace(
        cli_args=SimpleNamespace(served_model_name="ornith-pinned")
    )
    handler.wfile = BytesIO()
    handler._set_completion_headers = Mock()
    handler.send_header = Mock()
    handler.end_headers = Mock()
    return handler


def _request(url: str, *, api_key: str | None = None, method: str = "GET"):
    headers = {}
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"
    return urlopen(Request(url, headers=headers, method=method), timeout=2)


class APIHandlerTest(unittest.TestCase):
    def test_all_supported_v1_methods_require_exact_bearer_token(self):
        for method_name in ("do_GET", "do_POST", "do_OPTIONS"):
            with self.subTest(method=method_name):
                handler = _handler("/v1/chat/completions")
                with (
                    patch.dict("os.environ", {"FREETOKEN_API_KEY": "test-key"}),
                    patch.object(mlx_server.APIHandler, method_name) as parent,
                ):
                    getattr(handler, method_name)()
                handler._set_completion_headers.assert_called_once_with(401)
                parent.assert_not_called()
                self.assertEqual(
                    json.loads(handler.wfile.getvalue()), {"error": "Unauthorized"}
                )

        handler = _handler(
            "/v1/chat/completions", authorization="Bearer test-key"
        )
        with (
            patch.dict("os.environ", {"FREETOKEN_API_KEY": "test-key"}),
            patch.object(mlx_server.APIHandler, "do_POST") as parent,
        ):
            handler.do_POST()
        parent.assert_called_once_with()
        handler._set_completion_headers.assert_not_called()

    def test_health_remains_open(self):
        handler = _handler("/health")
        with (
            patch.dict("os.environ", {}, clear=True),
            patch.object(mlx_server.APIHandler, "do_GET") as parent,
        ):
            handler.do_GET()
        parent.assert_called_once_with()
        handler._set_completion_headers.assert_not_called()

    def test_every_non_health_path_requires_authentication(self):
        for path in ("/future", "/metrics", "/chat/completions"):
            with self.subTest(path=path):
                handler = _handler(path)
                with (
                    patch.dict("os.environ", {"FREETOKEN_API_KEY": "test-key"}),
                    patch.object(mlx_server.APIHandler, "do_GET") as parent,
                ):
                    handler.do_GET()
                handler._set_completion_headers.assert_called_once_with(401)
                parent.assert_not_called()

    def test_unversioned_upstream_completion_alias_is_closed(self):
        handler = _handler(
            "/chat/completions", authorization="Bearer test-key",
        )
        with (
            patch.dict("os.environ", {"FREETOKEN_API_KEY": "test-key"}),
            patch.object(mlx_server.APIHandler, "do_POST") as parent,
        ):
            handler.do_POST()
        parent.assert_not_called()
        handler._set_completion_headers.assert_called_once_with(404)
        self.assertEqual(
            json.loads(handler.wfile.getvalue()), {"error": "Not Found"},
        )

    def test_models_returns_only_configured_alias_without_cache_scan(self):
        handler = _handler(
            "/v1/models?ignored=true", authorization="Bearer test-key"
        )
        with (
            patch.dict("os.environ", {"FREETOKEN_API_KEY": "test-key"}),
            patch.object(
                mlx_server, "scan_cache_dir", side_effect=AssertionError("cache scan")
            ) as cache_scan,
        ):
            handler.do_GET()
        cache_scan.assert_not_called()
        handler._set_completion_headers.assert_called_once_with(200)
        self.assertEqual(
            json.loads(handler.wfile.getvalue()),
            {
                "object": "list",
                "data": [
                    {
                        "id": "ornith-pinned",
                        "object": "model",
                        "created": 123,
                        "owned_by": "FreeToken",
                        "root": "ornith-pinned",
                    }
                ],
            },
        )

    def test_model_retrieve_returns_one_exact_model_or_not_found(self):
        handler = _handler(
            "/v1/models/ornith-pinned", authorization="Bearer test-key"
        )
        with patch.dict("os.environ", {"FREETOKEN_API_KEY": "test-key"}):
            handler.do_GET()
        handler._set_completion_headers.assert_called_once_with(200)
        self.assertEqual(
            json.loads(handler.wfile.getvalue()),
            {
                "id": "ornith-pinned",
                "object": "model",
                "created": 123,
                "owned_by": "FreeToken",
                "root": "ornith-pinned",
            },
        )

        handler = _handler(
            "/v1/models/not-served", authorization="Bearer test-key"
        )
        with patch.dict("os.environ", {"FREETOKEN_API_KEY": "test-key"}):
            handler.do_GET()
        handler._set_completion_headers.assert_called_once_with(404)
        self.assertEqual(
            json.loads(handler.wfile.getvalue()), {"error": "Model not found"}
        )

    def test_malformed_json_is_rejected_without_logging_the_body(self):
        raw_body = b'{"private_prompt":'
        handler = _handler(
            "/v1/chat/completions", authorization="Bearer test-key"
        )
        handler.headers["Content-Length"] = str(len(raw_body))
        handler.rfile = BytesIO(raw_body)
        with (
            patch.dict("os.environ", {"FREETOKEN_API_KEY": "test-key"}),
            patch.object(mlx_server.APIHandler, "do_POST") as parent,
            patch("logging.error") as error_log,
        ):
            handler.do_POST()
        parent.assert_not_called()
        error_log.assert_not_called()
        handler._set_completion_headers.assert_called_once_with(400)
        self.assertEqual(
            json.loads(handler.wfile.getvalue()),
            {"error": "Invalid JSON in request body"},
        )


class SocketAuthTest(unittest.TestCase):
    def setUp(self):
        response_generator = SimpleNamespace(
            cli_args=SimpleNamespace(
                allowed_origins=[], served_model_name="ornith-pinned"
            )
        )

        def handler(*args, **kwargs):
            return APIHandler(
                response_generator,
                system_fingerprint="test",
                *args,
                **kwargs,
            )

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.base_url = f"http://{host}:{port}"
        self.env = patch.dict("os.environ", {"FREETOKEN_API_KEY": "socket-key"})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_real_socket_auth_health_models_and_future_method_boundary(self):
        with _request(f"{self.base_url}/health") as response:
            self.assertEqual(response.status, 200)

        for path, method in (("/v1/models", "GET"), ("/future", "PATCH")):
            with self.subTest(path=path, method=method):
                with self.assertRaises(HTTPError) as raised:
                    _request(f"{self.base_url}{path}", method=method)
                self.assertEqual(raised.exception.code, 401)

        with _request(
            f"{self.base_url}/v1/models/ornith-pinned", api_key="socket-key"
        ) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(json.load(response)["id"], "ornith-pinned")

        with self.assertRaises(HTTPError) as raised:
            _request(
                f"{self.base_url}/v1/models/not-served", api_key="socket-key"
            )
        self.assertEqual(raised.exception.code, 404)


class ModelProviderTest(unittest.TestCase):
    def test_maps_only_alias_and_default_to_local_freetoken_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(
                json.dumps({"model_type": "qwen2_moe"})
            )
            args = build_parser().parse_args(
                [
                    "--model",
                    directory,
                    "--served-model-name",
                    "ornith-pinned",
                ]
            )
            model = object()
            tokenizer = object()
            loaded = (object(), object(), model, tokenizer, object(), 1, object(), {})
            residency = {
                "memory_limit_bytes": 4 << 30,
                "offload_expert_cache_budget_bytes": 256 << 20,
            }
            expert_reader = object()
            with (
                patch(
                    "freetoken.mlx_server._validated_jang_reader",
                    return_value=expert_reader,
                ) as validate_reader,
                patch(
                    "freetoken.mlx_server._select_residency",
                    return_value=residency,
                ) as select_residency,
                patch(
                    "freetoken.mlx_server.load_model_with_freetoken_cache",
                    return_value=loaded,
                ) as load_model,
            ):
                provider = ModelProvider(args)
                self.assertEqual(provider.load("ornith-pinned"), (model, tokenizer))
                self.assertEqual(provider.load("default_model"), (model, tokenizer))

            self.assertFalse(provider.is_batchable)
            validate_reader.assert_called_once()
            select_residency.assert_called_once_with(
                args,
                Path(directory).resolve(),
                None,
                mlx_server.mx,
                expert_reader=expert_reader,
            )
            load_model.assert_called_once()
            self.assertEqual(load_model.call_args.args, (str(Path(directory).resolve()), 4))
            self.assertEqual(load_model.call_args.kwargs["memory_limit_gb"], 4.0)
            self.assertEqual(
                load_model.call_args.kwargs["expert_cache_budget_bytes"],
                256 << 20,
            )
            self.assertIs(
                load_model.call_args.kwargs["expert_reader"], expert_reader,
            )
            with self.assertRaisesRegex(ValueError, "is not served"):
                provider.load(str(Path(directory).resolve()))


class ServerEntryPointTest(unittest.TestCase):
    def test_parser_defaults_to_loopback_and_stable_model_name(self):
        args = build_parser().parse_args(["--model", "/local/model"])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.served_model_name, DEFAULT_SERVED_MODEL_NAME)

    def test_run_refuses_every_non_exact_loopback_host_before_startup(self):
        for host in ("localhost", "0.0.0.0", "::1"):
            with self.subTest(host=host):
                args = build_parser().parse_args(
                    ["--model", "/does/not/matter", "--host", host]
                )
                with (
                    patch.dict(
                        "os.environ", {"FREETOKEN_API_KEY": "test-key"}
                    ),
                    patch.object(mlx_server, "_run_http_server") as start_server,
                ):
                    with self.assertRaisesRegex(ValueError, "exactly 127.0.0.1"):
                        run(args)
                start_server.assert_not_called()

    def test_run_uses_mlx_lm_server_with_the_freetoken_handler(self):
        args = build_parser().parse_args(["--model", "/local/model"])
        provider = Mock()
        prompt_cache = object()
        response_generator = Mock()
        group = SimpleNamespace(rank=Mock(return_value=0))
        with (
            patch.dict("os.environ", {"FREETOKEN_API_KEY": "test-key"}),
            patch("freetoken.mlx_server.ModelProvider", return_value=provider),
            patch.object(mlx_server.mx.distributed, "init", return_value=group),
            patch.object(
                mlx_server, "LRUPromptCache", return_value=prompt_cache
            ) as cache_factory,
            patch(
                "freetoken.mlx_server.CooperativeResponseGenerator",
                return_value=response_generator,
            ) as generator_factory,
            patch.object(mlx_server, "_run_http_server") as start_server,
        ):
            run(args)

        provider.load_default.assert_called_once_with()
        cache_factory.assert_called_once_with(1)
        generator_factory.assert_called_once_with(provider, prompt_cache)
        start_server.assert_called_once_with(
            "127.0.0.1",
            1919,
            response_generator,
            handler_class=APIHandler,
        )
        response_generator.stop_and_join.assert_called_once_with()

    def test_port_bind_failure_stops_the_real_generator_thread(self):
        script = """
from types import SimpleNamespace
from unittest.mock import patch
from freetoken.mlx_server import build_parser, run
from mlx_lm import server as mlx_server

args = build_parser().parse_args(["--model", "/mock/model"])
provider = SimpleNamespace(cli_args=args, load_default=lambda: None)
group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
with (
    patch("freetoken.mlx_server.ModelProvider", return_value=provider),
    patch.object(mlx_server.mx.distributed, "init", return_value=group),
    patch.object(mlx_server, "_run_http_server", side_effect=OSError("bind failed")),
):
    try:
        run(args)
    except OSError as error:
        if str(error) != "bind failed":
            raise
    else:
        raise AssertionError("bind failure was swallowed")
"""
        env = os.environ.copy()
        env["FREETOKEN_API_KEY"] = "test-key"
        subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            env=env,
            timeout=15,
        )


class CooperativeResponseGeneratorTest(unittest.TestCase):
    @staticmethod
    def make_generator() -> CooperativeResponseGenerator:
        generator = object.__new__(CooperativeResponseGenerator)
        generator._active_context_lock = threading.Lock()
        generator._active_contexts = {}
        generator._shutting_down = False
        return generator

    def test_generate_tracks_context_until_response_iterator_closes(self):
        generator = self.make_generator()
        context = Mock()
        with patch.object(
            mlx_server.ResponseGenerator,
            "generate",
            return_value=(context, iter(("one", "two"))),
        ):
            returned_context, responses = generator.generate(object(), object())
            self.assertIs(returned_context, context)
            self.assertIn(id(context), generator._active_contexts)
            self.assertEqual(list(responses), ["one", "two"])
        self.assertNotIn(id(context), generator._active_contexts)

    def test_shutdown_stops_active_context_before_joining_blocked_generation(self):
        generator = self.make_generator()
        released = threading.Event()
        context = Mock()
        context.stop.side_effect = released.set
        generator._active_contexts[id(context)] = context
        generator._stop = False
        generator._generation_thread = threading.Thread(target=released.wait)
        generator._generation_thread.start()

        shutdown = threading.Thread(target=generator.stop_and_join)
        shutdown.start()
        shutdown.join(timeout=2)
        if shutdown.is_alive():
            released.set()
            shutdown.join(timeout=2)
            self.fail("shutdown joined before stopping the active generation context")

        context.stop.assert_called_once_with()
        self.assertTrue(generator._stop)
        self.assertFalse(generator._generation_thread.is_alive())
        self.assertEqual(generator._active_contexts, {})


if __name__ == "__main__":
    unittest.main()
