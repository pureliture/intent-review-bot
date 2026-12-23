from __future__ import annotations

import importlib.util
import json
import io
import http.client
import threading
from copy import deepcopy
from pathlib import Path
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request

import pytest


def _proxy_module():
    path = Path(__file__).resolve().parents[2] / "deploy" / "agent-sandbox" / "llm_proxy.py"
    spec = importlib.util.spec_from_file_location("agent_llm_proxy", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_proxy_route_model_budget_and_output_clamp():
    proxy = _proxy_module()
    state = proxy.ProxyState("stealth/crouton-alpha", 1, 2048)
    denied, _ = proxy.authorize_request("/v1/embeddings", {"model": "stealth/crouton-alpha"}, state)
    assert denied == 403
    denied, _ = proxy.authorize_request("/v1/chat/completions", {"model": "other/model"}, state)
    assert denied == 403

    payload = {"model": "stealth/crouton-alpha", "max_tokens": 9000, "max_completion_tokens": 9000}
    allowed, bounded = proxy.authorize_request("/v1/chat/completions", payload, state)
    assert allowed == 200
    assert bounded["max_tokens"] == bounded["max_completion_tokens"] == 2048
    exhausted, _ = proxy.authorize_request("/v1/chat/completions",
        deepcopy({"model": "stealth/crouton-alpha", "max_tokens": 1}), state)
    assert exhausted == 429


def test_proxy_adds_a_ceiling_when_request_omits_max_tokens():
    proxy = _proxy_module()
    state = proxy.ProxyState("stealth/crouton-alpha", 2, 1024)
    allowed, payload = proxy.authorize_request("/v1/chat/completions",
        {"model": "stealth/crouton-alpha"}, state)
    assert allowed == 200 and payload["max_tokens"] == 1024
    assert payload["usage"] == {"include": True}


def test_total_output_budget_reserves_inflight_calls_and_refunds_known_usage():
    proxy = _proxy_module()
    state = proxy.ProxyState("model", 10, 4096, max_total_output_tokens=5000)
    status, payload = proxy.authorize_request("/v1/chat/completions", {"model": "model"}, state)
    assert status == 200 and payload["max_tokens"] == 4096
    # A concurrent attempt cannot spend the tokens reserved by the first request.
    status, payload = proxy.authorize_request("/v1/chat/completions", {"model": "model"}, state)
    assert status == 200 and payload["max_tokens"] == 904
    assert proxy.authorize_request("/v1/chat/completions", {"model": "model"}, state)[0] == 429
    state.complete_output(4096, {"completion_tokens": 1000})
    status, payload = proxy.authorize_request("/v1/chat/completions", {"model": "model"}, state)
    assert status == 200 and payload["max_tokens"] == 3096


@pytest.mark.parametrize("usage", [None, {}, {"completion_tokens": -1}, {"completion_tokens": True}])
def test_missing_or_invalid_usage_keeps_total_output_reservation_charged(usage):
    proxy = _proxy_module()
    state = proxy.ProxyState("model", 10, 4096, max_total_output_tokens=2000)
    _, payload = proxy.authorize_request("/v1/chat/completions", {"model": "model"}, state)
    assert payload["max_tokens"] == 2000
    state.complete_output(2000, usage)
    assert proxy.authorize_request("/v1/chat/completions", {"model": "model"}, state)[0] == 429


def test_total_output_budget_remains_enforced_without_per_call_cap():
    proxy = _proxy_module()
    state = proxy.ProxyState("model", 10, max_total_output_tokens=2500)
    status, payload = proxy.authorize_request("/v1/chat/completions", {"model": "model"}, state)
    assert status == 200 and payload["max_tokens"] == 2500
    state.complete_output(2500, {"completion_tokens": 2500})
    assert proxy.authorize_request("/v1/chat/completions", {"model": "model"}, state)[0] == 429


def test_proxy_http_handler_accounts_for_output_across_multiple_model_calls(monkeypatch):
    proxy = _proxy_module()
    monkeypatch.setenv("UPSTREAM_API_KEY", "test-only-secret")
    forwarded_limits = []

    class Response(io.BytesIO):
        status = 200
        headers = {"Content-Type": "application/json"}

    def upstream(request, timeout):
        forwarded_limits.append(json.loads(request.data)["max_tokens"])
        return Response(json.dumps({"choices": [{"finish_reason": "stop"}], "usage": {
            "prompt_tokens": 10, "completion_tokens": 1000, "total_tokens": 1010}}).encode())

    monkeypatch.setattr(proxy._UPSTREAM_OPENER, "open", upstream)
    state = proxy.ProxyState("model", 10, 4096, max_total_output_tokens=5000)
    handler = type("TestProxyHandler", (proxy.ProxyHandler,), {"state": state})
    server = proxy.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        statuses = []
        for _ in range(6):
            connection = http.client.HTTPConnection(*server.server_address, timeout=5)
            connection.request("POST", "/v1/chat/completions", json.dumps({"model": "model"}),
                {"Content-Type": "application/json"})
            response = connection.getresponse()
            statuses.append(response.status)
            response.read()
            connection.close()
        assert statuses == [200, 200, 200, 200, 200, 429]
        assert forwarded_limits == [4096, 4000, 3000, 2000, 1000]
        assert state.remaining_output_tokens == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_proxy_without_configured_cap_uses_pi_ceiling_without_injecting_tokens():
    proxy = _proxy_module()
    state = proxy.ProxyState("model", 3, None)

    allowed, bounded = proxy.authorize_request("/v1/chat/completions",
        {"model": "model", "max_tokens": 50000}, state)
    assert allowed == 200 and bounded["max_tokens"] == 32000

    allowed, bounded = proxy.authorize_request("/v1/chat/completions",
        {"model": "model", "max_tokens": 1000}, state)
    assert allowed == 200 and bounded["max_tokens"] == 1000

    allowed, bounded = proxy.authorize_request("/v1/chat/completions", {"model": "model"}, state)
    assert allowed == 200
    assert "max_tokens" not in bounded and "max_completion_tokens" not in bounded


def test_proxy_configured_output_cap_keeps_clamping_and_default_injection():
    proxy = _proxy_module()
    state = proxy.ProxyState("model", 2, 4096)

    allowed, bounded = proxy.authorize_request("/v1/chat/completions",
        {"model": "model", "max_tokens": 50000}, state)
    assert allowed == 200 and bounded["max_tokens"] == 4096

    allowed, bounded = proxy.authorize_request("/v1/chat/completions", {"model": "model"}, state)
    assert allowed == 200 and bounded["max_tokens"] == 4096


@pytest.mark.parametrize(("field", "value"), [
    ("max_tokens", 0),
    ("max_tokens", None),
    ("max_tokens", True),
    ("max_completion_tokens", -1),
    ("max_completion_tokens", "100"),
])
def test_proxy_rejects_non_positive_integer_output_limits(field, value):
    proxy = _proxy_module()
    state = proxy.ProxyState("model", 1, None)

    status, payload = proxy.authorize_request("/v1/chat/completions",
        {"model": "model", field: value}, state)

    assert status == 400 and payload is None


@pytest.mark.parametrize("configured_value", [None, ""])
def test_proxy_main_treats_missing_or_empty_output_cap_as_unset(monkeypatch, configured_value):
    proxy = _proxy_module()
    captured = {}

    class Server:
        def __init__(self, _address, handler):
            captured["state"] = handler.state

        def serve_forever(self):
            return None

    monkeypatch.setattr(proxy, "ThreadingHTTPServer", Server)
    monkeypatch.setenv("MODEL_ID", "model")
    monkeypatch.setenv("MAX_PROXY_CALLS", "1")
    monkeypatch.setenv("PROVIDER", "openrouter")
    if configured_value is None:
        monkeypatch.delenv("MAX_OUTPUT_TOKENS", raising=False)
    else:
        monkeypatch.setenv("MAX_OUTPUT_TOKENS", configured_value)

    proxy.main()

    assert captured["state"].max_output_tokens is None


def test_proxy_uses_fixed_provider_upstreams_and_opencode_headers():
    proxy = _proxy_module()
    openrouter = proxy.ProxyState("model-a", 1, 1024)
    openrouter_request = proxy.build_upstream_request(openrouter, {"model": "model-a"}, "test-key")
    assert openrouter_request.full_url == "https://openrouter.ai/api/v1/chat/completions"

    session_id = "ses_0123456789abcdef0123456789abcdef"
    opencode = proxy.ProxyState("model-b", 1, 1024, provider="opencode-go",
        upstream_session_id=session_id)
    request = proxy.build_upstream_request(opencode, {"model": "model-b"}, "test-key")
    headers = {key.lower(): value for key, value in request.header_items()}
    assert request.full_url == "https://opencode.ai/inference/go/openai/v1/chat/completions"
    assert headers["authorization"] == "Bearer test-key"
    assert headers["user-agent"] == "review-bot-agent/0.1.0"
    assert headers["x-opencode-session"] == session_id


def test_proxy_forwards_only_allowed_openrouter_fields():
    proxy = _proxy_module()
    state = proxy.ProxyState("model-a", 1)
    allowed_fields = {
        "model": "model-a",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "store": False,
        "max_completion_tokens": 256,
        "temperature": 0.2,
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "tool_choice": "auto",
        "reasoning_effort": "low",
    }
    payload = {**allowed_fields, **{
        key: "unexpected" for key in
        ("models", "provider", "plugins", "route", "n", "transforms")
    }}

    status, result = proxy.authorize_request("/v1/chat/completions", payload, state)

    assert status == 200
    assert result == {**allowed_fields, "usage": {"include": True}}
    assert set(payload).issuperset({"models", "provider", "plugins", "route", "n", "transforms"})
    upstream_body = json.loads(
        proxy.build_upstream_request(state, result, "test-key").data
    )
    assert not {"models", "provider", "plugins", "route", "n", "transforms"} & upstream_body.keys()


def test_proxy_forwards_only_allowed_opencode_go_fields():
    proxy = _proxy_module()
    state = proxy.ProxyState("model-b", 1, provider="opencode-go",
        upstream_session_id="ses_0123456789abcdef0123456789abcdef")
    allowed_fields = {
        "model": "model-b",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "store": False,
        "max_completion_tokens": 256,
        "temperature": 0.2,
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "tool_choice": "auto",
        "reasoning_effort": "low",
    }
    payload = {**allowed_fields, **{
        key: "unexpected" for key in
        ("models", "provider", "plugins", "route", "n", "transforms")
    }}

    status, result = proxy.authorize_request("/v1/chat/completions", payload, state)

    assert status == 200
    assert result == allowed_fields
    upstream_body = json.loads(
        proxy.build_upstream_request(state, result, "test-key").data
    )
    assert not {"models", "provider", "plugins", "route", "n", "transforms"} & upstream_body.keys()


def test_proxy_sanitizes_openrouter_reasoning():
    proxy = _proxy_module()
    state = proxy.ProxyState("model", 2)

    status, payload = proxy.authorize_request("/v1/chat/completions", {
        "model": "model",
        "reasoning": {"effort": "high", "max_tokens": 99999, "exclude": True},
    }, state)

    assert status == 200
    assert payload["reasoning"] == {"effort": "high"}

    status, payload = proxy.authorize_request("/v1/chat/completions", {
        "model": "model",
        "reasoning": "high",
    }, state)

    assert status == 200
    assert "reasoning" not in payload


def test_upstream_opener_disables_environment_proxies_and_redirects(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "https://proxy.invalid:8443")
    monkeypatch.setenv("https_proxy", "https://proxy.invalid:8443")
    proxy = _proxy_module()
    proxy_handlers = [handler for handler in proxy._UPSTREAM_OPENER.handlers
        if isinstance(handler, ProxyHandler)]
    redirect_handlers = [handler for handler in proxy._UPSTREAM_OPENER.handlers
        if isinstance(handler, HTTPRedirectHandler)]

    assert len(proxy_handlers) == 1
    assert proxy_handlers[0].proxies == {}
    assert len(redirect_handlers) == 1
    assert isinstance(redirect_handlers[0], proxy._NoRedirectHandler)
    assert proxy._NoRedirectHandler().redirect_request(
        Request("https://example.invalid"), None, 302, "Found", {}, "https://other.invalid"
    ) is None


def test_opencode_request_omits_usage_include_and_unknown_provider_is_rejected():
    proxy = _proxy_module()
    state = proxy.ProxyState("model-b", 2, 1024, provider="opencode-go",
        upstream_session_id="ses_0123456789abcdef0123456789abcdef")
    allowed, payload = proxy.authorize_request("/v1/chat/completions",
        {"model": "model-b", "usage": {"include": True, "other": "value"}}, state)
    assert allowed == 200
    assert payload["usage"] == {"other": "value"}

    allowed, payload = proxy.authorize_request("/v1/chat/completions",
        {"model": "model-b"}, state)
    assert allowed == 200 and "usage" not in payload

    with pytest.raises(ValueError, match="unsupported_provider"):
        proxy.ProxyState("model", 1, 1024, provider="arbitrary")


def test_proxy_extracts_openrouter_usage_cost_and_writes_a_call_ledger(tmp_path):
    proxy = _proxy_module()
    payload = {"usage": {"prompt_tokens": 23, "completion_tokens": 7,
        "total_tokens": 30, "cost": 0.0025}}

    assert proxy.usage_record(payload) == {
        "prompt_tokens": 23, "completion_tokens": 7, "total_tokens": 30,
        "cost": {"total": 0.0025},
    }
    capture = proxy.ResponseUsageCapture("text/event-stream")
    capture.feed(b'data: {"usage":{"prompt_tokens":23,"completion_tokens":7,"cost":{"total":0.0025}}}\n')
    assert capture.result() == {"prompt_tokens": 23, "completion_tokens": 7,
        "cost": {"total": 0.0025}}

    ledger = tmp_path / "usage.jsonl"
    state = proxy.ProxyState("stealth/crouton-alpha", 1, 128, str(ledger))
    state.record({"call": 1, "status": 200, **proxy.usage_record(payload)})
    assert json.loads(ledger.read_text(encoding="utf-8"))["cost"]["total"] == 0.0025


def test_proxy_extracts_opencode_go_usage():
    proxy = _proxy_module()
    payload = {"usage": {"prompt_tokens": 23, "completion_tokens": 7,
        "total_tokens": 30, "cost": 0, "completion_tokens_details": {"reasoning_tokens": 4},
        "opencode": {"billing_source": "go", "list_cost": 0, "allowance": 0,
            "tokens": {"input": 23, "output": 7}}}}
    assert proxy.usage_record(payload) == {
        "prompt_tokens": 23, "completion_tokens": 7, "total_tokens": 30,
        "cost": {"total": 0, "list_cost": 0, "allowance": 0},
        "billing_source": "go",
        "reasoning_tokens": 4,
    }


@pytest.mark.parametrize("stream", [False, True])
def test_proxy_preserves_reasoning_tokens_and_length_stop_without_response_text(stream):
    proxy = _proxy_module()
    payload = {"choices": [{"finish_reason": "length", "message": {"content": "private response"}}],
        "usage": {"completion_tokens": 100, "completion_tokens_details": {"reasoning_tokens": 80}}}
    capture = proxy.ResponseUsageCapture("text/event-stream" if stream else "application/json")
    raw = json.dumps(payload).encode()
    capture.feed(b"data: " + raw + b"\n\n" if stream else raw)
    assert capture.result() == {"completion_tokens": 100, "reasoning_tokens": 80, "finish_reason": "length"}
    assert "private response" not in json.dumps(capture.result())
