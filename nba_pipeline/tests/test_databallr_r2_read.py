"""R2 reader operations checks: wrangler failure reporting, redaction, mirror closure."""
from pathlib import Path
import importlib.util
import os
import socket
import subprocess

import pytest

P = Path(__file__).resolve().parents[1] / "scripts/databallr_r2_read.py"
spec = importlib.util.spec_from_file_location("databallr_r2_read_tests", P)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

FAKE_TOKEN = "Zq" * 25  # 50 opaque characters, never a real credential


def test_redact_masks_token_like_values():
    text = (f'{{"token":"{FAKE_TOKEN}"}} Authorization: Bearer {FAKE_TOKEN} '
            f'account {"ab" * 16} EPERM: operation not permitted')
    out = M.redact(text)
    assert FAKE_TOKEN not in out and "ab" * 16 not in out
    assert "EPERM: operation not permitted" in out


def test_wrangler_failure_surfaces_redacted_stderr(monkeypatch, tmp_path):
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    wrangler = tmp_path / "a/node_modules/.bin/wrangler"
    wrangler.parent.mkdir(parents=True)
    wrangler.write_text("#!/bin/sh\n")

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, stdout="",
            stderr=f"Error: EPERM: operation not permitted, open 'x.js' token={FAKE_TOKEN}")

    monkeypatch.setattr(M.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError) as error:
        M.R2Reader(wrangler=wrangler)
    message = str(error.value)
    assert "exit 1" in message and "EPERM: operation not permitted" in message
    assert FAKE_TOKEN not in message


def _pnpm_package(root, entry, name, deps=()):
    modules = root / entry / "node_modules"
    (modules / name).mkdir(parents=True)
    (modules / name / "index.js").write_text("")
    for dep_entry, dep_name in deps:
        os.symlink(f"../../{dep_entry}/node_modules/{dep_name}", modules / dep_name)


def test_mirror_copies_transitive_closure_with_relative_links(tmp_path):
    product = tmp_path / "product"
    store = product / "node_modules/.pnpm"
    _pnpm_package(store, "dep-b@1", "dep-b")
    _pnpm_package(store, "dep-a@1", "dep-a", [("dep-b@1", "dep-b")])
    _pnpm_package(store, "wrangler@9", "wrangler", [("dep-a@1", "dep-a")])
    _pnpm_package(store, "unrelated@1", "unrelated")
    bin_dir = store / "wrangler@9/node_modules/wrangler/bin"
    bin_dir.mkdir()
    (bin_dir / "wrangler.js").write_text("")
    os.symlink(".pnpm/wrangler@9/node_modules/wrangler", product / "node_modules/wrangler")

    script = M.mirrored_wrangler_js(product=product, mirror_root=tmp_path / "cache")
    mirror = tmp_path / "cache/wrangler@9"
    assert script == mirror / ".pnpm/wrangler@9/node_modules/wrangler/bin/wrangler.js"
    assert sorted(p.name for p in (mirror / ".pnpm").iterdir()) == ["dep-a@1", "dep-b@1", "wrangler@9"]
    nested = mirror / ".pnpm/dep-a@1/node_modules/dep-b/index.js"
    assert nested.exists() and str(product) not in os.path.realpath(nested)
    assert script.parents[5] == mirror


def test_address_order_interleaves_and_prefers_last_working_family(monkeypatch):
    v6 = [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", (f"::{i}", 443, 0, 0)) for i in range(3)]
    v4 = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (f"10.0.0.{i}", 443)) for i in range(2)]
    monkeypatch.setattr(M.socket, "getaddrinfo", lambda *a, **k: v6 + v4)
    monkeypatch.setattr(M, "_CONNECTED_FAMILY", {})
    order = [info[0] for info in M._ordered_addresses("example.test", 443)]
    assert order[:2] == [socket.AF_INET6, socket.AF_INET] and len(order) == 5
    M._CONNECTED_FAMILY["example.test"] = socket.AF_INET
    assert M._ordered_addresses("example.test", 443)[0][0] == socket.AF_INET


def _local_reader(monkeypatch, tmp_path, invoke, tokens=(FAKE_TOKEN,), explicit=False):
    """Exercise a reader with fake responses and no access to the real CLI."""
    from types import SimpleNamespace
    if explicit:
        monkeypatch.setenv("CLOUDFLARE_API_TOKEN", FAKE_TOKEN)
    else:
        monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    wrangler = tmp_path / "mock/node_modules/.bin/wrangler"
    commands, requests, sleeps = [], [], []
    clock = [0.0]

    def tick(delay):
        sleeps.append(delay)
        clock[0] += delay

    def fake_run(command, **kwargs):
        assert not explicit
        assert command == [str(wrangler), "auth", "token", "--json"]
        assert kwargs["cwd"] == tmp_path / "mock"
        assert kwargs["timeout"] == 90
        commands.append(command)
        token = tokens[len(commands) - 1]
        if isinstance(token, subprocess.CompletedProcess):
            return token
        return subprocess.CompletedProcess(command, 0, stdout=M.json.dumps({"type": "oauth", "token": token}))

    def fake_open(request, timeout):
        from io import BytesIO
        assert timeout == 120 and request.get_method() == "GET"
        requests.append((request.full_url, request.get_header("Authorization")))
        reply = invoke(request)
        if isinstance(reply, int):
            raise M.urllib.error.HTTPError(request.full_url, reply, FAKE_TOKEN, {}, BytesIO(b"rejected"))
        return BytesIO(reply)

    monkeypatch.setattr(M, "time", SimpleNamespace(sleep=tick, monotonic=lambda: clock[0]))
    monkeypatch.setattr(M.subprocess, "run", fake_run)
    monkeypatch.setattr(M._OPENER, "open", fake_open)
    reader = M.R2Reader(wrangler=wrangler, requests_per_second=2)
    return reader, next(iter(M.BUCKETS)), commands, requests, sleeps


def test_401_during_inventory_only_repeats_failed_page_with_new_wrangler_value(monkeypatch, tmp_path):
    pages = iter([
        b'{"success":true,"result":[{"key":"game/a"}],"result_info":{"is_truncated":true,"cursor":"a+/b"}}',
        401,
        b'{"success":true,"result":[{"key":"game/b"}]}',
        b"bytes",
    ])
    reader, bucket, commands, requests, sleeps = _local_reader(
        monkeypatch, tmp_path, lambda _: next(pages), [FAKE_TOKEN, "changed"]
    )
    assert reader.objects(bucket, "game/", "/") == ([{"key": "game/a"}, {"key": "game/b"}], [])
    assert reader._get(bucket, "game/b") == b"bytes"
    assert len(commands) == 2
    assert "cursor=" not in requests[0][0]
    assert "cursor=a%2B%2Fb" in requests[1][0]
    assert requests[1][0] == requests[2][0]
    assert [r[1] for r in requests] == ["Bearer " + FAKE_TOKEN] * 2 + ["Bearer changed"] * 2
    assert sleeps == [0.5, 0.5, 0.5]


@pytest.mark.parametrize("explicit,code,calls", [(True, 401, 0), (True, 403, 0), (False, 403, 1)])
def test_no_fallback_for_explicit_token_or_forbidden(monkeypatch, tmp_path, explicit, code, calls):
    reader, bucket, commands, requests, _ = _local_reader(
        monkeypatch, tmp_path, lambda _: code, explicit=explicit
    )
    with pytest.raises(RuntimeError, match=f"HTTP {code}") as ex:
        reader._get(bucket, "path")
    assert FAKE_TOKEN not in str(ex.value)
    assert len(commands) == calls and len(requests) == 1


def test_unchanged_wrangler_value_fails_without_reissuing_or_replacing_cache(monkeypatch, tmp_path):
    destination = tmp_path / "last-good"
    destination.write_bytes(b"old")
    reader, bucket, commands, requests, _ = _local_reader(
        monkeypatch, tmp_path, lambda _: 401, [FAKE_TOKEN, FAKE_TOKEN]
    )
    for _ in range(5):
        with pytest.raises(RuntimeError, match="HTTP 401"):
            reader.download(bucket, "path", destination)
    assert len(commands) == 2 and len(requests) == 5
    assert destination.read_bytes() == b"old"


def test_second_401_fails_once_even_if_credentials_keep_changing(monkeypatch, tmp_path):
    reader, bucket, commands, requests, _ = _local_reader(
        monkeypatch, tmp_path, lambda _: 401, [FAKE_TOKEN, "changed"]
    )
    with pytest.raises(RuntimeError, match="HTTP 401"):
        reader._get(bucket, "path")
    assert len(commands) == len(requests) == 2


@pytest.mark.parametrize("data", ["null", '[]', '{}', '{"token":null}', '{"token": " "}', '{"token":42}', FAKE_TOKEN])
def test_malformed_wrangler_result_never_sent_or_printed(monkeypatch, tmp_path, data):
    response = subprocess.CompletedProcess(["test"], 0, stdout=data)
    reader, bucket, commands, requests, _ = _local_reader(
        monkeypatch, tmp_path, lambda _: 401, [FAKE_TOKEN, response]
    )
    with pytest.raises(RuntimeError, match="wrangler") as ex:
        reader._get(bucket, "path")
    assert FAKE_TOKEN not in str(ex.value)
    assert len(commands) == 2 and len(requests) == 1


def test_failed_reread_does_not_print_credentials_or_repeat_cli(monkeypatch, tmp_path):
    import traceback
    failure = subprocess.CompletedProcess(["test"], 1, stdout="", stderr=f"token={FAKE_TOKEN}")
    reader, bucket, commands, requests, _ = _local_reader(
        monkeypatch, tmp_path, lambda _: 401, [FAKE_TOKEN, failure]
    )
    for _ in range(3):
        with pytest.raises(RuntimeError) as ex:
            reader._get(bucket, "path")
        assert FAKE_TOKEN not in str(ex.value)
        trace = "".join(traceback.format_exception(type(ex.value), ex.value, ex.value.__traceback__))
        assert FAKE_TOKEN not in trace
    assert len(commands) == 2 and len(requests) == 3


def test_concurrent_401s_share_one_cli_reread(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    barrier = M.threading.Barrier(5, timeout=5)

    def serve(request):
        if request.get_header("Authorization") == "Bearer " + FAKE_TOKEN:
            barrier.wait()
            return 401
        return b"ok"

    reader, bucket, commands, requests, _ = _local_reader(
        monkeypatch, tmp_path, serve, [FAKE_TOKEN, "changed"]
    )
    with ThreadPoolExecutor(max_workers=5) as pool:
        assert list(pool.map(lambda k: reader._get(bucket, str(k)), range(5))) == [b"ok"] * 5
    assert len(commands) == 2 and len(requests) == 10


def test_authentication_and_busy_statuses_share_existing_attempt_cap(monkeypatch, tmp_path):
    responses = iter([429, 503, 401, 502, 504, 500])
    reader, bucket, commands, requests, _ = _local_reader(
        monkeypatch, tmp_path, lambda _: next(responses), [FAKE_TOKEN, "changed"]
    )
    with pytest.raises(RuntimeError, match="HTTP 500"):
        reader._get(bucket, "path")
    assert len(commands) == 2 and len(requests) == 6


@pytest.mark.parametrize("kind", ["api_token", "unknown", None])
@pytest.mark.parametrize("first", [True, False])
def test_401_never_switches_authentication_type(monkeypatch, tmp_path, kind, first):
    alternate = subprocess.CompletedProcess(["test"], 0, stdout=M.json.dumps({"type": kind, "token": "other"}))
    reader, bucket, commands, requests, _ = _local_reader(
        monkeypatch, tmp_path, lambda _: 401, [alternate] if first else [FAKE_TOKEN, alternate]
    )
    with pytest.raises(RuntimeError, match="HTTP 401"):
        reader._get(bucket, "path")
    assert len(commands) == (1 if first else 2)
    assert len(requests) == 1
    assert reader._token == ("other" if first else FAKE_TOKEN)


def test_later_request_can_retry_after_cooldown(monkeypatch, tmp_path):
    replies = iter([401, 401, 401, b"ok"])
    reader, bucket, commands, requests, _ = _local_reader(
        monkeypatch, tmp_path, lambda _: next(replies), [FAKE_TOKEN, FAKE_TOKEN, "changed"]
    )
    for _ in range(2):
        with pytest.raises(RuntimeError, match="HTTP 401"):
            reader._get(bucket, "path")
    assert len(commands) == 2
    M.time.sleep(60.0)
    assert reader._get(bucket, "path") == b"ok"
    assert len(commands) == 3 and len(requests) == 4


def test_no_reread_on_last_attempt(monkeypatch, tmp_path):
    replies = iter([503, 503, 503, 503, 503, 401])
    reader, bucket, commands, requests, _ = _local_reader(
        monkeypatch, tmp_path, lambda _: next(replies)
    )
    with pytest.raises(RuntimeError, match="HTTP 401"):
        reader._get(bucket, "path")
    assert len(commands) == 1 and len(requests) == 6
