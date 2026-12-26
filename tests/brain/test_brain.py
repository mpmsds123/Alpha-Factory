import json
from pathlib import Path

import httpx
import pytest

from alpha_orchestrator.brain.api import BrainAPI, parse_simulation_options, simulation_payload
from alpha_orchestrator.brain.client import BrainClient, RateLimited
from alpha_orchestrator.brain.session import (
    AuthenticationFailed,
    BrainSession,
    Credentials,
    NeedBiometric,
    SessionStore,
)

CREDS = Credentials(email="me@example.com", password="pw")


def make(handler, tmp_path: Path, clock=lambda: 10_000.0):  # type: ignore[no-untyped-def]
    session = BrainSession(
        CREDS, SessionStore(tmp_path), transport=httpx.MockTransport(handler), clock=clock
    )
    return session, BrainClient(session, sleep=lambda _s: None)


def test_credentials_accepts_both_file_shapes(tmp_path: Path) -> None:
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"email": "x@y", "password": "p"}))
    b = tmp_path / "b.json"
    b.write_text(json.dumps(["x@y", "p"]))
    assert Credentials.load(a) == Credentials.load(b) == Credentials("x@y", "p")


def test_login_saves_cookies_privately(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"].startswith("Basic ")
        return httpx.Response(201, headers={"set-cookie": "t=abc; Path=/"})

    session, _ = make(handler, tmp_path)
    session.login()
    saved = json.loads(session.store.cookies_path.read_text())
    assert [(c["name"], c["value"]) for c in saved] == [("t", "abc")]
    assert oct(session.store.cookies_path.stat().st_mode)[-3:] == "600"


def test_failed_meta_replace_retains_pending_stop_across_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alpha_orchestrator.brain import session as module

    store = SessionStore(tmp_path)
    url = "https://api.example.test/authentication/persona?inquiry=retained"
    store.update_meta(pending_biometric=url, last_password_login=123)
    before = store.meta_path.read_bytes()

    def interrupted(*_args):  # type: ignore[no-untyped-def]
        raise OSError("replace interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(module.os, "replace", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            store.update_meta(pending_biometric=None)
    assert store.meta_path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))
    calls = []

    def network(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200)

    restarted = BrainSession(CREDS, SessionStore(tmp_path), transport=httpx.MockTransport(network))
    try:
        with pytest.raises(NeedBiometric, match="retained"):
            restarted.ensure()
        assert calls == []
    finally:
        restarted.close()


def test_failed_cookie_sync_preserves_previous_domain_aware_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from alpha_orchestrator.brain import session as module

    store = SessionStore(tmp_path)
    previous = httpx.Cookies()
    previous.set("t", "old-api", domain="api.example.test")
    previous.set("t", "old-web", domain=".example.test")
    store.save_cookies(previous)
    before = store.cookies_path.read_bytes()

    def interrupted(_fd: int) -> None:
        raise OSError("sync interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(module.os, "fsync", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            store.save_cookies(httpx.Cookies({"t": "new"}))
    assert store.cookies_path.read_bytes() == before
    assert sorted(c.value for c in SessionStore(tmp_path).load_cookies().jar) == [
        "old-api",
        "old-web",
    ]
    assert not list(tmp_path.glob("*.tmp"))


def test_state_replacement_is_private_and_preserves_other_metadata(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.update_meta(last_password_login=123)
    store.meta_path.chmod(0o644)
    store.update_meta(pending_biometric="inquiry-test")
    assert SessionStore(tmp_path).meta() == {
        "last_password_login": 123,
        "pending_biometric": "inquiry-test",
    }
    assert store.meta_path.stat().st_mode & 0o777 == 0o600
    store.save_cookies(httpx.Cookies({"t": "private-test"}))
    assert store.cookies_path.stat().st_mode & 0o777 == 0o600
    assert not list(tmp_path.glob("*.tmp"))


def test_same_cookie_name_on_two_domains_round_trips(tmp_path: Path) -> None:
    """The platform sets `t` for more than one domain; saving must not crash."""
    from alpha_orchestrator.brain.session import SessionStore

    store = SessionStore(tmp_path)
    jar = httpx.Cookies()
    jar.set("t", "api", domain="api.example.test", path="/")
    jar.set("t", "web", domain=".example.test", path="/")
    store.save_cookies(jar)
    again = store.load_cookies()
    assert sorted(c.value for c in again.jar) == ["api", "web"]
    # files written by the earlier version still load
    store.cookies_path.write_text(json.dumps({"t": "old"}))
    assert [c.value for c in store.load_cookies().jar] == ["old"]
    # a stale domain-less copy next to the server's cookie is dropped, on load and on save
    store.cookies_path.write_text(
        json.dumps(
            [
                {"name": "t", "value": "stale", "domain": "", "path": "/"},
                {"name": "t", "value": "fresh", "domain": ".api.example.test", "path": "/"},
            ]
        )
    )
    loaded = store.load_cookies()
    assert [c.value for c in loaded.jar] == ["fresh"]
    mixed = httpx.Cookies()
    mixed.set("t", "stale")
    mixed.set("t", "fresh", domain=".api.example.test")
    store.save_cookies(mixed)
    assert [c["value"] for c in json.loads(store.cookies_path.read_text())] == ["fresh"]


def test_persona_challenge_raises_with_url(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            headers={
                "WWW-Authenticate": "persona",
                "Location": "/authentication/persona?inquiry=1",
            },
        )

    session, _ = make(handler, tmp_path)
    with pytest.raises(NeedBiometric) as info:
        session.login()
    assert info.value.url.endswith("/authentication/persona?inquiry=1")
    assert session.store.meta()["pending_biometric"] == info.value.url


def test_relogin_is_rationed(tmp_path: Path) -> None:
    session, _ = make(lambda r: httpx.Response(201), tmp_path)
    session.login()
    with pytest.raises(AuthenticationFailed):
        session.login()
    # a person running `alpha-factory login` is not held back by the cooldown
    session.login(interactive=True)


def test_client_retries_429_then_succeeds(tmp_path: Path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, headers={"Retry-After": "1"})
        return httpx.Response(200, json={"ok": True}, headers={"X-Ratelimit-Remaining": "4321"})

    _, client = make(handler, tmp_path)
    assert client.request("GET", "/x").json() == {"ok": True}
    assert client.quota.remaining == 4321


def test_client_gives_up_on_persistent_429(tmp_path: Path) -> None:
    _, client = make(lambda r: httpx.Response(429), tmp_path)
    with pytest.raises(RateLimited):
        client.request("GET", "/x")


def test_wait_json_follows_retry_after(tmp_path: Path) -> None:
    seq = [httpx.Response(200, headers={"Retry-After": "2"}), httpx.Response(200, json={"v": 1})]
    _, client = make(lambda r: seq.pop(0), tmp_path)
    assert client.wait_json("/alphas/a") == {"v": 1}


def test_multi_simulation_round_trip(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path == "/simulations":
            body = json.loads(request.content)
            assert isinstance(body, list) and len(body) == 2
            return httpx.Response(201, headers={"Location": "/simulations/M1"})
        if path == "/simulations/M1":
            return httpx.Response(200, json={"status": "COMPLETE", "children": ["C1", "C2"]})
        if path == "/simulations/C1":
            return httpx.Response(200, json={"status": "COMPLETE", "alpha": "A1"})
        if path == "/simulations/C2":
            return httpx.Response(200, json={"status": "ERROR", "message": "bad field"})
        raise AssertionError(path)

    _, client = make(handler, tmp_path)
    api = BrainAPI(client)
    payloads = [
        simulation_payload("rank(close)", {"region": "USA"}),
        simulation_payload("rank(open)", {"region": "USA"}),
    ]
    progress = api.poll(api.start_multi_simulation(payloads))
    assert progress.done and progress.children == ["C1", "C2"]
    assert api.child("C1").alpha_id == "A1"
    assert api.child("C2").message == "bad field"


def test_paged_datafields(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        offset = int(request.url.params["offset"])
        rows = [{"id": f"f{offset + i}"} for i in range(50 if offset == 0 else 10)]
        return httpx.Response(200, json={"count": 60, "results": rows})

    _, client = make(handler, tmp_path)
    fields = BrainAPI(client).datafields("USA", 1, "TOP3000", "dataset_x")
    assert len(fields) == 60 and fields[-1]["id"] == "f59"


def test_simulation_options_flatten() -> None:
    tree = {
        "region": {"choices": {"instrumentType": {"EQUITY": [{"value": "USA"}]}}},
        "universe": {
            "choices": {
                "instrumentType": {
                    "EQUITY": {"region": {"USA": [{"value": "TOP3000"}, {"value": "TOP1000"}]}}
                }
            }
        },
        "neutralization": {
            "choices": {"instrumentType": {"EQUITY": {"region": {"USA": [{"value": "INDUSTRY"}]}}}}
        },
        "delay": {
            "choices": {
                "instrumentType": {"EQUITY": {"region": {"USA": [{"value": 1}, {"value": 0}]}}}
            }
        },
    }
    assert parse_simulation_options(tree) == {
        "USA": {
            "universes": ["TOP3000", "TOP1000"],
            "neutralizations": ["INDUSTRY"],
            "delays": [1, 0],
        }
    }


def test_yearly_stats_and_pnl_tables(tmp_path: Path) -> None:
    table = {
        "schema": {"properties": [{"name": "date"}, {"name": "pnl"}]},
        "records": [["2020-01-02", 10.0], ["2020-01-03", -2.5]],
    }
    _, client = make(lambda r: httpx.Response(200, json=table), tmp_path)
    assert BrainAPI(client).daily_pnl("A") == {"2020-01-02": 10.0, "2020-01-03": -2.5}


@pytest.mark.parametrize("operation", ["ensure", "login"])
def test_pending_face_check_blocks_unattended_requests_across_restarts(
    tmp_path: Path, operation: str
) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        return httpx.Response(
            401,
            headers={
                "WWW-Authenticate": "persona",
                "Location": "/authentication/persona?inquiry=pending",
            },
        )

    session, _ = make(handler, tmp_path)
    with pytest.raises(NeedBiometric):
        session.login()
    session.close()
    for _ in range(3):
        restarted, _ = make(handler, tmp_path, clock=lambda: 100_000.0)
        with pytest.raises(NeedBiometric, match="pending"):
            getattr(restarted, operation)()
        restarted.close()
    assert calls == ["POST"]  # Neither a status probe nor a new password login repeats.


def test_explicit_persona_completion_releases_the_authentication_pause(tmp_path: Path) -> None:
    url = "https://api.example.test/authentication/persona?inquiry=pending"
    session, _ = make(
        lambda request: (
            httpx.Response(201)
            if request.method == "POST"
            else httpx.Response(200, json={"token": {"expiry": 14400}})
        ),
        tmp_path,
    )
    session.store.update_meta(pending_biometric=url)
    assert session.complete_biometric(url)
    assert session.ensure() == 14400
    assert session.store.meta()["pending_biometric"] is None


def test_pending_persona_prevents_relogin_after_an_authenticated_request_expires(
    tmp_path: Path,
) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        return httpx.Response(401)

    session, client = make(handler, tmp_path, clock=lambda: 100_000.0)
    session.store.update_meta(
        pending_biometric="https://api.example.test/authentication/persona?inquiry=pending"
    )
    with pytest.raises(NeedBiometric):
        client.request("GET", "/simulations/existing")
    assert calls == ["GET"]


def test_shared_session_replaces_a_face_check_and_a_password_login(tmp_path: Path) -> None:
    """The scanner already did the face check: the factory uses its cookie, clears the
    pending check and never sends the password."""
    shared = tmp_path / "scanner" / "brain_session.json"
    shared.parent.mkdir()
    shared.write_text(json.dumps([{"name": "t", "value": "fresh", "domain": "", "path": "/"}]))
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.headers.get("cookie", "")))
        if request.method == "POST":
            return httpx.Response(401, headers={"WWW-Authenticate": "persona", "Location": "/p"})
        if "fresh" in request.headers.get("cookie", ""):
            return httpx.Response(200, json={"token": {"expiry": 14000}})
        return httpx.Response(401)

    store = SessionStore(tmp_path / "factory", shared=[shared])
    session = BrainSession(CREDS, store, transport=httpx.MockTransport(handler))
    store.update_meta(pending_biometric="https://api.example.test/authentication/persona?x")
    assert session.ensure() == 14000
    assert store.meta()["pending_biometric"] is None
    assert all(method == "GET" for method, _ in calls)
    assert json.loads(store.cookies_path.read_text())[0]["value"] == "fresh"


def test_saved_cookies_are_copied_to_the_shared_file(tmp_path: Path) -> None:
    shared = tmp_path / "scanner" / "brain_session.json"
    shared.parent.mkdir()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(201, headers={"set-cookie": "t=abc; Path=/"})

    store = SessionStore(tmp_path / "factory", shared=[shared])
    session = BrainSession(CREDS, store, transport=httpx.MockTransport(handler))
    session.login()
    assert [(c["name"], c["value"]) for c in json.loads(shared.read_text())] == [("t", "abc")]
    assert oct(shared.stat().st_mode)[-3:] == "600"


def test_an_expired_shared_cookie_is_not_adopted(tmp_path: Path) -> None:
    shared = tmp_path / "brain_session.json"
    shared.write_text(json.dumps([{"name": "t", "value": "old", "domain": "", "path": "/"}]))
    session, _ = make(lambda r: httpx.Response(401), tmp_path / "f")
    session.store.shared = [shared]
    assert not session.adopt_shared()


def test_persona_completion_sends_the_login_credentials(tmp_path: Path) -> None:
    """Without the password credentials the platform never confirms a passed face check."""
    url = "https://api.example.test/authentication/persona?inquiry=pending"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and "authorization" not in request.headers:
            return httpx.Response(401)
        return httpx.Response(201)

    session, _ = make(handler, tmp_path)
    session.store.update_meta(pending_biometric=url)
    assert session.complete_biometric(url)
    assert session.store.meta()["pending_biometric"] is None


def test_expired_face_check_page_is_replaced_once_per_cooldown(tmp_path: Path) -> None:
    """12-25: the run reopened the page of 12-24, and the owner's check never counted."""
    old = "https://api.example.test/authentication/persona?inquiry=old"
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        posts.append(request.method)
        headers = {"WWW-Authenticate": "persona", "Location": "/authentication/persona?inquiry=new"}
        return httpx.Response(401, headers=headers)

    session, _ = make(handler, tmp_path, clock=lambda: 100_000.0)
    session.store.update_meta(pending_biometric=old, last_password_login=10_000.0)
    assert not session.renew_biometric()
    assert session.store.meta()["pending_biometric"].endswith("inquiry=new")
    assert not session.renew_biometric()  # just logged in: the page is kept
    assert posts == ["POST"]


def test_failed_renewal_keeps_the_pending_face_check(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    session, _ = make(handler, tmp_path, clock=lambda: 100_000.0)
    session.store.update_meta(pending_biometric="old", last_password_login=10_000.0)
    assert not session.renew_biometric()
    assert session.store.meta()["pending_biometric"] == "old"


def test_renewal_that_needs_no_face_check_logs_in(tmp_path: Path) -> None:
    session, _ = make(lambda r: httpx.Response(201), tmp_path, clock=lambda: 100_000.0)
    session.store.update_meta(pending_biometric="old", last_password_login=10_000.0)
    assert session.renew_biometric()
    assert session.store.meta()["pending_biometric"] is None
