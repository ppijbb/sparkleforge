"""Regression tests for the SparkleForge-wide history persistence module."""

import queue
import threading
import time

import src.utils.sparkleforge_history as history


class _FakeTable:
    def __init__(self, recorder, name):
        self.recorder = recorder
        self.name = name
        self._op = None
        self._payload = None
        self._filters = {}

    def insert(self, payload):
        self._op = "insert"
        self._payload = payload
        return self

    def update(self, payload):
        self._op = "update"
        self._payload = payload
        return self

    def eq(self, key, value):
        self._filters[key] = value
        return self

    def execute(self):
        self.recorder.append((self.name, self._op, self._payload, dict(self._filters)))
        return self


class _FakeClient:
    def __init__(self):
        self.calls = []

    def table(self, name):
        return _FakeTable(self.calls, name)


class _FakeSelectResult:
    def __init__(self, data):
        self.data = data


class _FakeSelectTable:
    """Fake for the read path: select().eq().filter().order().limit().execute()."""

    def __init__(self, rows):
        self._rows = rows

    def select(self, *_args, **_kwargs):
        return self

    def eq(self, *_args, **_kwargs):
        return self

    def filter(self, *_args, **_kwargs):
        return self

    def order(self, *_args, **_kwargs):
        return self

    def limit(self, n):
        self._rows = self._rows[:n]
        return self

    def execute(self):
        return _FakeSelectResult(self._rows)


class _FakeSelectClient:
    def __init__(self, rows):
        self.rows = rows

    def table(self, _name):
        return _FakeSelectTable(self.rows)


def _run_loop_until_idle(monkeypatch, fake_client, prefill_items, idle_wait=0.4):
    """Reset module globals, prefill the queue, run the loop briefly, then stop it."""
    history._queue = queue.Queue()
    history._stop_event = threading.Event()
    for item in prefill_items:
        history._queue.put(item)

    monkeypatch.setattr(history, "get_supabase_client", lambda: fake_client)

    thread = threading.Thread(target=history._worker_loop, daemon=True)
    thread.start()
    time.sleep(idle_wait)
    history._stop_event.set()
    thread.join(timeout=2.0)
    assert not thread.is_alive()


def test_start_history_session_returns_id_even_without_supabase_configured(monkeypatch):
    monkeypatch.setattr(history, "get_supabase_client", lambda: None)
    history._worker_thread = None
    history._stop_event = threading.Event()

    session_id = history.start_history_session("autofix", external_ref="1548")

    assert session_id
    history.log_history_event(session_id, "log", "hello")
    history.end_history_session(session_id, "succeeded")
    history.stop_history_worker()


def test_session_start_event_and_end_are_written_to_expected_tables(monkeypatch):
    client = _FakeClient()
    monkeypatch.setattr(history, "_BATCH_MAX_WAIT_S", 0.1)

    items = [
        (
            "session_start",
            {
                "id": "s1",
                "source": "autofix",
                "external_ref": "1548",
                "title": None,
                "status": "running",
                "metadata": {},
            },
        ),
        (
            "event",
            {
                "session_id": "s1",
                "event_type": "llm_call",
                "role": None,
                "backend": "nvidia:some-model",
                "level": None,
                "content": "patch applied",
                "metadata": {},
            },
        ),
        (
            "session_end",
            {"id": "s1", "fields": {"status": "succeeded", "ended_at": "2026-08-24T00:00:00Z"}},
        ),
    ]

    _run_loop_until_idle(monkeypatch, client, items, idle_wait=0.4)

    tables_hit = {name for name, _op, _payload, _filters in client.calls}
    assert tables_hit == {"sparkleforge_sessions", "sparkleforge_history_events"}

    session_calls = [c for c in client.calls if c[0] == "sparkleforge_sessions"]
    assert any(op == "insert" and payload["id"] == "s1" for _n, op, payload, _f in session_calls)
    assert any(
        op == "update" and payload["status"] == "succeeded" and filters == {"id": "s1"}
        for _n, op, payload, filters in session_calls
    )

    event_calls = [c for c in client.calls if c[0] == "sparkleforge_history_events"]
    assert any(
        op == "insert" and payload["backend"] == "nvidia:some-model" for _n, op, payload, _f in event_calls
    )


def test_end_to_end_helpers_enqueue_expected_shapes(monkeypatch):
    client = _FakeClient()
    monkeypatch.setattr(history, "_BATCH_MAX_WAIT_S", 0.1)
    history._queue = queue.Queue()
    history._stop_event = threading.Event()
    monkeypatch.setattr(history, "get_supabase_client", lambda: client)

    thread = threading.Thread(target=history._worker_loop, daemon=True)
    thread.start()

    session_id = history.start_history_session("repl", title="interactive session")
    history.log_history_event(session_id, "message", "hi", role="user")
    history.end_history_session(session_id, "succeeded")

    history._queue.join()
    time.sleep(0.3)
    history._stop_event.set()
    thread.join(timeout=2.0)

    assert any(
        name == "sparkleforge_sessions" and op == "insert" and payload["source"] == "repl"
        for name, op, payload, _f in client.calls
    )
    assert any(
        name == "sparkleforge_history_events" and op == "insert" and payload["role"] == "user"
        for name, op, payload, _f in client.calls
    )


def test_log_error_context_writes_to_agent_error_contexts_table(monkeypatch):
    client = _FakeClient()
    monkeypatch.setattr(history, "_BATCH_MAX_WAIT_S", 0.1)

    items = [
        (
            "error_context",
            {
                "session_id": "s1",
                "scenario_name": None,
                "error_type": "PatchApplyFailure",
                "error_message": "git apply -p1: patch does not apply",
                "execution_context": {"issue_number": "1616", "diff": "diff --git a/x b/x"},
            },
        )
    ]

    _run_loop_until_idle(monkeypatch, client, items, idle_wait=0.4)

    error_calls = [c for c in client.calls if c[0] == "agent_error_contexts"]
    assert len(error_calls) == 1
    _name, op, payload, _filters = error_calls[0]
    assert op == "insert"
    assert payload["error_type"] == "PatchApplyFailure"
    assert payload["execution_context"]["issue_number"] == "1616"


def test_log_error_context_helper_enqueues_expected_shape(monkeypatch):
    client = _FakeClient()
    monkeypatch.setattr(history, "_BATCH_MAX_WAIT_S", 0.1)
    history._queue = queue.Queue()
    history._stop_event = threading.Event()
    monkeypatch.setattr(history, "get_supabase_client", lambda: client)

    thread = threading.Thread(target=history._worker_loop, daemon=True)
    thread.start()

    history.log_error_context(
        "PatchApplyFailure",
        "boom",
        session_id="s2",
        execution_context={"issue_number": "1616"},
    )

    history._queue.join()
    time.sleep(0.3)
    history._stop_event.set()
    thread.join(timeout=2.0)

    assert any(
        name == "agent_error_contexts" and op == "insert" and payload["error_message"] == "boom"
        for name, op, payload, _f in client.calls
    )


def test_fetch_recent_patch_failures_returns_rows_when_configured(monkeypatch):
    rows = [{"error_message": "boom", "execution_context": {"apply_errors": "git apply -p1: ..."}}]
    monkeypatch.setattr(history, "get_supabase_client", lambda: _FakeSelectClient(rows))

    result = history.fetch_recent_patch_failures("1616")

    assert result == rows


def test_fetch_recent_patch_failures_fails_open_without_supabase(monkeypatch):
    monkeypatch.setattr(history, "get_supabase_client", lambda: None)

    assert history.fetch_recent_patch_failures("1616") == []


def test_fetch_recent_patch_failures_fails_open_on_query_error(monkeypatch):
    class _BoomClient:
        def table(self, _name):
            raise RuntimeError("network down")

    monkeypatch.setattr(history, "get_supabase_client", lambda: _BoomClient())

    assert history.fetch_recent_patch_failures("1616") == []


def test_local_sqlite_persists_sessions_turns_and_cleanup_without_supabase(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARKLEFORGE_HISTORY_DB", str(tmp_path / "local_history.db"))
    monkeypatch.setattr(history, "get_supabase_client", lambda: None)

    sid = history.start_history_session("mcp", title="한화시스템 주가 전망은?")
    history.log_history_event(sid, "message", "한화시스템 주가 전망은?", role="user")
    history.log_history_event(sid, "step", "Completed stage: analyze_objectives", role="system")
    history.log_history_event(sid, "message", "방산 수주 호조로 긍정적", role="assistant")
    history.end_history_session(sid, "succeeded")

    sessions = history.list_history_sessions()
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == sid
    assert sessions[0]["status"] == "succeeded"
    assert sessions[0]["turn_count"] == 1
    assert sessions[0]["event_count"] == 3

    # Multi-turn resume on same session_id increments turn_count and preserves history
    resumed_sid = history.start_history_session("mcp", session_id=sid, title="ignored override")
    assert resumed_sid == sid
    history.log_history_event(sid, "message", "LIG넥스원과 비교해줘", role="user")
    history.log_history_event(sid, "message", "양사 비교 요약", role="assistant")
    history.end_history_session(sid, "succeeded")

    detail = history.get_history_session(sid)
    assert detail is not None
    assert detail["turn_count"] == 2
    assert detail["title"] == "한화시스템 주가 전망은?"
    turns = history.get_session_conversation_turns(sid)
    assert [t["role"] for t in turns] == ["user", "assistant", "user", "assistant"]
    assert turns[2]["content"] == "LIG넥스원과 비교해줘"

    assert history.delete_history_session(sid) is True
    assert history.get_history_session(sid) is None

    # clear_history_sessions preserves running sessions when keep_running=True
    s_done = history.start_history_session("sdk", title="done")
    history.end_history_session(s_done, "succeeded")
    s_run = history.start_history_session("sdk", title="active")
    removed = history.clear_history_sessions(keep_running=True)
    assert removed == 1
    remaining_ids = [s["session_id"] for s in history.list_history_sessions()]
    assert remaining_ids == [s_run]
    history.stop_history_worker()
