from __future__ import annotations

import contextlib
import fcntl
import http.server
import io
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from urllib.request import urlopen

from gemini_bridge.lifecycle import Lifecycle, MARKER_NAME
from tests.helpers import MODEL, TEST_KEY, TEST_TOKEN, base_limits

ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class ScriptLifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.log_dir = self.dir / "logs"
        self.log_dir.mkdir()
        self.port = free_port()
        self.pidfile = self.log_dir / "bridge.pid"
        self.service_log = self.log_dir / "service.log"
        self.lock = self.log_dir / "start.lock"
        self.config = self._make_config(self.dir / "config.json")
        self.env = os.environ.copy()
        self.env.update(
            {
                "BRIDGE_PIDFILE": str(self.pidfile),
                "BRIDGE_SERVICELOG": str(self.service_log),
                "BRIDGE_LOCKFILE": str(self.lock),
            }
        )
        self._direct_process = None

    def tearDown(self) -> None:
        if self._direct_process is not None:
            self._direct_process.poll()
            if self._direct_process.returncode is None:
                self._direct_process.terminate()
                try:
                    self._direct_process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._direct_process.kill()
                    self._direct_process.wait(timeout=5)
        if self.pidfile.exists():
            self._run("stop.sh")
        self.tmp.cleanup()

    def _make_config(
        self,
        path: Path,
        *,
        token_path: Path | None = None,
        create_token: bool = True,
    ) -> Path:
        token = token_path or (self.dir / "local-token")
        key = self.dir / "gemini-key"
        if create_token:
            token.write_text(TEST_TOKEN, encoding="utf-8")
        key.write_text(TEST_KEY, encoding="utf-8")
        config = {
            "server": {
                "host": "127.0.0.1",
                "port": self.port,
                "access_token_file": str(token),
                "max_request_bytes": 16 * 1024 * 1024,
            },
            "upstream": {
                "base_url": "http://127.0.0.1:9",
                "api_version": "v1beta",
                "api_key_file": str(key),
                "proxy_url": None,
                "models": [MODEL],
            },
            "limits": base_limits(),
            "logging": {
                "file": str(self.log_dir / "bridge.jsonl"),
                "max_bytes": 1024 * 1024,
                "backup_count": 2,
            },
        }
        path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        return path

    def _run(self, name: str, *args: str, config: Path | None = None, timeout: float = 40) -> subprocess.CompletedProcess[str]:
        target = config or self.config
        return subprocess.run(
            [str(ROOT / "scripts" / name), str(target), *args],
            cwd=ROOT,
            env=self.env,
            text=True,
            capture_output=True,
            timeout=timeout,
        )

    def _events(self) -> list[dict]:
        path = self.log_dir / "lifecycle.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _marker(self) -> dict:
        return json.loads((self.log_dir / MARKER_NAME).read_text(encoding="utf-8"))

    def _healthy(self) -> dict | None:
        try:
            with urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception:
            return None

    def _wait_healthy(self, timeout: float = 5.0) -> dict | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            health = self._healthy()
            if health is not None:
                return health
            time.sleep(0.05)
        return None

    def test_start_repeat_stop_restart_records_lifecycle(self):
        started = self._run("start.sh")
        self.assertEqual(started.returncode, 0, started.stderr)
        health = self._wait_healthy()
        assert health is not None
        self.assertEqual(health["version"], "1.0.0-alpha.10")
        marker = self._marker()
        self.assertEqual(marker["run_id"], health["run_id"])
        self.assertEqual(marker["pid"], health["pid"])
        events = self._events()
        self.assertIn("start_begin", [event["event"] for event in events])
        self.assertIn("health_ok", [event["event"] for event in events])
        start_count = sum(1 for event in events if event["event"] == "start_begin")

        repeated = self._run("start.sh")
        self.assertEqual(repeated.returncode, 0, repeated.stderr)
        self.assertIn("already running", repeated.stdout)
        self.assertEqual(
            sum(1 for event in self._events() if event["event"] == "start_begin"),
            start_count,
        )

        stopped = self._run("stop.sh")
        self.assertEqual(stopped.returncode, 0, stopped.stderr)
        time.sleep(0.2)
        events = self._events()
        self.assertEqual(events[-1]["event"], "process_exit")
        self.assertEqual(events[-1]["outcome"], "normal")
        self.assertEqual(self._marker()["state"], "exited")
        self.assertIsNone(self._healthy())

        restarted = self._run("start.sh")
        self.assertEqual(restarted.returncode, 0, restarted.stderr)
        events = self._events()
        self.assertIn("previous_exit_confirmed", [event["event"] for event in events])
        self.assertNotIn("previous_exit_unconfirmed", [event["event"] for event in events])
        self._run("stop.sh")

    def test_forced_kill_reports_previous_exit_unconfirmed(self):
        started = self._run("start.sh")
        self.assertEqual(started.returncode, 0, started.stderr)
        health = self._wait_healthy()
        assert health is not None
        os.kill(health["pid"], signal.SIGKILL)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                os.kill(health["pid"], 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)

        restarted = self._run("start.sh")
        self.assertEqual(restarted.returncode, 0, restarted.stderr)
        events = self._events()
        self.assertIn(
            "previous_exit_unconfirmed",
            [event["event"] for event in events],
        )
        self.assertNotIn("previous_exit_confirmed", [event["event"] for event in events][-3:])
        self._run("stop.sh")

    def test_corrupt_marker_reports_unknown(self):
        started = self._run("start.sh")
        self.assertEqual(started.returncode, 0, started.stderr)
        self._run("stop.sh")
        (self.log_dir / MARKER_NAME).write_text("{bad json", encoding="utf-8")
        restarted = self._run("start.sh")
        self.assertEqual(restarted.returncode, 0, restarted.stderr)
        events = [event for event in self._events() if event["event"] == "previous_exit_unknown"]
        self.assertTrue(events)
        self.assertEqual(events[-1]["reason"], "invalid_marker")
        self._run("stop.sh")

    def test_stale_pid_is_removed_without_killing_other_processes(self):
        self.pidfile.write_text("999999\n", encoding="utf-8")
        result = self._run("start.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("removed stale pid file", result.stderr)
        self.assertIsNotNone(self._wait_healthy())
        self._run("stop.sh")

    def test_missing_token_start_fails_cleanly(self):
        bad = self._make_config(
            self.dir / "bad.json",
            token_path=self.dir / "does-not-exist-token",
            create_token=False,
        )
        result = self._run("start.sh", config=bad)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("process_exited_before_healthy", result.stderr)
        self.assertFalse(self.pidfile.exists())
        self.assertIsNone(self._healthy())

    def test_port_occupied_start_fails_cleanly(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", self.port))
        listener.listen(1)
        try:
            result = self._run("start.sh")
        finally:
            listener.close()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("start failed", result.stderr)
        self.assertFalse(self.pidfile.exists())
        self.assertIsNone(self._healthy())

    def test_start_management_lock_blocks_a_second_start(self):
        with self.lock.open("w") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = self._run("start.sh", timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("start_in_progress", result.stderr)
        self.assertFalse(self.pidfile.exists())
        self.assertIsNone(self._healthy())

    def test_wrong_health_version_is_rejected(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                payload = json.dumps(
                    {
                        "ok": True,
                        "service": "gemini-bridge",
                        "version": "0.0.0-wrong",
                        "run_id": "wrong",
                        "pid": 1,
                        "process_start": "x",
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):  # noqa: A002
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = self._run("start.sh")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("version", result.stderr)
        self.assertFalse(self.pidfile.exists())

    def test_direct_run_records_start_and_exit_without_health_ok(self):
        process = subprocess.Popen(
            [str(ROOT / "scripts" / "run.sh"), str(self.config)],
            cwd=ROOT,
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._direct_process = process
        health = self._wait_healthy()
        assert health is not None
        events = self._events()
        self.assertIn("start_begin", [event["event"] for event in events])
        self.assertNotIn("health_ok", [event["event"] for event in events])
        process.terminate()
        process.wait(timeout=5)
        time.sleep(0.2)
        events = self._events()
        self.assertIn("cleanup_done", [event["event"] for event in events])
        self.assertEqual(events[-1]["event"], "process_exit")
        self.assertEqual(events[-1]["outcome"], "normal")
        self._direct_process = None

    def test_unwritable_lifecycle_log_warns_once_and_keeps_marker(self):
        self.log_dir.joinpath("lifecycle.jsonl").mkdir()
        stderr = io.StringIO()
        lifecycle = Lifecycle(self.log_dir, "testrun12345678")
        with contextlib.redirect_stderr(stderr):
            lifecycle.start()
            lifecycle.start_failed("synthetic")
        self.assertTrue((self.log_dir / MARKER_NAME).exists())
        self.assertEqual(stderr.getvalue().count("lifecycle diagnostics unavailable"), 1)


if __name__ == "__main__":
    unittest.main()
