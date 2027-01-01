import contextlib
import io
import os
import socket
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

import requests

from engine import refresh_5paisa_token as refresh

TOKEN = "aaa.bbb-1.ccc_2"


class RefreshTokenTests(unittest.TestCase):
    def test_requests_does_not_send_the_blocked_default_user_agent(self):
        agent = requests.Session().headers["User-Agent"]
        self.assertNotIn("python-requests", agent)

    def test_extract_token(self):
        self.assertEqual(refresh.extract_token(TOKEN), TOKEN)
        self.assertEqual(
            refresh.extract_token(f"https://x.test/cb?RequestToken={TOKEN}&state=marketscope"), TOKEN
        )
        self.assertEqual(refresh.extract_token("https://x.test/cb?state=marketscope"), "")

    def test_update_env_replaces_first_line_and_drops_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_bytes(b"A=1\r\n5PAISA_RESPONSE_TOKEN=old\r\nB=2\r\n5PAISA_RESPONSE_TOKEN=older\r\n")
            refresh.update_env(env, TOKEN)
            self.assertEqual(
                env.read_bytes(), f"A=1\r\n5PAISA_RESPONSE_TOKEN={TOKEN}\r\nB=2\r\n".encode()
            )

    def test_redirect_is_captured_and_rejected_token_is_not_saved(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}/callback"

        def redirect(_login_url):
            def send():
                for token in ("bad.bad.bad", TOKEN):
                    urllib.request.urlopen(f"{url}?RequestToken={token}", timeout=5).read()

            threading.Thread(target=send, daemon=True).start()

        def exchange(_client, _creds, token):
            if token != TOKEN:
                raise RuntimeError("rejected")

        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / ".env"
            env.write_text("A=1\n", encoding="utf-8")
            output = io.StringIO()
            with mock.patch.object(refresh, "ENV_PATH", env), \
                    mock.patch.dict(os.environ, {"FIVEPAISA_RESPONSE_URL": url}), \
                    mock.patch.object(refresh.broker, "load_dotenv_if_present"), \
                    mock.patch.object(refresh.broker, "_read_app_creds", return_value=({"USER_KEY": "k"}, [])), \
                    mock.patch.object(refresh.broker, "_exchange_request_token", side_effect=exchange), \
                    mock.patch.object(refresh.webbrowser, "open", side_effect=redirect), \
                    mock.patch.object(refresh, "_read_pasted"), \
                    contextlib.redirect_stdout(output):
                self.assertEqual(refresh.main(), 0)
            self.assertEqual(env.read_text(encoding="utf-8"), f"A=1\n5PAISA_RESPONSE_TOKEN={TOKEN}\n")
            self.assertNotIn(TOKEN, output.getvalue())


if __name__ == "__main__":
    unittest.main()
