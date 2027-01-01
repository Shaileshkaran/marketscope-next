"""Daily 5paisa login helper: capture the OAuth RequestToken and save it to .env.

You still sign in (client code, PIN, OTP) on 5paisa's own page. The token is never printed.
"""

from __future__ import annotations

import os
import queue
import re
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from engine import broker_5paisa as broker  # noqa: E402

ENV_PATH = ROOT_DIR / ".env"
TOKEN_KEY = "5PAISA_RESPONSE_TOKEN"
LOGIN_URL = "https://dev-openapi.5paisa.com/WebVendorLogin/VLogin/Index"
DEFAULT_RESPONSE_URL = "http://127.0.0.1:5511/callback"
TIMEOUT_SECONDS = 600
_JWT_RE = re.compile(r"^[\w-]+\.[\w-]+\.[\w-]+$")


def extract_token(text: str) -> str:
    """Accept a bare token, a redirected URL, or a query string / form body."""
    text = (text or "").strip().strip('"').strip("'")
    if _JWT_RE.match(text):
        return text
    query = text.split("?", 1)[-1].split("#", 1)[0]
    for key, value in parse_qsl(query):
        if key.strip().lower() == "requesttoken" and _JWT_RE.match(value.strip()):
            return value.strip()
    return ""


def update_env(path: Path, token: str) -> None:
    """Set the token on its first line and drop duplicates, which the loaders ignore."""
    text = path.read_bytes().decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    pattern = re.compile(rf"^\s*{TOKEN_KEY}\s*=")
    lines, written = [], False
    for line in text.splitlines():
        if not pattern.match(line):
            lines.append(line)
        elif not written:
            lines.append(f"{TOKEN_KEY}={token}")
            written = True
    if not written:
        lines.append(f"{TOKEN_KEY}={token}")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes((newline.join(lines) + newline).encode("utf-8"))
    os.replace(tmp, path)


def _start_callback_server(response_url: str, found: queue.Queue):
    target = urlsplit(response_url)
    if target.hostname not in ("127.0.0.1", "localhost"):
        return None

    class Handler(BaseHTTPRequestHandler):
        def _handle(self, payload: str) -> None:
            token = extract_token(payload)
            message = "Token received. Check your terminal." if token else "No RequestToken found."
            self.send_response(200 if token else 400)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(message.encode("utf-8"))
            if token:
                found.put(token)

        def do_GET(self):
            self._handle(self.path)

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length).decode("utf-8", errors="ignore")
            self._handle(body if extract_token(body) else self.path)

        def log_message(self, *args):  # request lines contain the token
            pass

    try:
        server = ThreadingHTTPServer(("127.0.0.1", target.port or 80), Handler)
    except OSError:
        return None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _read_pasted(found: queue.Queue) -> None:
    while True:
        try:
            text = input()
        except (EOFError, OSError):
            return
        token = extract_token(text)
        if token:
            found.put(token)
        elif text.strip():
            print("That has no RequestToken. Paste the full redirected URL.")


def main() -> int:
    broker.load_dotenv_if_present()
    creds, missing = broker._read_app_creds()
    if missing or not ENV_PATH.exists():
        print("Missing in .env: " + (", ".join(missing) or "the .env file itself"))
        return 1

    response_url = os.environ.get("FIVEPAISA_RESPONSE_URL", "").strip() or DEFAULT_RESPONSE_URL
    login_url = LOGIN_URL + "?" + urlencode(
        {"VendorKey": creds["USER_KEY"], "ResponseURL": response_url, "State": "marketscope"}
    )
    found: queue.Queue = queue.Queue()
    server = _start_callback_server(response_url, found)

    print("Opening 5paisa login in your browser. Sign in there.")
    if server:
        print("The token will be captured automatically after login.")
    print("If it is not, copy the URL from the address bar, paste it here and press Enter.")
    webbrowser.open(login_url)
    threading.Thread(target=_read_pasted, args=(found,), daemon=True).start()

    deadline = time.monotonic() + TIMEOUT_SECONDS
    try:
        while time.monotonic() < deadline:
            try:
                token = found.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                broker._exchange_request_token(None, creds, token)
            except Exception as exc:
                print(f"5paisa rejected the token: {str(exc).replace(token, '<token>')}")
                continue
            update_env(ENV_PATH, token)
            print("Success: .env updated and today's access token saved.")
            print("Restart MarketScope if it is already running.")
            return 0
        print("Timed out waiting for the login.")
        return 1
    except KeyboardInterrupt:
        print("Cancelled.")
        return 1
    finally:
        if server:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    sys.exit(main())
