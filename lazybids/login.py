"""Public OAuth client. Tokens live only in the calling process."""

import secrets
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit

import requests
from authlib.integrations.requests_client import OAuth2Session


def browser_login(config, client_id):
    class Callback(BaseHTTPRequestHandler):
        def do_GET(self):
            if urlsplit(self.path).path != "/callback":
                self.send_error(404)
                return
            self.server.callback = self.path
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"Return to LazyBIDS to check sign-in.")

        def log_message(self, *args):
            pass  # Never log authorization codes.

    with HTTPServer(("127.0.0.1", 0), Callback) as server:
        origin = f"http://127.0.0.1:{server.server_port}"
        client = OAuth2Session(
            client_id,
            redirect_uri=origin + "/callback",
            scope="openid",
            code_challenge_method="S256",
            token_endpoint_auth_method="none",
        )
        verifier = secrets.token_urlsafe(48)
        url, state = client.create_authorization_url(
            config["authorization_endpoint"], code_verifier=verifier
        )
        if not webbrowser.open(url):
            raise RuntimeError("Browser unavailable. Use method='device' instead.")
        server.timeout = 180
        server.handle_request()
        if not hasattr(server, "callback"):
            raise TimeoutError("No login callback. Try method='device' on remote hosts.")
        return client.fetch_token(
            config["token_endpoint"],
            authorization_response=origin + server.callback,
            state=state,
            code_verifier=verifier,
            timeout=30,
        )["access_token"]


def device_login(config, client_id):
    response = requests.post(
        config["device_authorization_endpoint"],
        data={"client_id": client_id, "scope": "openid"},
        timeout=30,
    )
    response.raise_for_status()
    device = response.json()
    print("Open", device["verification_uri"], "and enter", device["user_code"])
    interval = device.get("interval", 5)
    deadline = time.monotonic() + device["expires_in"]
    while time.monotonic() + interval < deadline:
        time.sleep(interval)
        response = requests.post(
            config["token_endpoint"],
            data={
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                "device_code": device["device_code"],
                "client_id": client_id,
            },
            timeout=30,
        )
        body = response.json()
        if body.get("error") == "slow_down":
            interval += 5
        elif body.get("error") != "authorization_pending":
            response.raise_for_status()
            return body["access_token"]
    raise TimeoutError("Device authorization expired")
