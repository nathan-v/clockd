"""https backends verify certificates and trust a private CA via SSL_CERT_FILE."""

from __future__ import annotations

import json
import shutil
import ssl
import subprocess
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from clockd.services.detector import CoralAPIDetector, DetectorUnavailableError

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)

pytestmark = pytest.mark.skipif(shutil.which("openssl") is None, reason="needs the openssl CLI")

OPENSSL_CNF = """
[req]
distinguished_name = dn
prompt = no
[dn]
CN = clockd test
[ca]
basicConstraints = critical,CA:TRUE
keyUsage = critical,keyCertSign,cRLSign
subjectKeyIdentifier = hash
[leaf]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature,keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = IP:127.0.0.1
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid
"""


def _openssl(cwd, *args):
    subprocess.run(["openssl", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture(scope="module")
def certs(tmp_path_factory):
    """A throwaway private CA and a 127.0.0.1 certificate signed by it."""
    d = tmp_path_factory.mktemp("certs")
    (d / "cnf").write_text(OPENSSL_CNF)
    new_key = ["-newkey", "rsa:2048", "-nodes", "-config", "cnf"]
    _openssl(
        d, "req", "-x509", *new_key, "-extensions", "ca", "-subj", "/CN=clockd test CA",
        "-days", "2", "-keyout", "ca.key", "-out", "ca.crt",
    )  # fmt: skip
    _openssl(d, "req", "-new", *new_key, "-keyout", "leaf.key", "-out", "leaf.csr")
    _openssl(
        d, "x509", "-req", "-in", "leaf.csr", "-CA", "ca.crt", "-CAkey", "ca.key",
        "-set_serial", "2", "-days", "2", "-extfile", "cnf", "-extensions", "leaf",
        "-out", "leaf.crt",
    )  # fmt: skip
    return d


@pytest.fixture(autouse=True)
def fresh_opener():
    """urlopen caches one opener, and its TLS context, for the whole process.

    A deployment sets SSL_CERT_FILE before startup so that is fine there, but
    here each test needs the variable read again.
    """
    urllib.request.install_opener(None)
    yield
    urllib.request.install_opener(None)


@pytest.fixture
def https_coralapi(certs):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps(
                {"results": [{"box": [0.25, 0.125, 0.75, 0.375], "label": "car", "score": 0.9}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certs / "leaf.crt", certs / "leaf.key")
    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.socket = ctx.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"https://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def test_private_ca_trusted_via_ssl_cert_file(https_coralapi, certs, monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", str(certs / "ca.crt"))
    detections = CoralAPIDetector(url=https_coralapi, timeout=5).detect(FRAME)
    assert list(detections.class_id) == [2]


def test_untrusted_ca_counts_as_unavailable(https_coralapi, monkeypatch):
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    with pytest.raises(DetectorUnavailableError, match="CERTIFICATE_VERIFY_FAILED"):
        CoralAPIDetector(url=https_coralapi, timeout=5).detect(FRAME)
