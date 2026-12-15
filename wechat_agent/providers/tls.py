"""Avoid slow per-line OpenSSL file reads on Windows."""
import os
import ssl
from pathlib import Path

import certifi


def client_verify(*, trust_env=True):
    if os.name != "nt" or (trust_env and (os.getenv("SSL_CERT_FILE") or os.getenv("SSL_CERT_DIR"))):
        return True  # Keep HTTPX's environment overrides.
    pem = Path(certifi.where()).read_text(encoding="ascii")
    return ssl.create_default_context(cadata=pem)
