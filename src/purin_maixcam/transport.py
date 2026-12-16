"""Keep authenticated media, device credentials and pairing on the configured origin."""

from __future__ import annotations

import ssl
from http.client import HTTPMessage
from typing import IO
from urllib.request import HTTPRedirectHandler, HTTPSHandler, OpenerDirector, Request, build_opener


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self, req: Request, fp: IO[bytes], code: int, msg: str, headers: HTTPMessage, newurl: str
    ) -> None:
        return None


def device_opener(context: ssl.SSLContext | None = None) -> OpenerDirector:
    return build_opener(_NoRedirect(), HTTPSHandler(context=context))
