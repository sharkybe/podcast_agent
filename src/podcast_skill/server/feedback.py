"""Anonymous feedback from the page, sent by email through Resend (https://resend.com).

Render's free plan blocks outbound SMTP, so mail goes out over Resend's HTTPS API instead.
Set in the environment (Render > Environment):

    RESEND_API_KEY   the Resend API key
    FEEDBACK_TO      the address that gets the feedback
    FEEDBACK_FROM    optional sender; default "Podcast feedback <onboarding@resend.dev>", which
                     Resend only delivers to the address the Resend account was opened with

Without RESEND_API_KEY and FEEDBACK_TO the page shows no feedback link. The email holds only
the text and the time: no IP, cookie or browser details, so the feedback stays anonymous.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Callable, Optional

RESEND_URL = "https://api.resend.com/emails"
DEFAULT_FROM = "Podcast feedback <onboarding@resend.dev>"

# (subject, text) -> None; raises on failure
Sender = Callable[[str, str], None]


def resend_sender_from_env() -> Optional[Sender]:
    api_key = os.environ.get("RESEND_API_KEY", "").strip()
    to = os.environ.get("FEEDBACK_TO", "").strip()
    if not api_key or not to:
        return None
    sender = os.environ.get("FEEDBACK_FROM", "").strip() or DEFAULT_FROM

    def send(subject: str, text: str) -> None:
        body = json.dumps({"from": sender, "to": [to], "subject": subject, "text": text}).encode()
        request = urllib.request.Request(RESEND_URL, data=body, method="POST", headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "podcast-agent-feedback",
        })
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"Resend returned {exc.code}: {detail}") from exc

    return send
