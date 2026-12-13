"""Anonymous feedback from the page, passed on over HTTPS (Render's free plan blocks SMTP).

Two ways, set in the environment (Render > Environment); the first one set wins:

1. A webhook, e.g. a Google Apps Script web app that adds a row to a Google Sheet and emails
   the owner from their own Gmail (script and steps in docs/hosting.md):
       FEEDBACK_WEBHOOK_URL     the web app URL
       FEEDBACK_WEBHOOK_SECRET  a shared secret the script checks, so only this server can post
2. Resend (https://resend.com):
       RESEND_API_KEY, FEEDBACK_TO, and optionally FEEDBACK_FROM (default
       "Podcast feedback <onboarding@resend.dev>", delivered only to the Resend account's address)

With neither, the page shows no feedback link. What is sent holds only the text and the time:
no IP, cookie or browser details, so the feedback stays anonymous.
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


def _post_json(url: str, payload: dict, headers: Optional[dict] = None) -> str:
    request = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              "User-Agent": "podcast-agent-feedback", **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            reply = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"{url.split('/')[2]} returned {exc.code}: {detail}") from exc
    return reply


def webhook_sender_from_env() -> Optional[Sender]:
    url = os.environ.get("FEEDBACK_WEBHOOK_URL", "").strip()
    if not url.startswith("https://"):
        return None
    secret = os.environ.get("FEEDBACK_WEBHOOK_SECRET", "")

    def send(subject: str, text: str) -> None:
        # Apps Script answers a POST with a redirect to its output; urllib follows it with a GET
        reply = _post_json(url, {"secret": secret, "subject": subject, "text": text})
        if reply and '"ok":false' in reply.replace(" ", ""):
            raise RuntimeError(f"Feedback webhook refused the message: {reply[:200]}")

    return send


def sender_from_env() -> Optional[Sender]:
    return webhook_sender_from_env() or resend_sender_from_env()


def resend_sender_from_env() -> Optional[Sender]:
    api_key = os.environ.get("RESEND_API_KEY", "").strip()
    to = os.environ.get("FEEDBACK_TO", "").strip()
    if not api_key or not to:
        return None
    sender = os.environ.get("FEEDBACK_FROM", "").strip() or DEFAULT_FROM

    def send(subject: str, text: str) -> None:
        _post_json(RESEND_URL, {"from": sender, "to": [to], "subject": subject, "text": text},
                   {"Authorization": f"Bearer {api_key}"})

    return send
