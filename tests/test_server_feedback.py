import json

from podcast_skill.server import feedback


def test_needs_key_and_address(monkeypatch):
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    monkeypatch.setenv("FEEDBACK_TO", "me@example.com")
    assert feedback.resend_sender_from_env() is None


def test_sends_through_resend(monkeypatch):
    monkeypatch.setenv("RESEND_API_KEY", "re_test")
    monkeypatch.setenv("FEEDBACK_TO", "me@example.com")
    monkeypatch.delenv("FEEDBACK_FROM", raising=False)
    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{}"

    def fake_urlopen(request, timeout):
        seen["url"], seen["auth"] = request.full_url, request.get_header("Authorization")
        seen["body"] = json.loads(request.data)
        return Response()

    monkeypatch.setattr(feedback.urllib.request, "urlopen", fake_urlopen)
    feedback.resend_sender_from_env()("subject", "שלום")
    assert seen["url"] == feedback.RESEND_URL and seen["auth"] == "Bearer re_test"
    assert seen["body"] == {"from": feedback.DEFAULT_FROM, "to": ["me@example.com"], "subject": "subject", "text": "שלום"}


def test_webhook_wins_and_sends_the_secret(monkeypatch):
    monkeypatch.setenv("FEEDBACK_WEBHOOK_URL", "https://script.google.com/macros/s/abc/exec")
    monkeypatch.setenv("FEEDBACK_WEBHOOK_SECRET", "s3")
    monkeypatch.setenv("RESEND_API_KEY", "re_test")
    monkeypatch.setenv("FEEDBACK_TO", "me@example.com")
    seen = []

    class Response:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return self.body

    monkeypatch.setattr(feedback.urllib.request, "urlopen",
                        lambda request, timeout: seen.append((request.full_url, json.loads(request.data)))
                        or Response(b'{"ok": true}'))
    feedback.sender_from_env()("subject", "שלום")
    assert seen == [("https://script.google.com/macros/s/abc/exec", {"secret": "s3", "subject": "subject", "text": "שלום"})]

    monkeypatch.setattr(feedback.urllib.request, "urlopen", lambda request, timeout: Response(b'{"ok": false}'))
    try:
        feedback.sender_from_env()("subject", "x")
    except RuntimeError:
        pass
    else:
        raise AssertionError("a refused message must raise")
