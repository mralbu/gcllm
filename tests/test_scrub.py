import pytest
from hypothesis import given
from hypothesis import strategies as st

from gcllm import scrub

FAKE_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"  # split so this file does not look like it holds a key


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("-----BEGIN OPENSSH PRIVATE KEY-----\nabc", "private key"),
        (f"aws_access_key_id = {FAKE_KEY}", "AWS access key"),
        ("token: ghp_" + "a1B2" * 9, "GitHub token"),
        ("xoxb-" + "1234567890-abcdef", "Slack token"),
        ("OPENAI_API_KEY=sk-" + "a1b2c3d4" * 4, "API key"),
        ("postgres://admin:hunter2secret@db.example.com/app", "password in a URL"),
        ('password = "' + "Zx9" * 8 + '"', "assigned secret"),
    ],
)
def test_credentials_are_spotted(text: str, kind: str) -> None:
    assert kind in scrub.find_secrets(text)


@pytest.mark.parametrize(
    "text",
    [
        "def main():\n    return 2\n",
        "password = input('Password: ')",
        'token = os.environ["API_TOKEN"]',
        "https://example.com/docs/page.html",
        "sha256 = 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
        "skip-this-test-when-offline",
    ],
)
def test_ordinary_code_is_not_flagged(text: str) -> None:
    assert scrub.find_secrets(text) == []


@given(st.text(alphabet="abcdefghijklmnopqrstuvwxyz \n", max_size=200))
def test_plain_prose_is_never_flagged(text: str) -> None:
    assert scrub.find_secrets(text) == []


def test_paths_that_usually_hold_credentials() -> None:
    paths = [".env", "deploy/.env.production", "keys/server.pem", "home/.ssh/id_ed25519"]
    assert scrub.sensitive_paths([*paths, "src/app.py", "docs/environment.md"]) == paths
