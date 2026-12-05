"""Spot what looks like a credential before a change leaves the machine in a dataset."""

import re
from collections.abc import Iterable

PATTERNS = {
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "AWS access key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "GitHub token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})"),
    "Slack token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    "API key": re.compile(r"\b(?:sk|rk|pk)-[A-Za-z0-9_-]{24,}"),
    "Google API key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "JSON web token": re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\."),
    "password in a URL": re.compile(r"\b[a-z][a-z0-9+.-]*://[^/\s:@]+:[^/\s:@]{6,}@"),
    "assigned secret": re.compile(
        r"(?i)\b(?:api[_-]?key|secret|token|passwd|password)\b[\"']?\s*[:=]\s*"
        r"[\"'][A-Za-z0-9+/_=-]{20,}[\"']"
    ),
}
SENSITIVE_PATH = re.compile(
    r"(^|/)(\.env(\..+)?|id_(rsa|dsa|ecdsa|ed25519)|\.netrc|\.npmrc|\.pypirc|credentials(\.json)?)$"
    r"|\.(pem|key|p12|pfx|keystore)$"
)


def find_secrets(text: str) -> list[str]:
    """The kinds of credential `text` seems to contain."""
    return [kind for kind, pattern in PATTERNS.items() if pattern.search(text)]


def sensitive_paths(paths: Iterable[str]) -> list[str]:
    """The paths that usually hold credentials."""
    return [path for path in paths if SENSITIVE_PATH.search(path)]
