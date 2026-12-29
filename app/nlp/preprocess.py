from __future__ import annotations

import re
import unicodedata

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_WHITESPACE_RE = re.compile(r"\s+")
_PLACEHOLDER_RE = re.compile(r"\{\{[^}]+\}\}")


def normalize_text(
    text: str,
    *,
    strip_handles: bool = False,
    keep_placeholders: bool = True,
) -> str:
    """Light, reversible-enough normalization for classical ML.

    We do not lemmatize by default: TF-IDF + linear models work well on
    slightly noisy customer text, and heavy stemming can collapse intent cues.
    """
    if text is None:
        return ""
    value = unicodedata.normalize("NFKC", str(text))
    value = value.replace("\u200b", " ")
    if not keep_placeholders:
        value = _PLACEHOLDER_RE.sub(" ", value)
    value = _URL_RE.sub(" ", value)
    if strip_handles:
        value = _MENTION_RE.sub(" ", value)
    value = _HASHTAG_RE.sub(r"\1", value)
    value = value.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    value = _WHITESPACE_RE.sub(" ", value).strip()
    return value
