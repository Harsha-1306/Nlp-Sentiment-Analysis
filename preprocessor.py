"""
Text preprocessing pipeline for sentiment analysis.

Handles raw text ingestion, cleaning, tokenisation, and feature preparation
before model training or inference.
"""

from __future__ import annotations

import re
import string
import unicodedata
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TextSample:
    """A single labelled text sample."""
    text: str
    label: Optional[str] = None   # "positive", "negative", "neutral"
    label_id: Optional[int] = None
    tokens: list[str] = None
    cleaned_text: str = ""

    def __post_init__(self):
        if self.label is not None:
            self.label_id = LABEL_MAP.get(self.label.lower(), -1)


LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}
LABEL_NAMES = {v: k for k, v in LABEL_MAP.items()}


# ---------------------------------------------------------------------------
# Preprocessing steps
# ---------------------------------------------------------------------------

# Common English stop words (subset — keep sentiment-bearing words like "not")
STOP_WORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
    "your", "yours", "yourself", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them",
    "their", "theirs", "themselves", "what", "which", "who", "whom",
    "this", "that", "these", "those", "am", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "having", "do", "does",
    "did", "doing", "a", "an", "the", "and", "but", "if", "or", "as",
    "at", "by", "for", "with", "about", "of", "to", "from", "in", "on",
}


def normalise_unicode(text: str) -> str:
    """Convert unicode characters to ASCII equivalents where possible."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def remove_urls(text: str) -> str:
    """Strip HTTP/HTTPS URLs from text."""
    return re.sub(r"https?://\S+|www\.\S+", "", text)


def remove_html_tags(text: str) -> str:
    """Strip HTML tags."""
    return re.sub(r"<[^>]+>", "", text)


def remove_user_mentions(text: str) -> str:
    """Remove @username mentions (common in social media text)."""
    return re.sub(r"@\w+", "", text)


def remove_hashtags(text: str) -> str:
    """Remove #hashtag markers but keep the word."""
    return re.sub(r"#(\w+)", r"\1", text)


def expand_contractions(text: str) -> str:
    """Expand common English contractions."""
    contractions = {
        r"\bcan't\b": "cannot", r"\bwon't\b": "will not",
        r"\bdon't\b": "do not", r"\bdoesn't\b": "does not",
        r"\bdidn't\b": "did not", r"\bisn't\b": "is not",
        r"\baren't\b": "are not", r"\bwasn't\b": "was not",
        r"\bweren't\b": "were not", r"\bhadn't\b": "had not",
        r"\bhasn't\b": "has not", r"\bhaven't\b": "have not",
        r"\bwouldn't\b": "would not", r"\bcouldn't\b": "could not",
        r"\bshouldn't\b": "should not", r"\bi'm\b": "i am",
        r"\bi've\b": "i have", r"\bi'll\b": "i will",
        r"\bi'd\b": "i would", r"\bit's\b": "it is",
        r"\bhe's\b": "he is", r"\bshe's\b": "she is",
        r"\bthey're\b": "they are", r"\bwe're\b": "we are",
        r"\bthey've\b": "they have", r"\bthat's\b": "that is",
    }
    text = text.lower()
    for pattern, replacement in contractions.items():
        text = re.sub(pattern, replacement, text)
    return text


def remove_punctuation(text: str) -> str:
    """Remove punctuation characters."""
    return text.translate(str.maketrans("", "", string.punctuation))


def remove_extra_whitespace(text: str) -> str:
    """Collapse multiple spaces and strip leading/trailing whitespace."""
    return re.sub(r"\s+", " ", text).strip()


def simple_tokenise(text: str) -> list[str]:
    """Split text into word tokens (lowercase)."""
    return text.lower().split()


def remove_stop_words(tokens: list[str]) -> list[str]:
    """Filter out stop words from token list."""
    return [t for t in tokens if t not in STOP_WORDS]


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------

class TextPreprocessor:
    """
    Configurable text preprocessing pipeline.

    Steps applied in order:
      1. Unicode normalisation
      2. HTML tag removal
      3. URL removal
      4. Mention/hashtag handling
      5. Contraction expansion
      6. Punctuation removal
      7. Whitespace normalisation
      8. Tokenisation
      9. Stop word removal (optional)

    Usage
    -----
    preprocessor = TextPreprocessor(remove_stops=True)
    sample = preprocessor.process(TextSample(text="I can't believe it's so good!", label="positive"))
    print(sample.cleaned_text)  # "believe good"
    print(sample.tokens)        # ["believe", "good"]
    """

    def __init__(
        self,
        remove_stops: bool = True,
        expand_contractions_flag: bool = True,
        normalise_unicode_flag: bool = True,
    ):
        self.remove_stops = remove_stops
        self.expand_contractions_flag = expand_contractions_flag
        self.normalise_unicode_flag = normalise_unicode_flag

    def clean(self, text: str) -> str:
        """Apply cleaning steps and return cleaned string."""
        if self.normalise_unicode_flag:
            text = normalise_unicode(text)
        text = remove_html_tags(text)
        text = remove_urls(text)
        text = remove_user_mentions(text)
        text = remove_hashtags(text)
        if self.expand_contractions_flag:
            text = expand_contractions(text)
        text = remove_punctuation(text)
        text = remove_extra_whitespace(text)
        return text

    def tokenise(self, cleaned_text: str) -> list[str]:
        tokens = simple_tokenise(cleaned_text)
        if self.remove_stops:
            tokens = remove_stop_words(tokens)
        return tokens

    def process(self, sample: TextSample) -> TextSample:
        """Process a single TextSample in-place and return it."""
        sample.cleaned_text = self.clean(sample.text)
        sample.tokens = self.tokenise(sample.cleaned_text)
        return sample

    def process_batch(self, samples: list[TextSample]) -> list[TextSample]:
        """Process a list of TextSamples."""
        return [self.process(s) for s in samples]
