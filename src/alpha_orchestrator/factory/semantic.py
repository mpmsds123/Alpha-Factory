"""Find the documents closest in meaning to a field's description.

`Matcher` turns each text into a vector with a small free model that runs on this computer
(package `fastembed`; nothing is sent anywhere and no LLM money is spent). When the package
or its model is not installed, it compares the words themselves, weighted so that rare words
count more than common ones; `method` says which of the two is in use.
"""

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from alpha_orchestrator.factory.util import sha256_text

Embed = Callable[[Sequence[str]], list[list[float]]]
# The package's own default is a temporary folder, which macOS empties.
MODEL_DIR = "~/.alpha_factory/models"
_WORD = re.compile(r"[a-z]{3,}")
_FILLER = """the and for with that this from are was were has have had its their they than then
which when will can may not but into over under between each per all any more most other such
only also these those there where who whose what how why use used using based value values data"""
STOP = frozenset(_FILLER.split())


def words(text: str) -> list[str]:
    """Lower-case words without plural endings or filler words."""
    found = (w for w in _WORD.findall(text.lower().replace("_", " ")) if w not in STOP)
    return [w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in found]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    size = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / size if size else 0.0


def word_scores(query: str, docs: Mapping[int, str]) -> dict[int, float]:
    """Cosine similarity of TF-IDF word weights."""
    counts = {k: Counter(words(t)) for k, t in docs.items()}
    seen = Counter(w for c in counts.values() for w in c)
    n = len(docs)

    def weigh(c: Counter[str]) -> dict[str, float]:
        return {w: (1 + math.log(k)) * math.log((1 + n) / (1 + seen[w])) for w, k in c.items()}

    q = weigh(Counter(words(query)))
    q_size = math.sqrt(sum(v * v for v in q.values()))
    out = {}
    for key, c in counts.items():
        d = weigh(c)
        size = q_size * math.sqrt(sum(v * v for v in d.values()))
        out[key] = sum(v * d.get(w, 0.0) for w, v in q.items()) / size if size else 0.0
    return out


def local_model(name: str) -> Embed | None:
    """The on-device model, or None when it is not installed. Never downloads."""
    try:
        from fastembed import TextEmbedding

        folder = str(Path(MODEL_DIR).expanduser())
        model = TextEmbedding(model_name=name, cache_dir=folder, local_files_only=True)
    except Exception:  # the package or its model file is missing
        return None
    return lambda texts: [[float(x) for x in v] for v in model.embed(list(texts))]


class Matcher:
    def __init__(self, model: str = "", cache: str = "", embed: Embed | None = None) -> None:
        self.model = model
        self.embed = embed or (local_model(model) if model else None)
        self.path = Path(cache).expanduser() if cache else None
        self._vectors: dict[str, list[float]] = {}
        if self.embed is not None and self.path is not None and self.path.is_file():
            self._vectors = json.loads(self.path.read_text(encoding="utf-8"))

    @property
    def method(self) -> str:
        return self.model or "embedding" if self.embed is not None else "words"

    def _key(self, text: str) -> str:
        return sha256_text(f"{self.model}\x1f{text}")

    def scores(self, query: str, docs: Mapping[int, str]) -> dict[int, float]:
        """Similarity of every document to the query."""
        if self.embed is None:
            return word_scores(query, docs)
        new = [t for t in dict.fromkeys(docs.values()) if self._key(t) not in self._vectors]
        if new:
            vectors = self.embed(new)
            self._vectors.update({self._key(t): v for t, v in zip(new, vectors, strict=True)})
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self._vectors), encoding="utf-8")
        q = self.embed([query])[0]
        return {k: cosine(q, self._vectors[self._key(t)]) for k, t in docs.items()}
