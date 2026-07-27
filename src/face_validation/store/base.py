"""Template store abstraction.

A store persists one `FaceTemplate` (multi-vector) per subject and answers
recognition queries. SQLite is the local backend; Qdrant or a server DB can be
added later behind this same interface without touching callers.

Recognition (`match`) is a default here rather than per-backend: at the scale of
one bus (hundreds of subjects, a few vectors each) loading every template and
comparing in numpy is fast and keeps the matching logic in exactly one place —
`embed.template.match_templates`. A backend with native vector search (Qdrant)
can override `match` when that stops being true.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType

import numpy as np

from face_validation.embed.template import FaceTemplate, TemplateMatch, match_templates


class TemplateStore(ABC):
    @abstractmethod
    def upsert(self, template: FaceTemplate) -> None:
        """Insert or replace the template for `template.subject_id`."""

    @abstractmethod
    def get(self, subject_id: str) -> FaceTemplate | None: ...

    @abstractmethod
    def all(self) -> list[FaceTemplate]:
        """Return every stored template. The basis for `match`."""

    @abstractmethod
    def delete(self, subject_id: str) -> bool:
        """Remove a subject's template. Returns True if one was removed."""

    @abstractmethod
    def count(self) -> int: ...

    def close(self) -> None:  # noqa: B027 - intentional no-op default; not all stores hold resources
        """Release resources. Safe to call more than once; no-op by default."""

    def match(
        self,
        query_embedding: np.ndarray,
        *,
        min_similarity: float,
        min_margin: float,
    ) -> TemplateMatch:
        return match_templates(
            query_embedding,
            self.all(),
            min_similarity=min_similarity,
            min_margin=min_margin,
        )

    def __enter__(self) -> TemplateStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
