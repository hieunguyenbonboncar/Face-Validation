"""Frame source abstraction.

Phase 0-5 reads from a webcam or a video file. Phase 6 will add a shared-memory
source on the RK3576 board. Nothing downstream of this interface may know or
care which one it is talking to.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType

from face_validation.types import Frame


class FrameSource(ABC):
    """A source of frames, opened once and read until exhausted."""

    @abstractmethod
    def open(self) -> None:
        """Acquire the underlying device or file. Raises on failure."""

    @abstractmethod
    def read(self) -> Frame | None:
        """Return the next frame, or None when the source is exhausted."""

    @abstractmethod
    def close(self) -> None:
        """Release resources. Must be safe to call more than once."""

    @property
    @abstractmethod
    def width(self) -> int: ...

    @property
    @abstractmethod
    def height(self) -> int: ...

    @property
    @abstractmethod
    def fps(self) -> float:
        """Nominal frames per second. Best-effort; not all sources know this."""

    def __enter__(self) -> FrameSource:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
