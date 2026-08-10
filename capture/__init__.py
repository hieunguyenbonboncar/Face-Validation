"""Frame sources."""

from capture.base import FrameSource
from capture.video_file import VideoFileSource
from capture.webcam import WebcamSource

__all__ = ["FrameSource", "VideoFileSource", "WebcamSource"]
