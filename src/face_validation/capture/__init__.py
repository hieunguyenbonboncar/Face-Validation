"""Frame sources."""

from face_validation.capture.base import FrameSource
from face_validation.capture.video_file import VideoFileSource
from face_validation.capture.webcam import WebcamSource

__all__ = ["FrameSource", "VideoFileSource", "WebcamSource"]
