"""Verify enrollment + recognition end-to-end (Phase 4 DoD).

Build a multi-vector face template per person from their enrollment images, then
query with probe images and report which person matched, the cosine score, and
the margin over the runner-up.

Layout (one folder per person; any number of images each):

    dataset/
      alice/  img1.jpg img2.jpg ...
      bob/    img1.jpg ...
      carol/  ...

Usage:

    python tools/verify_enrollment.py --enroll dataset/ --query probe.jpg
    python tools/verify_enrollment.py --enroll dataset/ --query-dir probes/

Each image is run through the real SCRFD detector + ArcFace embedder, so this
exercises the exact path the API uses. No database is involved — templates are
held in memory, which is enough to prove the recognition margin.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from face_validation.config import load_config
from face_validation.detect.scrfd import ScrfdDetector
from face_validation.embed.align import align_face
from face_validation.embed.onnx_embedder import build_embedder
from face_validation.embed.template import (
    FaceTemplate,
    TemplateBuildInput,
    build_multi_vector_template,
    match_templates,
)

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _iter_images(folder: Path):
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in _IMAGE_EXTS:
            yield p


class _Detector:
    def __init__(self, cfg) -> None:
        self._det = ScrfdDetector(cfg.detector, cfg.resolve_path(cfg.detector.model_path))

    def largest_face_landmarks(self, image):
        faces = self._det.detect(image)
        return faces[0].landmarks if faces else None


def _embed_image(path: Path, detector: _Detector, embedder):
    image = cv2.imread(str(path))
    if image is None:
        print(f"  ! cannot read {path.name}", file=sys.stderr)
        return None
    lmk = detector.largest_face_landmarks(image)
    if lmk is None:
        print(f"  ! no face in {path.name}", file=sys.stderr)
        return None
    return embedder.embed(align_face(image, lmk))


def build_templates(dataset: Path, detector: _Detector, embedder) -> list[FaceTemplate]:
    templates: list[FaceTemplate] = []
    for person_dir in sorted(p for p in dataset.iterdir() if p.is_dir()):
        frames: list[TemplateBuildInput] = []
        for i, img_path in enumerate(_iter_images(person_dir)):
            image = cv2.imread(str(img_path))
            if image is None:
                continue
            lmk = detector.largest_face_landmarks(image)
            if lmk is None:
                print(f"  ! no face in {person_dir.name}/{img_path.name}", file=sys.stderr)
                continue
            frames.append(
                TemplateBuildInput(
                    image=image,
                    landmarks=lmk,
                    angle=f"img{i}",
                    quality_score=1.0,
                    timestamp_ms=i,
                    image_id=img_path.name,
                )
            )
        if not frames:
            print(f"  ! no usable images for {person_dir.name}", file=sys.stderr)
            continue
        template = build_multi_vector_template(person_dir.name, frames, embedder)
        templates.append(template)
        print(f"enrolled {person_dir.name}: {len(template.vectors)} vectors")
    return templates


def query(path: Path, templates, detector, embedder, cfg) -> None:
    emb = _embed_image(path, detector, embedder)
    if emb is None:
        return
    match = match_templates(
        emb,
        templates,
        min_similarity=cfg.embed.match_min_similarity,
        min_margin=cfg.embed.match_min_margin,
    )
    verdict = f"MATCH -> {match.subject_id}" if match.accepted else "NO MATCH"
    print(
        f"{path.name:28} {verdict:20} score={match.score:.4f} margin={match.margin:.4f}"
        f" (best vector: {match.angle})"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify enrollment + recognition")
    ap.add_argument(
        "--enroll", type=Path, required=True, help="dataset/ with one folder per person"
    )
    ap.add_argument("--query", type=Path, help="single probe image")
    ap.add_argument("--query-dir", type=Path, help="folder of probe images")
    ap.add_argument("--config", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    detector = _Detector(cfg)
    embedder = build_embedder(cfg)
    print(f"embedder: {embedder.model_name} (dim {embedder.embedding_dim})")
    print(
        f"thresholds: min_similarity={cfg.embed.match_min_similarity} "
        f"min_margin={cfg.embed.match_min_margin}\n"
    )

    templates = build_templates(args.enroll, detector, embedder)
    if not templates:
        print("no templates enrolled", file=sys.stderr)
        return 1

    print()
    if args.query:
        query(args.query, templates, detector, embedder, cfg)
    if args.query_dir:
        for probe in _iter_images(args.query_dir):
            query(probe, templates, detector, embedder, cfg)
    if not args.query and not args.query_dir:
        print("no --query or --query-dir given; enrolled templates only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
