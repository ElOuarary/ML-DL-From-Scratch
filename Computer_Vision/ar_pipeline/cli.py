from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

LOGGER = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]

from .io import CameraSource, ImageDirSink, VideoFileSource, WindowSink
from .mesh import ObjMeshLoader
from .pipeline import ARAppFactory, ARPipeline
from .simulation import SyntheticScene, make_reference_image
from .types import AppConfig, FrameSink, FrameSource, Image


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(prog="ar_app.py", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="run the AR pipeline")
    run_parser.add_argument(
        "--source", choices=("camera", "file", "synthetic"), default="synthetic"
    )
    run_parser.add_argument(
        "--input", default=None, help="video file for --source file"
    )
    run_parser.add_argument("--reference", default=None, help="reference card image")
    run_parser.add_argument("--model", default=None, help="Wavefront .obj model")
    run_parser.add_argument("--frames", type=int, default=None, help="frame limit")
    run_parser.add_argument("--out", default=None, help="output image directory")
    run_parser.add_argument(
        "--compare", action="store_true", help="also compute raw pose"
    )
    run_parser.add_argument("--headless", action="store_true", default=True)
    run_parser.add_argument("--display", action="store_false", dest="headless")
    run_parser.add_argument("--noise", type=float, default=3.0)
    run_parser.add_argument("--seed", type=int, default=0)
    return parser


def _prepare_run(
    args: argparse.Namespace,
) -> tuple[_PipelineSource, FrameSink | None]:
    """Validate inputs and build the configured pipeline and source."""
    config = AppConfig(seed=args.seed)
    reference_path = Path(args.reference) if args.reference else None
    if reference_path is not None and not reference_path.is_file():
        raise ValueError(f"reference image not found: {reference_path}")
    model_path = Path(args.model) if args.model else None
    if model_path is not None and not model_path.is_file():
        raise ValueError(f"model file not found: {model_path}")
    if args.source in {"camera", "file"} and reference_path is None:
        raise ValueError("--reference is required for camera and file sources")
    if reference_path is not None:
        loaded = cv2.imread(str(reference_path))
        if loaded is None:
            raise ValueError(f"could not read reference image: {reference_path}")
        reference = cast(Image, np.asarray(loaded))
    else:
        reference = make_reference_image(config.seed)
    model = ObjMeshLoader().load(model_path) if model_path is not None else None
    intrinsics = config.intrinsics if args.source == "synthetic" else None
    pipeline = ARAppFactory(config).build(
        reference, model, compare=args.compare, intrinsics=intrinsics
    )
    source = _build_source(args, reference, config)
    sink: FrameSink | None = None
    if not args.headless:
        sink = WindowSink()
    elif args.out:
        sink = ImageDirSink(args.out)
    return _PipelineSource(pipeline, source), sink


class _PipelineSource:
    """Small holder pairing a pipeline with its frame source."""

    def __init__(self, pipeline: ARPipeline, source: FrameSource) -> None:
        self.pipeline = pipeline
        self.source = source


def _build_source(
    args: argparse.Namespace, reference: Image, config: AppConfig
) -> FrameSource:
    """Create the requested frame source."""
    if args.source == "synthetic":
        return SyntheticScene(
            reference,
            config.intrinsics,
            width=config.width,
            height=config.height,
            seed=args.seed,
            noise_sigma=args.noise,
            blur_ksize=3,
            frames=args.frames,
        )
    if args.source == "file":
        if not args.input:
            raise ValueError("--input is required for --source file")
        return VideoFileSource(args.input)
    return CameraSource(0)


def _run_loop(
    pair: _PipelineSource, sink: FrameSink | None, max_frames: int | None
) -> tuple[int, str]:
    """Process frames until exhaustion or the limit."""
    count = 0
    last_state = "n/a"
    while max_frames is None or count < max_frames:
        frame = pair.source.read()
        if frame is None:
            break
        annotated, result = pair.pipeline.process(frame)
        last_state = result.state.name
        if sink is not None:
            sink.write(annotated, count)
        count += 1
    return count, last_state


def _run_command(args: argparse.Namespace) -> int:
    """Run the CLI pipeline."""
    pair: _PipelineSource | None = None
    sink: FrameSink | None = None
    try:
        pair, sink = _prepare_run(args)
        count, last_state = _run_loop(pair, sink, args.frames)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        if pair is not None:
            pair.source.release()
        if sink is not None:
            sink.close()
        if not args.headless:
            cv2.destroyAllWindows()
    print(f"processed {count} frames; last state: {last_state}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and dispatch."""
    args = _build_parser().parse_args(argv)
    if args.command == "run":
        return _run_command(args)
    return 2
