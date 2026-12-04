"""Command line interface; help and input checks work without CUDA."""
import argparse
from dataclasses import fields
import json
from pathlib import Path
import sys
import time
from . import __version__
from .config import PROFILES, SolverConfig


def parser():
    result = argparse.ArgumentParser(description="Orient a point cloud using GPU Gauss-Stokes.")
    result.add_argument("input", nargs="?", type=Path, help="PLY, NPY, NPZ ('x'), XYZ or whitespace text")
    result.add_argument("--output", type=Path, help="Output prefix; .ply, .npz and .json are appended")
    result.add_argument("--version", action="version", version=__version__)
    result.add_argument("--profile", choices=list(PROFILES), default="fast")
    result.add_argument("--config", type=Path, help="JSON settings overriding the selected profile")
    result.add_argument("--print-config", action="store_true", help="Print resolved settings and exit")
    result.add_argument("--check-input", action="store_true", help="Validate coordinates on the CPU and exit")
    result.add_argument("--overwrite", action="store_true")
    result.add_argument("--require-converged", action="store_true", help="Save output, then exit 2 if not converged")
    result.add_argument("--progress", type=int, default=0, help="LSQR print interval; 0 disables (default)")
    for field in fields(SolverConfig):
        option = "--" + field.name.replace("_", "-")
        result.add_argument(option, type=field.type, default=None)
    return result


def resolve_config(args):
    settings = {}
    if args.config is not None:
        settings = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise ValueError("Configuration must be a JSON object")
    for field in fields(SolverConfig):
        value = getattr(args, field.name)
        if value is not None:
            settings[field.name] = value
    return SolverConfig.from_profile(args.profile, **settings)


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    try:
        config = resolve_config(args)
        if args.progress < 0:
            raise ValueError("--progress must be nonnegative")
        if args.print_config:
            print(json.dumps(config.to_dict(), indent=2))
            return 0
        if args.input is None:
            command.error("an input file is required")
        from .io import load_points, normalize_points
        from .provenance import file_sha256
        start = time.perf_counter()
        points = load_points(args.input)
        load_seconds = time.perf_counter() - start
        input_hash = file_sha256(args.input)
        if args.check_input:
            _, center, scale = normalize_points(points)
            print(json.dumps(dict(points=len(points), input_sha256=input_hash,
                                  normalization_center=center.tolist(), normalization_scale=scale), indent=2))
            return 0
        if args.output is None:
            command.error("--output is required for orientation")
        from .api import check_output_paths, orient
        paths = check_output_paths(args.output, args.overwrite)
        if args.input.resolve() in {path.resolve() for path in paths.values()}:
            raise ValueError("The output would replace the input; choose a different prefix")
        result = orient(points, config, progress=args.progress)
        result.info.update(input_name=args.input.name, input_sha256=input_hash,
                           load_seconds=load_seconds, profile=args.profile)
        result.save(args.output, overwrite=args.overwrite)
        print(f"Saved {args.output}.ply, .npz and .json; iterations={result.info['iterations']}; "
              f"converged={result.info['converged']}")
        if result.info["invalid_normals"]:
            print("WARNING: zero normals were saved; inspect diagnostics before reconstruction.", file=sys.stderr)
        if not result.info["converged"]:
            print("WARNING: saved an unconverged iterate; inspect the JSON residual diagnostics.", file=sys.stderr)
            if args.require_converged:
                return 2
        return 0
    except (OSError, ValueError, TypeError, RuntimeError, FloatingPointError) as error:
        print(f"gs-orient: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
