"""Write a new job file from the command line (``reprojob new``).

The file is validated with the exact code path ``reprojob run`` uses
(:func:`reprojob.run.parse_job_bytes`) before anything is written, and it is
created with ``O_EXCL`` (plus ``O_NOFOLLOW`` where available) so an existing
file, directory or symlink at the target is never overwritten or followed.
A symlinked jobs directory -- or a symlinked parent between the repository
root and it -- is refused, so the write cannot be redirected outside the
tree the user pointed at.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import load_config, resolve_jobs_dir
from .run import JobError, parse_job_bytes

_ROOT_MARKERS = (".git", "reprojob.toml", "reprojob.json", "pyproject.toml")


def _find_root(start: Path) -> Path:
    """Walk up from *start* to the repository root, if one is marked."""
    start = start.resolve()
    for candidate in (start, *start.parents):
        if any((candidate / marker).exists() for marker in _ROOT_MARKERS):
            return candidate
    return start


def _default_workdir(root: Path, paths: list[str]) -> str | None:
    """The path closest to the repository root that is a directory."""
    directories = [p for p in paths if (root / p).is_dir()]
    if not directories:
        return None
    return min(directories, key=lambda p: (len(Path(p).parts), paths.index(p)))


def _symlink_between(root: Path, jobs_dir: Path) -> Path | None:
    """First symlink on the way from *root* to *jobs_dir*, if any.

    Only components at or below the root are checked: ancestors above it
    (such as ``/var`` on macOS) are routinely symlinks and are not the
    user's doing.  A jobs directory outside the root is checked itself.
    """
    try:
        relative = jobs_dir.relative_to(root)
    except ValueError:
        return jobs_dir if jobs_dir.is_symlink() else None
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            return current
    return None


def _write_new_file(root: Path, jobs_dir: Path, filename: str, raw: bytes) -> Path:
    """Create ``jobs_dir/filename`` without following or overwriting links."""
    link = _symlink_between(root, jobs_dir)
    if link is not None:
        raise JobError(f"refusing to write through symlinked path: {link}")
    jobs_dir.mkdir(parents=True, exist_ok=True)
    link = _symlink_between(root, jobs_dir)
    if link is not None:
        raise JobError(f"refusing to write through symlinked path: {link}")
    target = jobs_dir / filename
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        if os.name == "posix":
            try:
                parts = jobs_dir.relative_to(root).parts
            except ValueError:
                parts = ()
            fd = os.open(root if parts else jobs_dir, os.O_RDONLY | os.O_DIRECTORY)
            try:
                for part in parts:
                    next_fd = os.open(
                        part,
                        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                        dir_fd=fd,
                    )
                    os.close(fd)
                    fd = next_fd
                file_fd = os.open(filename, flags, 0o644, dir_fd=fd)
            finally:
                os.close(fd)
        else:
            file_fd = os.open(target, flags, 0o644)
    except FileExistsError:
        raise JobError(f"{target} already exists; refusing to overwrite it") from None
    except OSError as exc:
        raise JobError(f"cannot create {target}: {exc.strerror or exc}") from None
    with os.fdopen(file_fd, "wb") as handle:
        handle.write(raw)
    return target


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        split = argv.index("--")
        option_argv, command = argv[:split], argv[split + 1 :]
    else:
        option_argv, command = argv, []
    ap = argparse.ArgumentParser(
        prog="reprojob new",
        description="Write a new job file, e.g. reprojob new train --path src "
        "-- python src/train.py",
    )
    ap.add_argument("name", help="job name; writes <jobs-dir>/<name>.json")
    ap.add_argument("--description", help="job description (default: from the name)")
    ap.add_argument(
        "--path",
        dest="paths",
        action="append",
        metavar="PATH",
        help="input path inside the repository; repeatable",
    )
    ap.add_argument("--workdir", help="working directory inside one of the paths")
    ap.add_argument("--timeout-minutes", type=int, default=60)
    ap.add_argument("--root", help="repository root (default: discovered from cwd)")
    ap.add_argument("--jobs-dir", help="jobs directory (default: from config)")
    ap.add_argument("--config", help="config file path")
    args = ap.parse_args(option_argv)
    try:
        if not command:
            raise JobError("no command given; put it after --, e.g. -- python train.py")
        root = _find_root(Path(args.root) if args.root else Path.cwd())
        if not root.is_dir():
            raise JobError(f"root is not a directory: {root}")
        cfg = load_config(root, args.config)
        jobs_dir = resolve_jobs_dir(root, cfg, args.jobs_dir)
        paths = list(dict.fromkeys(args.paths or []))
        workdir = args.workdir
        if not paths and workdir:
            paths = [workdir]
        if not paths:
            raise JobError("at least one --path is needed")
        if workdir is None:
            workdir = _default_workdir(root, paths)
            if workdir is None:
                raise JobError(
                    "no --path is a directory to run in; pass --workdir "
                    "inside one of the paths"
                )
        spec = {
            "description": args.description or f"Run the {args.name} job",
            "paths": paths,
            "workdir": workdir,
            "command": command,
            "timeout_minutes": args.timeout_minutes,
        }
        raw = (json.dumps(spec, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        target = jobs_dir / f"{args.name}.json"
        parse_job_bytes(args.name, raw, source=str(target), config=cfg)
        written = _write_new_file(root, jobs_dir, target.name, raw)
    except JobError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {written}")
    print(f"run it with: reprojob run {args.name}")
    return 0
