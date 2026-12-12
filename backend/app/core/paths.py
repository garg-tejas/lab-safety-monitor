from pathlib import Path, PurePosixPath, PureWindowsPath

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


def safe_video_name(filename: str | None) -> str:
    """Reduce an untrusted filename to a plain basename with an allowed video extension."""
    name = PurePosixPath(PureWindowsPath(filename or "").name).name
    if not name or name in (".", "..") or not name.lower().endswith(VIDEO_EXTENSIONS):
        raise ValueError(f"Invalid video file name. Supported: {', '.join(VIDEO_EXTENSIONS)}")
    return name


def resolve_video(videos_dir: Path, value: str) -> Path:
    """Resolve a client-supplied video reference to an existing file inside `videos_dir`."""
    candidate = (videos_dir / safe_video_name(value)).resolve()
    if videos_dir.resolve() not in candidate.parents or not candidate.is_file():
        raise FileNotFoundError(value)
    return candidate
