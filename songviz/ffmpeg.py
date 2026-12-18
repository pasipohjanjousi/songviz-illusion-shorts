"""Locating ffmpeg and building the encode commands (YouTube-recommended settings)."""
from __future__ import annotations

import shutil
import subprocess


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:  # pragma: no cover
        raise RuntimeError("ffmpeg not found: install ffmpeg or `pip install imageio-ffmpeg`") from e


def open_video_writer(path, width: int, height: int, fps: int, crf: int = 18) -> subprocess.Popen:
    """ffmpeg process that reads raw RGB frames on stdin and writes a video-only H.264 file."""
    cmd = [
        ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-g", str(fps * 2), "-bf", "2", "-profile:v", "high",
        "-video_track_timescale", str(fps * 1000),
        str(path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def mux(segments: list, audio, out, work_dir, max_seconds: float | None = None, start: float = 0.0,
        loop_xfade: float = 0.0) -> None:
    """Concatenate video segments and add the song as 320k AAC audio."""
    list_file = work_dir / "segments.txt"
    list_file.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in segments))
    cmd = [
        ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(list_file),
        *(["-ss", f"{start:.3f}"] if start else []), "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-ar", "48000",
    ]
    if loop_xfade and max_seconds:
        # Seamless loop: the audio just past the end fades out over the start while the start fades in.
        L, X = max_seconds, loop_xfade
        graph = (f"[1:a]atrim=0:{L + X:.3f},asetpts=N/SR/TB,asplit=3[a][b][c];"
                 f"[a]atrim=0:{X:.3f},asetpts=N/SR/TB,afade=t=in:d={X:.3f}[head];"
                 f"[b]atrim={L:.3f}:{L + X:.3f},asetpts=N/SR/TB,afade=t=out:d={X:.3f}[tail];"
                 f"[head][tail]amix=inputs=2:normalize=0[join];"
                 f"[c]atrim={X:.3f}:{L:.3f},asetpts=N/SR/TB[rest];"
                 f"[join][rest]concat=n=2:v=0:a=1[out]")
        cmd[cmd.index("-map") + 3] = "[out]"
        cmd[cmd.index("-map"):cmd.index("-map")] = ["-filter_complex", graph]
    if max_seconds:
        cmd += ["-t", f"{max_seconds:.3f}"]
    cmd += ["-shortest", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)  # else ffmpeg eats a calling script's stdin
