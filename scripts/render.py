from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from styles import STYLES, select_style
from styles.base import (
    FPS,
    HEIGHT,
    WIDTH,
    AudioFeatures,
    ensure_raqm,
    find_font_path,
    get_lyric_state,
    parse_info,
    parse_srt,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a 1080x1920 lyric Reel MP4 from audio.mp3 + lyrics.srt + info.txt")
    parser.add_argument("--song-dir", required=True, help="Path to songs/<name> directory")
    parser.add_argument("--output", default=None, help="Output MP4 path (default: output/<name>.mp4)")
    parser.add_argument("--style", default="auto", choices=["auto", *sorted(STYLES.keys())], help="Visual style")
    parser.add_argument("--last-style", default=None, help="Previous posted style name to avoid repeating")
    parser.add_argument("--max-duration", type=float, default=0.0, help="Limit render duration in seconds (0 = full song)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_raqm()

    song_dir = Path(args.song_dir).resolve()
    audio_path = song_dir / "audio.mp3"
    srt_path = song_dir / "lyrics.srt"
    info_path = song_dir / "info.txt"

    if not audio_path.is_file():
        print(f"ERROR: Missing audio file: {audio_path}", file=sys.stderr)
        return 1
    if not srt_path.is_file():
        print(f"ERROR: Missing lyrics file: {srt_path}", file=sys.stderr)
        return 1

    info = parse_info(info_path)
    cues = parse_srt(srt_path)
    if not cues:
        print(f"WARNING: No subtitle cues parsed from {srt_path}; rendering visuals only.")

    max_dur = args.max_duration if args.max_duration and args.max_duration > 0 else None
    print(f"Song: {info.get('title')} — {info.get('artist')} | Mood: {info.get('mood')} | Cues: {len(cues)}")
    print(f"Fonts: hi={find_font_path('hi', 'sans_bold')} | pa={find_font_path('pa', 'sans_bold')}")

    style = select_style(mood=info.get("mood", ""), last_style=args.last_style, forced=args.style)
    print(f"Selected style: {style.name} ({style.description})")

    print("Analyzing audio...")
    audio = AudioFeatures.from_audio(audio_path, fps=FPS, max_duration=max_dur)
    print(f"Audio duration: {audio.duration:.2f}s | Frames: {audio.num_frames} @ {FPS}fps")

    output_path = Path(args.output) if args.output else Path("output") / f"{song_dir.name}.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-v", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(FPS),
        "-i", "-",
        "-i", str(audio_path),
    ]
    if max_dur:
        ffmpeg_cmd += ["-t", f"{max_dur:.3f}"]
    ffmpeg_cmd += [
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-profile:v", "high",
        "-level", "4.1",
        "-movflags", "+faststart",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "48000",
        "-ac", "2",
        "-shortest",
        str(output_path),
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for f in range(audio.num_frames):
            t = f / FPS
            lyric_state = get_lyric_state(t, cues)
            img = style.render_frame(
                frame_idx=f,
                t=t,
                energy=float(audio.energy[f]),
                bass=float(audio.bass[f]),
                beat=float(audio.beat[f]),
                bands=audio.bands[f],
                lyric_state=lyric_state,
                info=info,
                duration=audio.duration,
            )
            proc.stdin.write(img.tobytes())
            if f % (FPS * 5) == 0 or f == audio.num_frames - 1:
                pct = (f + 1) / audio.num_frames * 100.0
                print(f"Rendering frame {f + 1}/{audio.num_frames} ({pct:.1f}%)")
    finally:
        proc.stdin.close()

    rc = proc.wait()
    if rc != 0:
        print(f"ERROR: FFmpeg exited with code {rc}", file=sys.stderr)
        return rc

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Done! Output: {output_path} ({size_mb:.2f} MB) | Style used: {style.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
