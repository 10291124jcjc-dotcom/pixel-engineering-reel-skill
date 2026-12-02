import argparse
import importlib.util
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image, ImageDraw

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from hud_fx import make_workshop_bg, W, H
from audio_engine import synthesize_audio

_WORKER_SCENE = None
_WORKER_BG = None


def _load_scene_module(scene_path):
    spec = importlib.util.spec_from_file_location("pixel_eng_scene", scene_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _init_worker(scene_path):
    global _WORKER_SCENE, _WORKER_BG
    if SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, SCRIPTS_DIR)
    _WORKER_SCENE = _load_scene_module(scene_path)
    theme = getattr(_WORKER_SCENE, "BG_THEME", "navy")
    _WORKER_BG = make_workshop_bg(theme=theme)


def _render_frame_task(args):
    idx, st = args
    fr = _WORKER_SCENE.render_frame(st, _WORKER_BG)
    return idx, fr.tobytes()


def main():
    parser = argparse.ArgumentParser(description="Universal 8-bit 3D Pixel Engineering Reel Renderer (270x480 -> 1080x1920)")
    parser.add_argument("--scene", required=True, help="Path to scene Python module (e.g. examples/turbocharger/scene.py)")
    parser.add_argument("--out", required=True, help="Output 1080x1920 MP4 path")
    parser.add_argument("--keyframes-only", action="store_true", help="Fast 8-keyframe visual QA strip only (~1s)")
    parser.add_argument("--sheet", default=None, help="Optional 1fps full contact sheet output (.jpg/.png)")
    parser.add_argument("--gif", default=None, help="Optional README preview GIF output (.gif)")
    parser.add_argument("--workers", type=int, default=min(8, max(2, (os.cpu_count() or 4) - 1)))
    args = parser.parse_args()

    scene_path = os.path.abspath(args.scene)
    out_path = os.path.abspath(args.out)
    out_dir = os.path.dirname(out_path)
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    scene = _load_scene_module(scene_path)
    duration = float(scene.DURATION)
    fps = int(scene.FPS)
    states, bangs = scene.precompute_kinematics(fps=fps, duration=duration)

    if args.keyframes_only:
        bg = make_workshop_bg(theme=getattr(scene, "BG_THEME", "navy"))
        sample_secs = getattr(scene, "QA_SAMPLE_TIMES", [1.0, 5.0, 7.6, 10.2, 12.2, 17.6, 26.2, 28.2])
        imgs = []
        for s in sample_secs:
            idx = min(len(states) - 1, int(round(s * fps)))
            fr = scene.render_frame(states[idx], bg)
            imgs.append(Image.fromarray(fr).resize((W * 2, H * 2), Image.Resampling.NEAREST))
        cols = 4
        rows = math.ceil(len(imgs) / cols)
        sheet = Image.new("RGB", (cols * W * 2, rows * H * 2), (10, 10, 14))
        for i, im in enumerate(imgs):
            sheet.paste(im, ((i % cols) * W * 2, (i // cols) * H * 2))
        qa_path = args.sheet or os.path.join(out_dir, "qa_keyframes.png")
        sheet.save(qa_path)
        print(f"Saved {len(imgs)}-keyframe QA strip to {qa_path} in {time.time() - t0:.2f}s", flush=True)
        return

    wav_path = os.path.splitext(out_path)[0] + "_audio.wav"
    print(f"1/4 Synthesizing frame-synced cinema DSP audio -> {wav_path}", flush=True)
    astats = synthesize_audio(scene, wav_path)
    print(f"    Audio OK: dur={astats['duration']:.2f}s | RMS={astats['rms_db']:.1f} dBFS | Peak={astats['peak_db']:.1f} dBFS | Bangs={astats['bangs']}", flush=True)

    print(f"2/4 Rendering {len(states)} frames ({duration:.1f}s @ {fps}fps, {args.workers} workers) -> {out_path}", flush=True)
    ff_log_path = os.path.join(out_dir, "ffmpeg_render.log")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
        "-i", wav_path,
        "-vf", "scale=1080:1920:flags=neighbor",
        "-c:v", "libx264", "-profile:v", "high", "-level", "4.0", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-movflags", "+faststart",
        "-shortest",
        out_path,
    ]
    ff_log = open(ff_log_path, "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=ff_log)

    qa_frames = {}
    t_ren = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(scene_path,)) as ex:
        for idx, raw_bytes in ex.map(_render_frame_task, enumerate(states), chunksize=12):
            proc.stdin.write(raw_bytes)
            if idx % fps == 0:
                qa_frames[idx // fps] = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((H, W, 3)).copy()
            if (idx + 1) % 150 == 0 or idx == len(states) - 1:
                print(f"    Rendered {idx + 1}/{len(states)} frames ({time.time() - t_ren:.1f}s)", flush=True)

    proc.stdin.close()
    ret = proc.wait()
    ff_log.close()
    if ret != 0:
        with open(ff_log_path, "r", encoding="utf-8", errors="ignore") as f:
            raise RuntimeError(f"FFmpeg failed ({ret}):\n{f.read()[-1000:]}")
    os.remove(ff_log_path)

    if args.sheet:
        print(f"3/4 Saving 1fps contact sheet -> {args.sheet}", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(args.sheet)), exist_ok=True)
        secs = sorted(qa_frames.keys())
        cols = 7
        rows = math.ceil(len(secs) / cols)
        sheet = Image.new("RGB", (cols * W, rows * H), (12, 12, 18))
        draw = ImageDraw.Draw(sheet)
        for i, s in enumerate(secs):
            im = Image.fromarray(qa_frames[s])
            x, y = (i % cols) * W, (i // cols) * H
            sheet.paste(im, (x, y))
            draw.rectangle([x + 2, y + 2, x + 36, y + 16], fill=(0, 0, 0))
            draw.text((x + 5, y + 3), f"{s:02d}s", fill=(255, 230, 0))
        sheet.save(args.sheet, quality=92)

    if args.gif:
        print(f"    Exporting crisp pixel-locked README GIF -> {args.gif}", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(args.gif)), exist_ok=True)
        gif_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", out_path,
            "-vf", "fps=10,scale=270:480:flags=neighbor,split[s0][s1];[s0]palettegen=max_colors=128:stats_mode=diff[p];[s1][p]paletteuse=dither=none",
            "-loop", "0",
            args.gif,
        ]
        subprocess.run(gif_cmd, check=True)

    # Clean up intermediate WAV if user didn't explicitly ask to keep it
    if os.path.exists(wav_path):
        os.remove(wav_path)

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"4/4 DONE in {time.time() - t0:.1f}s | {out_path} ({size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
