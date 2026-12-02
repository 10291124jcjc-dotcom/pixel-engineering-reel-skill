import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import wave
import numpy as np
from PIL import Image


def verify_reel(mp4_path):
    errors = []
    warnings = []

    if not os.path.exists(mp4_path):
        print(f"FAIL: File not found: {mp4_path}")
        return 1

    # 1. FFprobe container & stream checks (IG Reels / Shorts / X H.264 compatibility)
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", mp4_path
    ], text=True))

    vstream = next((s for s in probe["streams"] if s["codec_type"] == "video"), None)
    astream = next((s for s in probe["streams"] if s["codec_type"] == "audio"), None)
    dur = float(probe["format"]["duration"])

    if not vstream:
        errors.append("Missing video stream.")
    else:
        w, h = int(vstream["width"]), int(vstream["height"])
        codec = vstream.get("codec_name")
        pix_fmt = vstream.get("pix_fmt")
        if (w, h) != (1080, 1920):
            errors.append(f"Expected 1080x1920 vertical video, got {w}x{h}.")
        if codec != "h264" or pix_fmt != "yuv420p":
            errors.append(f"Social platform compatibility requires h264/yuv420p, got {codec}/{pix_fmt}.")
        if not (18.0 <= dur <= 45.0):
            warnings.append(f"Duration {dur:.1f}s is outside sweet spot (24-36s).")

    if not astream:
        errors.append("Missing audio stream.")
    else:
        if astream.get("codec_name") != "aac":
            errors.append(f"Expected AAC audio, got {astream.get('codec_name')}.")
        if int(astream.get("channels", 0)) < 2:
            warnings.append("Audio is mono; stereo reverb recommended.")

    # 2. Extract middle frame & verify 4x nearest-neighbor 270x480 pixel grid lock!
    with tempfile.TemporaryDirectory() as tmp:
        mid_png = os.path.join(tmp, "mid.png")
        wav_p = os.path.join(tmp, "aud.wav")
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{dur * 0.5:.2f}",
            "-i", mp4_path, "-vframes", "1", mid_png
        ], check=True)
        arr = np.array(Image.open(mid_png).convert("RGB"), dtype=np.int16)
        dx = np.mean(np.abs(np.diff(arr, axis=1)), axis=(0, 2))
        dy = np.mean(np.abs(np.diff(arr, axis=0)), axis=(1, 2))
        ix_m = np.arange(3, len(dx), 4)
        ix_nm = np.setdiff1d(np.arange(len(dx)), ix_m)
        iy_m = np.arange(3, len(dy), 4)
        iy_nm = np.setdiff1d(np.arange(len(dy)), iy_m)
        rx = float(dx[ix_m].mean() / (dx[ix_nm].mean() + 1e-6))
        ry = float(dy[iy_m].mean() / (dy[iy_nm].mean() + 1e-6))
        if rx < 2.0 or ry < 2.0:
            warnings.append(f"Pixel-grid crispness ratio low (X={rx:.2f}, Y={ry:.2f}); ensure nearest-neighbor 4x scaling.")

        # 3. Audio loudness & zero-clipping verification
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-i", mp4_path,
            "-vn", "-ac", "1", "-ar", "44100", "-acodec", "pcm_s16le", wav_p
        ], check=True)
        with wave.open(wav_p, "rb") as wf:
            aud = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(aud ** 2))) + 1e-12)
        peak_db = 20.0 * math.log10(float(np.max(np.abs(aud))) + 1e-12)
        if not (-18.5 <= rms_db <= -10.5):
            warnings.append(f"Audio RMS {rms_db:.1f} dBFS outside target range (-18 to -11 dBFS).")
        if peak_db > -0.2:
            errors.append(f"Audio clipping detected (Peak {peak_db:.2f} dBFS).")

    print(f"=== QA VERIFY: {os.path.basename(mp4_path)} ===")
    print(f"  Video: {vstream['width']}x{vstream['height']} {vstream['codec_name']}/{vstream['pix_fmt']} @ {vstream['r_frame_rate']} | Dur={dur:.2f}s")
    print(f"  Pixel Grid 4x Lock: X-ratio={rx:.2f}x, Y-ratio={ry:.2f}x (native 270x480)")
    print(f"  Audio: {astream['codec_name']} {astream['sample_rate']}Hz {astream['channels']}ch | RMS={rms_db:.1f} dBFS | Peak={peak_db:.1f} dBFS")
    for w_msg in warnings:
        print(f"  WARN: {w_msg}")
    for e_msg in errors:
        print(f"  ERROR: {e_msg}")

    if errors:
        print("RESULT: FAILED")
        return 1
    print("RESULT: PASSED (0 errors)")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mp4", help="Path to rendered 1080x1920 MP4")
    sys.exit(verify_reel(p.parse_args().mp4))
