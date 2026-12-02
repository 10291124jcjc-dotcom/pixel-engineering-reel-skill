# Pixel Engineering Reel Skill

An Agent Skill for **Antigravity** and **Claude Code** that generates viral **8-bit 3D pixel-art engineering & mechanical explainer Reels** (`1080×1920`, `30fps`, `9:16` vertical, `@8bitengineering` style) — **100% locally in pure Python with zero video-API fees**.

> **中文简介**：一款面向 Antigravity / Claude Code 的开源 Agent Skill。输入任意机械或发动机原理选题，用纯 Python 本地渲染原生 `270×480`（4× 最近邻放大至 `1080×1920`）真 3D 像素剖面动画，并按物理转速与点火相位实时合成引擎声浪、倍速电音 Riser 与泄压阀音效。**零视频 API 抽卡费用，本地 25 秒直出成片。**

---

## Live Reference Demo — *How a Turbocharger Works* (33s, 1080×1920)

<p align="center">
  <img src="docs/demo_turbocharger.gif" alt="8-bit 3D Pixel Turbocharger Demo" width="320" />
</p>

- **Full 1080p MP4 with Sound (`STUTUTU!` at 0:28)**: [`docs/demo_turbocharger.mp4`](docs/demo_turbocharger.mp4)
- **Full 33-Second Contact Sheet**:

<p align="center">
  <img src="docs/preview_contact_sheet.jpg" alt="33-Second Contact Sheet" width="100%" />
</p>

---

## Why Pure Code Instead of AI Video Models?

1. **Zero Geometric Drift**: Mechanical gears, impellers, pistons, crank pins, and volute cutaways stay 100% physically locked across every single frame.
2. **True `270×480` 3D Pixel Renderer**: Built-in NumPy per-pixel Z-buffer + 3-band cel shading + screen-space 1px silhouette & crease outlines + real 3D camera orbits & X-ray shell cutaways, upscaled 4× nearest-neighbor to crisp `1080×1920`.
3. **Frame-Synced Cinema DSP Audio**: Both 3D visuals and stereo 44.1kHz audio share the exact same `rpm(t)`, `sim_speed(t)`, and `bang_events` timeline:
   - Slow-mo `1/60`: Massive 3-layer sub-bass `BANG!` kicks inside stereo FFT hall reverb
   - `X2` Doubling Ladder (`1/30 → 1/15 → 1/8 → 1/4 → 1/2`): Kicks, hi-hats, Reese bass filter sweep, and white-noise riser build like a dark-techno drop
   - `REAL SPEED`: 6 built-in mechanical sound profiles (`turbo_i6`, `rotary`, `v8_crossplane`, `radial`, `v10_scream`, `two_stroke`) + signature FX (`bov_flutter` `STUTUTU!`, `exhaust_brap`)
4. **$0 Per Video, ~25s Render Time**: Multi-core Python + FFmpeg (`libx264` High / `yuv420p` + `aac`, 100% compatible with Instagram Reels, YouTube Shorts, TikTok, and X).

---

## Quick Start

### 1. Install in Antigravity / Claude Code
Send this message to your coding agent:

```text
Install this skill: https://github.com/10291124jcjc-dotcom/pixel-engineering-reel-skill
```

Then ask it to make a new video:

```text
Use pixel-engineering-reel to create a 30s 8-bit 3D pixel reel explaining: How Honda i-VTEC works
```

### 2. Run the Reference Example Locally

Requires **Python 3.10+** and **FFmpeg** on `PATH`.

```bash
git clone https://github.com/10291124jcjc-dotcom/pixel-engineering-reel-skill.git
cd pixel-engineering-reel-skill
pip install -r requirements.txt

# Fast 1-second 8-keyframe visual QA strip
python .agents/skills/pixel-engineering-reel/scripts/render_reel.py \
  --scene examples/turbocharger/scene.py \
  --out build/turbo_preview.mp4 \
  --keyframes-only

# Full 33s 1080x1920 30fps render + synced cinema DSP audio + 1fps contact sheet (~25s)
python .agents/skills/pixel-engineering-reel/scripts/render_reel.py \
  --scene examples/turbocharger/scene.py \
  --out build/turbocharger_1080p.mp4 \
  --sheet build/qa_full_sheet.jpg

# Automated stream, pixel-grid & audio loudness QA verification
python .agents/skills/pixel-engineering-reel/scripts/qa_verify.py build/turbocharger_1080p.mp4
```

---

## Repository Structure

```text
pixel-engineering-reel-skill/
├── .agents/skills/pixel-engineering-reel/
│   ├── SKILL.md                         # 5-step Agent production SOP
│   ├── references/
│   │   ├── architecture_guide.md        # 270x480 grid, safe zones, 3D primitives & audio physics
│   │   └── topic_bank.md                # 15+ proven & high-demand mechanical topics
│   └── scripts/
│       ├── pixel3d.py                   # 270x480 NumPy 3D Z-buffer + cel-shader + 1px outline pass
│       ├── hud_fx.py                    # 5x7 pixel font + 8-widget HUD (tachometer, X2, sequencer...)
│       ├── audio_engine.py              # Frame-synced multi-engine DSP + dark-techno + stereo reverb
│       ├── render_reel.py               # Universal multi-core CLI renderer + GIF/contact sheet export
│       └── qa_verify.py                 # Automated resolution, H.264, 4x pixel-grid & loudness QA
├── examples/
│   └── turbocharger/
│       └── scene.py                     # Complete reference scene (33s seamless loop + BOV STUTUTU)
├── docs/
│   ├── demo_turbocharger.mp4            # Full 1080p reference video with sound
│   ├── demo_turbocharger.gif            # Auto-playing pixel-locked README preview
│   └── preview_contact_sheet.jpg        # 1fps full-video contact sheet
├── requirements.txt
└── LICENSE (MIT)
```

---

## License

MIT — free for personal and commercial use.
