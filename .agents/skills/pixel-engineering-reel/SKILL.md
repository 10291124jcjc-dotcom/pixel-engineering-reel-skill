---
name: pixel-engineering-reel
description: >-
  End-to-end pure-code production pipeline for viral 8-bit 3D pixel-art engineering & mechanical
  explainer Reels (9:16 vertical, 24–35s, 1080×1920 @ 30fps, @8bitengineering style). Uses a
  zero-API-cost native 270×480 NumPy 3D Z-buffer cel-shader with 1px silhouette outlines, 8-widget
  pixel HUD (tachometer, X2 doubling pops, boost/firing-order/step-sequencer bars), and a
  frame-synced dark-techno + procedural engine DSP synthesizer (sub-bass BANG kicks, EDM X2 riser,
  real-speed engine roar, BOV STUTUTU flutter, stereo hall reverb).
---

# Pixel Engineering Reel — 8-Bit 3D Mechanical Explainer Pipeline

Turn **any mechanical, automotive, aviation, or physics topic** into a complete, social-ready **1080×1920 (30fps, H.264 + AAC)** 8-bit 3D pixel explainer Reel — **100% locally in pure Python, zero video-API fees, ~25 seconds render time**.

---

## Core Design DNA (Why This Format Hits 10M+ Views)

1. **Zero Voiceover, Global Reach**: Fewer than 55 ultra-plain words across the entire 30–35s clip (`SUCK / SQUEEZE / BANG / BLOW`, `ONE SHAFT`, `NOW... FLOOR IT!`).
2. **True 3D Rendered at Exact `270×480` → 4× Nearest-Neighbor (`1080×1920`)**: Real 3D camera orbits, real X-ray shell cutaway peels, stepped 3-band cel shading, and razor-sharp 1px screen-space dark outlines.
3. **Mechanical Rhythm = EDM Riser**: Every firing event in slow-mo fires a massive 40 Hz cinematic sub-bass kick in stereo hall reverb. Doubling playback (`1/60 → 1/30 → 1/15 → 1/8 → 1/4 → 1/2 → REAL SPEED`) with flashing yellow `X2` badges creates an addictive EDM riser that physically demonstrates how discrete pulses blur into continuous engine sound.
4. **Seamless Infinite Loop**: Frame `0.0s` and final frame `T` match exact RPM, camera angle, and closed outer housing so platform auto-looping drives 130%+ average watch time.

---

## Mandatory 5-Step Production Workflow

### Step 1: Pick a Mechanism & Acoustic Identity
Consult `references/topic_bank.md` (or the user's custom mechanism). Always lock **three concrete hooks** before coding:
- **Title Hook**: Either `HOW DOES A [X] WORK?` (mechanism curiosity) or `WHY DOES A [X] SOUND LIKE THAT?` (acoustic identity).
- **Shocking Number Sub-Bar**: e.g. `150,000 RPM: 2,500 SPINS A SECOND` or `19,000 RPM: 1,583 BANGS A SECOND`.
- **Signature Audio Climax**: e.g. Turbo `STUTUTU!` blow-off valve flutter, V8 uneven cross-plane drum beat, Rotary 9k buzz, F1 V10 19k scream, or 9-cylinder Radial firing wave.

### Step 2: Design the 5-Act Timeline (`24–35s`, Seamless Loop)
Read `references/architecture_guide.md` and structure `get_timeline_state(t)` + `precompute_kinematics()` around the proven 5-act spine:
1. **Act 0 (`0.0–3.0s`)**: `▶REAL SPEED` — Solid closed outer shell spinning at redline + signature roar + giant title card → `2.9–4.0s` `||SLOWING...` dramatic tape-stop pitch drop & X-ray shell cutaway peel.
2. **Act 1 (`4.0–13.5s`)**: `||SLOW-MO 1/N` + `[1] CHAPTER` — Smooth 3D camera inspection of 3–4 sub-assemblies with live 3D-pinned 1px callout labels + outlined pixel gas/fire particles + heavy cinematic sub-bass `BANG!` kicks.
3. **Act 2 (`13.5–23.5s`)**: `[2] FASTER / SPOOL UP` — Pull back to full cutaway; flash yellow `X2` every 2.0s across 5 doubling tiers (`1/30 → 1/15 → 1/8 → 1/4 → 1/2`) while kicks, hats, Reese bass filter, and white-noise riser build toward the drop.
4. **Act 3 (`23.5–27.5s`)**: `▶REAL SPEED` + `[3] FULL BOOST` — 160ms pre-drop vacuum → 130 BPM club groove + full continuous engine roar + dramatic 3D 3/4 camera orbit showing physical depth and thermal glow.
5. **Act 4 (`27.5–33.0s`)**: Signature payoff (`STUTUTU!` blow-off valve / exhaust backfire `BRAPS` / gearshift redline pull) → smooth camera & shell return to exact `0.0s` pose for seamless looping.

### Step 3: Author the Parametric 3D Scene Module (`scene.py`)
Study the complete working reference at `examples/turbocharger/scene.py`. Every new topic is a single clean Python module exposing 5 interfaces:
- `DURATION` (`float`, e.g. `33.0`), `FPS` (`30`), `BG_THEME` (`"navy" | "olive" | "charcoal"`)
- `get_timeline_state(t)` → dict with `sim_speed`, `speed_label`, `speed_mode`, `x2_flash`, `rpm`, `cam`, `chapter`, `caption`, plus scene-specific physics state (`cutaway`, `hot_glow`, `bov_open`, etc.)
- `precompute_kinematics(fps, duration)` → `(states, bang_events)` where each bang event is `(t_fire, intensity, sim_speed, rpm, bank)` so video flashes and DSP sub-kicks trigger on the **exact same millisecond**
- `get_audio_spec()` → dict selecting `engine_type` (`"turbo_i6" | "rotary" | "v8_crossplane" | "radial" | "v10_scream"`), `bpm`, `drop_windows`, `riser_window`, `x2_times`, `duck_windows`, and `special_fx`
- `render_frame(st, bg_img)` → uses `scripts/pixel3d.py` primitives (`make_box`, `make_cylinder`, `make_horizontal_snail`, `make_impeller`, `make_pipe`, `make_gear`, `make_rotor_triangle`, `make_torus`) + `scripts/hud_fx.py` widgets to return a `270×480×3` `uint8` array.

### Step 4: Fast 8-Keyframe Visual QA → Full Multi-Core 1080p Render
Never render 990 frames blind! Always run fast 1-second keyframe inspection first:

```bash
# 1. Instant 8-keyframe visual QA (<1s) — inspect geometry, safe zones & callouts!
python .agents/skills/pixel-engineering-reel/scripts/render_reel.py \
  --scene examples/<topic>/scene.py \
  --out examples/<topic>/build/preview.mp4 \
  --keyframes-only

# 2. Full 1080x1920 30fps multi-core render + synced DSP audio + 1fps contact sheet (~25s)
python .agents/skills/pixel-engineering-reel/scripts/render_reel.py \
  --scene examples/<topic>/scene.py \
  --out examples/<topic>/build/<topic>_1080p.mp4 \
  --sheet examples/<topic>/build/qa_full_sheet.jpg
```

### Step 5: Mandatory Automated QA + Direct Audio/Visual Verification
Run the bundled validator and inspect both the generated contact sheet and MP4/audio before shipping:

```bash
python .agents/skills/pixel-engineering-reel/scripts/qa_verify.py \
  examples/<topic>/build/<topic>_1080p.mp4
```

Confirm **RESULT: PASSED (0 errors)**: exact `1080×1920` H.264 `yuv420p` + AAC stereo (compatible with Instagram Reels, YouTube Shorts, TikTok, and X), 4× pixel grid crispness verified, RMS within `-18` to `-11 dBFS`, zero clipping.
