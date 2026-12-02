# Technical Architecture & Art Direction Guide (8-Bit 3D Engineering Reels)

## 1. Exact Pixel Canvas & Safe Zones (`270×480` → 4× `1080×1920`)
- **Native Canvas**: Strictly `270×480` (`9:16`), `30fps`, zero anti-aliasing.
- **Upscaling**: Strictly FFmpeg `-vf scale=1080:1920:flags=neighbor` (`4×` exact integer pixel blocks).
- **Encoding**: `-c:v libx264 -profile:v high -level 4.0 -pix_fmt yuv420p -crf 16 -c:a aac -b:a 192k -movflags +faststart` (guarantees 100% compatibility across X/Twitter, Instagram Reels, YouTube Shorts, and TikTok).
- **Vertical Safe Zones (in native `270×480` coordinates)**:
  - `y: 0..32` — Top status strip (`▶REAL SPEED` / `||SLOW-MO 1/N` left, flashing `X2` right)
  - `y: 34..109` — Opening Title Card (`0–3.4s`) OR 1–2 line Narrative Caption Box (`4–32s`)
  - `y: 112..395` — Primary 3D Mechanical Stage (keep outer extremities inside `x: 12..258` so nothing clips during 3D orbit!)
  - `y: 404..472` — Bottom Telemetry Dock:
    - Bottom-left (`x: 10..150`): Chapter toast pill (`[1] ...`) + Metric widget (`draw_gauge_bar` OR `draw_firing_order_strip` OR `draw_step_sequencer`)
    - Bottom-right (`x: 198..258`): Round analog+digital Pixel Tachometer (`draw_tachometer`)

## 2. 3D Pixel-Art Visual Formula (`scripts/pixel3d.py`)
Every mechanical assembly automatically receives:
- **3-Band Stepped Cel Shading**: shadow `0.56`, mid `0.86`, highlight `1.12` (blended toward `1.0` by `emissive` for hot glowing iron or combustion flashes).
- **1px Screen-Space Outlines (`#0e101a`)**: Drawn wherever `object_id` changes, Z-depth jumps `> 0.28`, or surface normal bends `> 0.65`. Always assign distinct `obj_id` values to adjacent mechanical sub-parts so every joint gets a crisp 1px silhouette seam!
- **Color Coding & Thermal Mapping**:
  - Hot / Exhaust side: cast iron `(152, 74, 58)` → glowing cherry-orange `(244, 104, 42)` with `emissive = 0.38 * glow`
  - Cold / Intake side: brushed aluminum `(146, 178, 212)` + cyan blades `(108, 226, 252)`
  - Steel / Structural: gunmetal `(108, 118, 138)` → bright steel `(218, 226, 242)`
  - Tracking Markers: vivid pink `(255, 88, 195)`, cyan `(72, 238, 255)`, amber `(255, 224, 65)` — attach these to spinning shafts, rotors, or crank pins so rotation is unmistakable even in 1/60 slow-mo!
  - Outlined Square Particles (`3×3` or `4×4`): always framed with a 1px dark `#0e101a` border (`draw_outlined_square`).

## 3. Available 3D Primitives Cheat Sheet (`scripts/pixel3d.py`)
| Primitive | Best Used For |
| :--- | :--- |
| `make_box(center, size, rot)` | Engine stands, cylinder heads, connecting rods, valves, frame struts |
| `make_cylinder(center, r_a, r_b, length, axis, cutaway_front)` | Cylinder blocks, pistons, shafts, bearing cartridges, exhaust snouts, BOV caps |
| `make_horizontal_snail(center, side, radius_maj, tube_r, cutaway)` | Turbocharger / supercharger volute snail shells with smooth front cutaway |
| `make_impeller(center, radius, depth, n_blades, spin_angle, twist)` | Turbo turbine/compressor wheels, jet fan stages, water pumps |
| `make_pipe(points, radius, segs, cutaway_front)` | Swept 3D exhaust manifolds, boost charge pipes, fuel lines |
| `make_gear(center, r_root, r_tip, thickness, teeth, spin_angle, axis)` | Planetary/cam gears, Wankel sun gear, transmission gears, watch escapements |
| `make_rotor_triangle(center, radius, depth, spin_angle)` | Wankel rotary triangular rotor |
| `make_torus(center, r_maj, r_tube, axis, cutaway_front)` | Flywheels, radial master rings, clutch diaphragm springs |

## 4. Acoustic Fusion & Soundtrack Rules (`scripts/audio_engine.py`)
- **Psychoacoustic Fusion Law**: Below ~20 Hz, human ears hear individual combustion pulses as drum hits (`BANG!`). Above ~25–30 Hz, those exact same pulses fuse into continuous pitch (engine rumble/buzz/scream). The `X2` doubling ladder directly visualizes and sonifies this transition.
- **No Raw Microwave Sines**: Always build engine voices from saturated multi-harmonic pulses + bandpass muffler formants + organic cycle-to-cycle roughness, and blend turbine whine *inside* multi-band filtered rushing air noise.
- **Loudness Target**: `-13.5` to `-15.5 dBFS` RMS, peak `-1.5` to `-3.5 dBFS` (punchy on mobile speakers without clipping).
