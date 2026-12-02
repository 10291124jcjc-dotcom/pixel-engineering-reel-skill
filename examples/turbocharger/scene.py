import math
import numpy as np
from pixel3d import (
    MeshBatch, make_box, make_cylinder, make_impeller,
    make_horizontal_snail, make_pipe, rot_x, rot_z,
    lerp, smoothstep, lerp_color, render_3d_pixel_frame
)
from hud_fx import (
    draw_speed_badge, draw_x2_pop, draw_title_card, draw_caption_box,
    draw_chapter_pill, draw_gauge_bar, draw_tachometer, draw_callout,
    draw_outlined_square, draw_bang_text, draw_pixel_text, text_width
)

DURATION = 33.0
FPS = 30
BG_THEME = "navy"
QA_SAMPLE_TIMES = [1.0, 5.0, 7.6, 10.2, 12.2, 17.6, 26.2, 28.2]


def get_audio_spec():
    """Audio profile consumed by scripts/audio_engine.py (v2 cinema dark-techno + 2JZ turbo mix)."""
    return {
        "engine_type": "turbo_i6",
        "max_rpm": 150000.0,
        "bpm": 130.0,
        "reverb_rt60": 1.25,
        "target_rms_db": -13.5,
        "tape_stop_impact_time": 3.92,
        "x2_times": [13.5, 15.5, 17.5, 19.5, 21.5],
        "riser_window": (13.5, 23.35),
        "drop_windows": [(0.0, 2.85), (23.5, 27.52), (30.2, 32.95)],
        "duck_windows": [(23.32, 23.49, 0.82), (27.52, 30.05, 0.88)],
        "bass_riff": [73.42, 73.42, 87.31, 73.42, 98.00, 87.31, 73.42, 65.41],
        "special_fx": [{"type": "bov_flutter", "start": 27.60}],
    }


def get_timeline_state(t):
    t = float(t)

    # 1. Playback speed ladder (1.0 -> tape-stop -> 1/60 -> X2 x5 -> REAL SPEED)
    x2_flash = 0.0
    if t < 2.9:
        sim_speed, speed_label, speed_mode = 1.0, "REAL SPEED", "real"
    elif t < 4.0:
        u = smoothstep(2.9, 4.0, t)
        sim_speed = 10.0 ** lerp(0.0, math.log10(1.0 / 60.0), u)
        speed_label, speed_mode = "SLOWING...", "slowing"
    elif t < 13.5:
        sim_speed, speed_label, speed_mode = 1.0 / 60.0, "SLOW-MO 1/60", "slow"
    elif t < 15.5:
        sim_speed, speed_label, speed_mode = 1.0 / 30.0, "SLOW-MO 1/30", "slow"
        x2_flash = 1.0 if (t - 13.5) < 0.75 else 0.0
    elif t < 17.5:
        sim_speed, speed_label, speed_mode = 1.0 / 15.0, "SLOW-MO 1/15", "slow"
        x2_flash = 1.0 if (t - 15.5) < 0.75 else 0.0
    elif t < 19.5:
        sim_speed, speed_label, speed_mode = 1.0 / 8.0, "SLOW-MO 1/8", "slow"
        x2_flash = 1.0 if (t - 17.5) < 0.75 else 0.0
    elif t < 21.5:
        sim_speed, speed_label, speed_mode = 1.0 / 4.0, "SLOW-MO 1/4", "slow"
        x2_flash = 1.0 if (t - 19.5) < 0.75 else 0.0
    elif t < 23.5:
        sim_speed, speed_label, speed_mode = 1.0 / 2.0, "SLOW-MO 1/2", "slow"
        x2_flash = 1.0 if (t - 21.5) < 0.75 else 0.0
    else:
        sim_speed, speed_label, speed_mode = 1.0, "REAL SPEED", "real"
        if (t - 23.5) < 0.65:
            x2_flash = 1.0

    # 2. Turbo RPM & Boost PSI (0.0s seamlessly matches 33.0s at 148,000 RPM, +22 PSI)
    jitter = math.sin(t * 23.0) * 900.0 + math.sin(t * 51.0) * 450.0
    if t < 2.9:
        rpm, boost = 148000.0 + jitter * 1.2, 22.0 + math.sin(t * 17.0) * 0.3
    elif t < 4.0:
        u = smoothstep(2.9, 4.0, t)
        rpm, boost = lerp(148000.0, 18000.0, u), lerp(22.0, 2.5, u)
    elif t < 13.5:
        u = (t - 4.0) / 9.5
        rpm, boost = lerp(18000.0, 28000.0, u) + jitter * 0.4, lerp(2.5, 5.5, u)
    elif t < 23.5:
        u = (t - 13.5) / 10.0
        rpm, boost = lerp(28000.0, 105000.0, u ** 1.35) + jitter * 0.6, lerp(5.5, 16.5, u ** 1.25)
    elif t < 25.0:
        u = smoothstep(23.5, 25.0, t)
        rpm, boost = lerp(105000.0, 118000.0, u) + jitter * 0.8, lerp(16.5, 18.0, u)
    elif t < 27.6:
        u = smoothstep(25.0, 27.6, t)
        rpm, boost = lerp(118000.0, 152000.0, u) + jitter, lerp(18.0, 22.5, u)
    elif t < 30.2:
        u = smoothstep(27.6, 30.2, t)
        flutter = math.sin((t - 27.6) * 24.0) * 4500.0 * (1.0 - u)
        rpm, boost = lerp(152000.0, 58000.0, u ** 0.75) + flutter, lerp(22.5, 1.2, u ** 0.65)
    else:
        u = smoothstep(30.2, 33.0, t)
        rpm, boost = lerp(58000.0, 148000.0, u ** 0.85) + jitter * 0.9, lerp(1.2, 22.0, u ** 0.9)

    rpm, boost = max(8000.0, rpm), max(0.0, boost)

    # 3. Cutaway peel & thermal hot glow & BOV valve pop
    if t < 3.0:
        cutaway = 0.0
    elif t < 4.0:
        cutaway = smoothstep(3.0, 4.0, t)
    elif t < 23.6:
        cutaway = 1.0
    elif t < 24.6:
        cutaway = lerp(1.0, 0.55, smoothstep(23.6, 24.6, t))
    elif t < 30.8:
        cutaway = 0.55
    else:
        cutaway = lerp(0.55, 0.0, smoothstep(30.8, 32.6, t))

    hot_glow = float(np.clip((rpm - 18000.0) / 132000.0, 0.0, 1.0) ** 0.85)
    if 27.6 <= t <= 29.85:
        dt_b = t - 27.6
        bov_open = float(np.clip(math.exp(-dt_b * 1.15) * (0.35 + 0.65 * (0.5 + 0.5 * math.sin(dt_b * 2.0 * math.pi * 4.6 - 0.4))), 0.0, 1.0))
    else:
        bov_open = 0.0

    # 4. 3D Camera Orbit & Zoom (exact loop pose at 0.0s and 33.0s)
    pose_loop = (0.28, 0.16, 13.0, 0.0, -0.35)
    pose_front = (0.0, 0.04, 12.8, 0.0, -0.35)
    pose_hot = (-0.22, 0.06, 9.6, -0.95, 0.55)
    pose_shaft = (0.0, 0.06, 9.8, 0.0, 0.65)
    pose_cold = (0.22, 0.06, 9.6, 0.95, 0.25)
    pose_cyl = (0.06, 0.08, 9.6, 0.0, -1.35)
    pose_orbit = (0.46, 0.22, 13.4, 0.0, -0.35)
    pose_bov = (0.26, 0.12, 10.6, 0.55, -0.30)
    blend = lambda p1, p2, u: tuple(lerp(a, b, u) for a, b in zip(p1, p2))

    if t < 3.0:
        cam = pose_loop
    elif t < 4.2:
        cam = blend(pose_loop, pose_hot, smoothstep(3.0, 4.2, t))
    elif t < 6.2:
        cam = pose_hot
    elif t < 7.2:
        cam = blend(pose_hot, pose_shaft, smoothstep(6.2, 7.2, t))
    elif t < 8.6:
        cam = pose_shaft
    elif t < 9.6:
        cam = blend(pose_shaft, pose_cold, smoothstep(8.6, 9.6, t))
    elif t < 11.0:
        cam = pose_cold
    elif t < 12.0:
        cam = blend(pose_cold, pose_cyl, smoothstep(11.0, 12.0, t))
    elif t < 13.4:
        cam = pose_cyl
    elif t < 14.6:
        cam = blend(pose_cyl, pose_front, smoothstep(13.4, 14.6, t))
    elif t < 23.5:
        cam = (pose_front[0] + math.sin((t - 14.6) * 0.65) * 0.08, *pose_front[1:])
    elif t < 25.0:
        cam = blend(pose_front, pose_orbit, smoothstep(23.5, 25.0, t))
    elif t < 27.3:
        u = (t - 25.0) / 2.3
        cam = (lerp(0.46, 0.56, u), lerp(0.22, 0.18, u), lerp(13.4, 12.6, u), 0.0, -0.35)
    elif t < 28.0:
        cam = blend((0.56, 0.18, 12.6, 0.0, -0.35), pose_bov, smoothstep(27.3, 28.0, t))
    elif t < 29.8:
        cam = pose_bov
    else:
        cam = blend(pose_bov, pose_loop, smoothstep(29.8, 32.8, t))

    chapter = ("1", "TWO WHEELS") if 4.0 <= t < 5.6 else (("2", "SPOOL UP") if 13.5 <= t < 15.1 else (("3", "FULL BOOST") if 23.5 <= t < 25.2 else None))
    caption = None
    for a, b, cap in [
        (4.2, 6.6, ("HOT EXHAUST SPINS", "THE RED WHEEL")),
        (6.6, 8.8, ("ONE SHAFT SPINS", "THE COLD WHEEL")),
        (8.8, 11.3, ("COLD WHEEL CRAMS", "2X MORE AIR IN")),
        (11.3, 13.5, ("MORE AIR =", "A BIGGER BANG!")),
        (13.8, 17.4, ("MORE EXHAUST ->", "MORE BOOST")),
        (17.4, 20.4, ("2X FASTER...", "THE FEEDBACK LOOP")),
        (20.4, 23.5, ("THE PULSES BLUR", "INTO TURBO WHINE")),
        (23.6, 25.2, ("FULL BOOST:", "+22 PSI AIR")),
        (25.2, 27.5, ("NOW... FLOOR IT!", "")),
        (27.6, 30.2, ("LIFT OFF ->", "BLOW-OFF VALVE!")),
        (30.4, 32.6, ("AND SPOOL", "RIGHT BACK UP")),
    ]:
        if a <= t < b:
            caption = cap
            break

    return {
        "t": t, "sim_speed": float(sim_speed), "speed_label": speed_label, "speed_mode": speed_mode,
        "x2_flash": float(x2_flash), "rpm": float(rpm), "boost": float(boost),
        "cutaway": float(cutaway), "hot_glow": hot_glow, "bov_open": bov_open,
        "cam": cam, "chapter": chapter, "caption": caption, "show_title": t < 3.4,
    }


def precompute_kinematics(fps=FPS, duration=DURATION):
    dt = 1.0 / fps
    n = int(round(duration * fps))
    states, bang_events = [], []
    turbo_angle, crank_angle = 0.0, 0.0

    for i in range(n):
        t = i * dt
        st = get_timeline_state(t)
        eng_rpm = max(1200.0, 1400.0 + (st["rpm"] - 18000.0) * (6200.0 / 132000.0))
        d_crank = (45.0 * (eng_rpm / 2700.0)) * st["sim_speed"] * dt * 2.0 * math.pi
        prev_c = int(math.floor(crank_angle / (2.0 * math.pi)))
        crank_angle += d_crank
        curr_c = int(math.floor(crank_angle / (2.0 * math.pi)))
        if curr_c > prev_c:
            frac = (curr_c * 2.0 * math.pi - (crank_angle - d_crank)) / max(d_crank, 1e-9)
            bang_events.append((t + frac * dt, st["boost"], st["sim_speed"], st["rpm"], "C"))

        d_turbo = max((st["rpm"] / 60.0) * 0.08 * st["sim_speed"] * dt * 2.0 * math.pi, 2.2 * st["sim_speed"] * 60.0 * dt)
        turbo_angle += d_turbo

        if bang_events:
            dt_b = max(0.0, t - bang_events[-1][0])
            f_dur = lerp(0.08, 0.48, 1.0 - min(1.0, st["sim_speed"] * 3.0))
            bang_flash = max(0.0, 1.0 - dt_b / f_dur) ** 1.5
        else:
            bang_flash = 0.0

        st["crank_angle"] = crank_angle
        st["turbo_angle"] = turbo_angle
        st["bang_flash"] = bang_flash
        states.append(st)

    return states, bang_events


def _build_mesh(st):
    batch = MeshBatch()
    cut, glow, t_ang, c_ang, flash, bov = st["cutaway"], st["hot_glow"], st["turbo_angle"], st["crank_angle"], st["bang_flash"], st["bov_open"]
    y_turbo, x_hot, x_cold, y_cyl = 0.90, -1.26, 1.26, -1.25

    # Stand
    batch.add_tris(*make_box((0.0, -3.15, 0.0), (4.2, 0.42, 2.1)), (46, 56, 86), 1)
    for sx in (-1.28, 1.28):
        batch.add_tris(*make_box((sx, -2.25, -0.35), (0.30, 1.55, 0.30)), (58, 70, 102), 2)
    batch.add_tris(*make_box((0.0, -3.14, 1.07), (2.25, 0.32, 0.08)), (26, 32, 52), 3)

    # Hot Turbine Snail & Impeller
    hot_shell = lerp_color((152, 74, 58), (244, 104, 42), glow)
    hot_flange = lerp_color((118, 56, 46), (210, 82, 34), glow)
    hot_blade = lerp_color((208, 122, 64), (255, 186, 76), glow)
    batch.add_tris(*make_horizontal_snail((x_hot, y_turbo, 0.0), -1, 0.92, 0.36, cut), hot_shell, 10, 0.38 * glow)
    if cut < 0.45:
        batch.add_tris(*make_cylinder((x_hot, y_turbo, 0.0), 0.86, 0.86, 0.56, "x", 16, False, True), hot_flange, 14, 0.32 * glow)
    batch.add_tris(*make_cylinder((x_hot - 0.56, y_turbo, 0.0), 0.48, 0.52, 0.24, "x", 12), hot_flange, 13, 0.30 * glow)
    batch.add_tris(*make_cylinder((x_hot - 0.82, y_turbo, 0.0), 0.34, 0.38, 0.42, "x", 12, False, False), hot_flange, 11, 0.35 * glow)
    batch.add_tris(*make_impeller((x_hot, y_turbo, 0.0), 0.72, 0.56, 10, t_ang, 0.55), hot_blade, 12, 0.45 * glow)

    # Center Cartridge & Spinning Steel Shaft
    for fx in (-0.64, 0.64):
        batch.add_tris(*make_cylinder((fx, y_turbo, 0.0), 0.50, 0.50, 0.16, "x", 14), (88, 98, 120), 23)
    v, f = make_cylinder((0.0, y_turbo, 0.0), 0.40, 0.40, 1.24, "x", 14, True, True)
    if cut > 0.05:
        f = [tri for tri in f if (v[tri[0], 2] + v[tri[1], 2] + v[tri[2], 2]) / 3.0 < 0.40 * (1.0 - cut * 1.45)]
    batch.add_tris(v, f, (108, 118, 138), 20)
    batch.add_tris(*make_cylinder((0.0, y_turbo + 0.52, -0.05), 0.12, 0.12, 0.34, "y", 8), (195, 165, 65), 24)
    batch.add_tris(*make_cylinder((0.0, y_turbo, 0.0), 0.16, 0.16, 2.68, "x", 12, rot=rot_x(t_ang)), (218, 226, 242), 21)
    for k, scol in enumerate([(255, 88, 195), (72, 238, 255), (255, 224, 65)]):
        ak = t_ang + k * (2.0 * math.pi / 3.0)
        batch.add_tris(*make_box((0.0, y_turbo + 0.19 * math.cos(ak), 0.19 * math.sin(ak)), (0.98, 0.10, 0.10), rot=rot_x(ak)), scol, 22, 0.55)

    # Cold Compressor Snail & Impeller
    batch.add_tris(*make_horizontal_snail((x_cold, y_turbo, 0.0), +1, 0.95, 0.37, cut), (146, 178, 212), 30)
    if cut < 0.45:
        batch.add_tris(*make_cylinder((x_cold, y_turbo, 0.0), 0.88, 0.88, 0.58, "x", 16, True, False), (118, 148, 184), 34)
    batch.add_tris(*make_cylinder((x_cold + 0.58, y_turbo, 0.0), 0.52, 0.48, 0.24, "x", 12), (118, 148, 184), 33)
    batch.add_tris(*make_cylinder((x_cold + 0.84, y_turbo, 0.0), 0.38, 0.44, 0.42, "x", 12, False, False), (118, 148, 184), 31)
    batch.add_tris(*make_impeller((x_cold, y_turbo, 0.0), 0.74, 0.58, 10, t_ang, -0.55), (108, 226, 252), 32, 0.18)

    # Piping & Blow-Off Valve
    exh_pts = [(-0.55, y_cyl + 0.52, 0.0), (-1.35, y_cyl + 0.52, 0.0), (-1.55, y_cyl + 1.00, 0.0), (-1.42, y_turbo - 0.88, 0.0)]
    boost_pts = [(1.42, y_turbo - 0.90, 0.0), (1.55, -0.25, 0.0), (1.38, y_cyl + 0.52, 0.0), (0.55, y_cyl + 0.52, 0.0)]
    batch.add_tris(*make_pipe(exh_pts, 0.21, 10, cut * 0.85), lerp_color((136, 68, 56), (235, 98, 38), glow), 40, 0.32 * glow)
    batch.add_tris(*make_pipe(boost_pts, 0.21, 10, cut * 0.85), (112, 168, 212), 41, 0.10)

    bov_x, bov_y = 1.72, -0.25
    batch.add_tris(*make_cylinder((bov_x, bov_y, 0.0), 0.22, 0.22, 0.36, "x", 10), (76, 92, 124), 42)
    if bov > 0.05:
        batch.add_tris(*make_cylinder((bov_x + 0.16 + bov * 0.14, bov_y, 0.0), 0.10, 0.10, 0.24 + bov * 0.25, "x", 8), (95, 245, 255), 44, 0.9)
    batch.add_tris(*make_cylinder((bov_x + 0.24 + bov * 0.30, bov_y, 0.0), 0.26, 0.20, 0.20, "x", 10), lerp_color((232, 68, 72), (255, 228, 65), bov), 43, 0.55 * bov)

    # Cutaway Cylinder, Piston & Crankshaft
    batch.add_tris(*make_cylinder((0.0, y_cyl, 0.0), 0.72, 0.72, 1.66, "y", 18, False, True, max(0.58, cut)), (124, 134, 154), 50)
    batch.add_tris(*make_box((0.0, y_cyl + 0.88, -0.10), (1.42, 0.22, 1.15)), (92, 102, 124), 51)
    batch.add_tris(*make_cylinder((0.0, y_cyl + 1.10, 0.0), 0.11, 0.11, 0.34, "y", 8), lerp_color((225, 232, 245), (255, 250, 140), flash), 52, flash)

    piston_y = y_cyl - 0.10 + 0.35 * math.cos(c_ang)
    batch.add_tris(*make_cylinder((0.0, piston_y, 0.0), 0.56, 0.56, 0.44, "y", 14), lerp_color((192, 202, 218), (255, 215, 135), flash * 0.65), 53, 0.35 * flash)

    crank_y = y_cyl - 1.22
    batch.add_tris(*make_cylinder((0.0, crank_y, -0.16), 0.62, 0.62, 0.24, "z", 16, rot=rot_z(-c_ang)), (76, 86, 112), 56)
    cpx, cpy = 0.34 * math.sin(c_ang), crank_y + 0.34 * math.cos(c_ang)
    batch.add_tris(*make_cylinder((cpx, cpy, 0.02), 0.13, 0.13, 0.26, "z", 10), (235, 192, 65), 57)
    rod_len = math.hypot(cpx, cpy - (piston_y - 0.20))
    rod_ang = math.atan2(cpx, -(cpy - (piston_y - 0.20)))
    batch.add_tris(*make_box((cpx * 0.5, (piston_y - 0.20 + cpy) * 0.5, 0.0), (0.16, rod_len, 0.16), rot=rot_z(rod_ang)), (158, 168, 188), 54)

    if flash > 0.05:
        ch_h = max(0.18, (y_cyl + 0.74) - (piston_y + 0.23))
        batch.add_tris(*make_cylinder((0.0, 0.5 * (y_cyl + 0.74 + piston_y + 0.23), 0.0), 0.52, 0.52, ch_h, "y", 12), lerp_color((255, 118, 28), (255, 252, 195), flash), 55, 1.0)

    return batch.compile()


def render_frame(st, bg_img):
    frame, proj = render_3d_pixel_frame(_build_mesh(st), st["cam"], bg_img)
    t, t_ang, flash, glow, boost, bov = st["t"], st["turbo_angle"], st["bang_flash"], st["hot_glow"], st["boost"], st["bov_open"]
    y_turbo, y_cyl = 0.90, -1.25
    flow = (t_ang * 0.22) % 1.0

    # Particles along hot exhaust, tailpipe flames, cold intake, boost charge, and BOV vent
    exh_path = [(-0.45, y_cyl + 0.52, 0.12), (-1.35, y_cyl + 0.52, 0.12), (-1.55, y_cyl + 1.00, 0.12), (-1.42, y_turbo - 0.65, 0.12), (-1.26, y_turbo + 0.05, 0.20)]
    for i in range(18):
        u = (i / 18 + flow) % 1.0
        sf = u * (len(exh_path) - 1)
        si = min(len(exh_path) - 2, int(sf))
        p0, p1, lf = exh_path[si], exh_path[si + 1], sf - si
        pr = proj((lerp(p0[0], p1[0], lf), lerp(p0[1], p1[1], lf) + math.sin(i * 11.3 + t * 9.0) * 0.09, lerp(p0[2], p1[2], lf)))
        if pr:
            draw_outlined_square(frame, pr[0], pr[1], 4 if glow > 0.5 else 3, (255, 215, 72) if (i % 3 == 0 and glow > 0.4) else (255, 118, 38))

    n_tail = 9 if glow > 0.4 else 4
    for i in range(n_tail):
        u = (i / n_tail + t_ang * 0.35) % 1.0
        pr = proj((-1.85 - u * (0.75 + 0.45 * glow), y_turbo + math.sin(i * 7.7 + t * 14.0) * (0.10 + 0.16 * u), 0.15))
        if pr:
            draw_outlined_square(frame, pr[0], pr[1], 4 if u < 0.5 else 3, (255, 240, 130) if u < 0.35 else ((255, 110, 35) if u < 0.7 else (120, 128, 148)))

    for i in range(12):
        u = (i / 12 + flow * 1.1) % 1.0
        pr = proj((2.55 - u * 0.95, y_turbo + math.sin(i * 5.1 + u * 6.0) * 0.20 * (1.0 - 0.5 * u), 0.15))
        if pr:
            draw_outlined_square(frame, pr[0], pr[1], 3, (120, 220, 255))

    boost_path = [(1.26, y_turbo - 0.25, 0.18), (1.50, y_turbo - 0.85, 0.15), (1.55, -0.25, 0.15), (1.38, y_cyl + 0.52, 0.15), (0.35, y_cyl + 0.52, 0.18)]
    n_boost = int(12 + boost * 1.15)
    for i in range(n_boost):
        u = (i / n_boost + flow * 1.25) % 1.0
        sf = u * (len(boost_path) - 1)
        si = min(len(boost_path) - 2, int(sf))
        p0, p1, lf = boost_path[si], boost_path[si + 1], sf - si
        pr = proj((lerp(p0[0], p1[0], lf) + math.cos(i * 9.3 + t * 10.0) * 0.07, lerp(p0[1], p1[1], lf) + math.sin(i * 13.7 + t * 11.0) * 0.10, lerp(p0[2], p1[2], lf)))
        if pr:
            draw_outlined_square(frame, pr[0], pr[1], 3, (225, 252, 255) if (boost > 12.0 and i % 2 == 0) else (75, 228, 255))

    if bov > 0.08:
        for i in range(22):
            u = (i / 22 + t * 4.2) % 1.0
            pr = proj((2.02 + u * 1.15, -0.25 + u * 0.45 + math.sin(i * 17.1) * 0.36 * u, 0.25))
            if pr:
                draw_outlined_square(frame, pr[0], pr[1], 4 if u < 0.5 else 3, (245, 255, 255) if u < 0.4 else (80, 238, 255))

    if flash > 0.22 and 4.0 <= t < 23.8:
        btxt = "BOOST BANG!" if 11.2 <= t < 13.6 else "BANG!"
        draw_bang_text(frame, proj((0.0, y_cyl + 0.35, 0.72)), btxt, scale=1 if len(btxt) > 6 else 2)

    pr_pl = proj((0.0, -3.14, 1.13))
    if pr_pl and 100 < pr_pl[1] < 405:
        draw_pixel_text(frame, pr_pl[0] - text_width("TURBO LAB") / 2, pr_pl[1] - 3, "TURBO LAB", (155, 175, 215))

    # 3D-pinned callouts
    if 4.3 <= t < 6.5:
        draw_callout(frame, proj((-1.26, y_turbo, 0.5)), (68, 118), "HOT TURBINE", (255, 128, 58), (255, 205, 130))
        draw_callout(frame, proj((-1.45, -0.30, 0.2)), (62, 305), "EXHAUST IN", (255, 128, 58), (255, 210, 140))
    elif 6.7 <= t < 8.7:
        draw_callout(frame, proj((0.0, y_turbo, 0.22)), (135, 122), "SOLID SHAFT", (255, 215, 65), (255, 240, 145))
    elif 8.9 <= t < 11.2:
        draw_callout(frame, proj((1.26, y_turbo, 0.5)), (202, 118), "COMPRESSOR", (95, 232, 255), (180, 248, 255))
        draw_callout(frame, proj((1.50, -0.30, 0.2)), (204, 300), "2X DENSE AIR", (95, 232, 255), (210, 252, 255))
    elif 11.3 <= t < 13.4:
        draw_callout(frame, proj((0.0, y_cyl + 0.45, 0.6)), (198, 285), "SUPERCHARGED!", (255, 215, 60), (255, 242, 135))
    elif 27.6 <= t < 30.1:
        draw_callout(frame, proj((2.05, -0.25, 0.25)), (186, 150), "STUTUTU!", (95, 245, 255), (235, 255, 255))

    # Shared HUD overlay
    draw_speed_badge(frame, st["speed_mode"], st["speed_label"])
    draw_x2_pop(frame, st["x2_flash"])
    if st["show_title"]:
        draw_title_card(
            frame,
            [("HOW DOES A", (245, 248, 255), 2), ("TURBOCHARGER", (255, 198, 52), 2), ("WORK?", (255, 198, 52), 2)],
            sub_bar="150,000 RPM: 2,500 SPINS A SECOND",
            show_sub=(t >= 0.45),
        )
    else:
        draw_caption_box(frame, st["caption"])

    draw_chapter_pill(frame, st["chapter"])
    draw_gauge_bar(frame, f"BOOST +{boost:4.1f} PSI", boost, 23.0, alert_label="BOV VENTING!", alert_active=(bov > 0.1))
    draw_tachometer(frame, st["rpm"], max_rpm=160000.0)
    return frame
