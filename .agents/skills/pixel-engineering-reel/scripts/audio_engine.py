import math
import wave
import numpy as np
from scipy.signal import butter, lfilter, fftconvolve

SR = 44100


def bandpass(sig, low, high, sr=SR, order=3):
    nyq = 0.5 * sr
    lo = max(20.0, min(low, nyq * 0.90))
    hi = max(lo + 20.0, min(high, nyq * 0.95))
    b, a = butter(order, [lo / nyq, hi / nyq], btype="band")
    return lfilter(b, a, sig)


def lowpass(sig, cutoff, sr=SR, order=3):
    nyq = 0.5 * sr
    c = max(25.0, min(cutoff, nyq * 0.95))
    b, a = butter(order, c / nyq, btype="low")
    return lfilter(b, a, sig)


def highpass(sig, cutoff, sr=SR, order=2):
    nyq = 0.5 * sr
    c = max(20.0, min(cutoff, nyq * 0.95))
    b, a = butter(order, c / nyq, btype="high")
    return lfilter(b, a, sig)


def make_stereo_reverb_ir(rt60=1.25, sr=SR, seed=7):
    rng = np.random.default_rng(seed)
    n = int(rt60 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    env = np.exp(-6.9 * t / rt60)
    pre = int(0.014 * sr)
    ir_l = rng.standard_normal(n) * env
    ir_r = rng.standard_normal(n) * env
    ir_l[:pre] = 0.0
    ir_r[:pre] = 0.0
    ir_l = bandpass(ir_l, 110.0, 4200.0, order=2)
    ir_r = bandpass(ir_r, 110.0, 4200.0, order=2)
    norm = np.sqrt(np.mean(ir_l ** 2) + np.mean(ir_r ** 2)) + 1e-12
    return (ir_l / norm) * 0.035, (ir_r / norm) * 0.035


def polyblep_saw(phase):
    p = (phase / (2.0 * np.pi)) % 1.0
    return 2.0 * p - 1.0


def synth_supersaw_reese(t_arr, freq_arr, detune_cents=(-14, -5, 0, 6, 15)):
    out_l = np.zeros_like(t_arr)
    out_r = np.zeros_like(t_arr)
    for i, cents in enumerate(detune_cents):
        ratio = 2.0 ** (cents / 1200.0)
        ph = np.cumsum(2.0 * np.pi * (freq_arr * ratio) / SR)
        v = polyblep_saw(ph) * 0.72 + np.sin(ph) * 0.28
        pan = i / max(1, len(detune_cents) - 1)
        out_l += v * math.cos(pan * math.pi * 0.5)
        out_r += v * math.sin(pan * math.pi * 0.5)
    norm = 1.0 / len(detune_cents)
    return out_l * norm, out_r * norm


def synth_engine_voice(t_arr, rpm_s, speed_s, engine_type, max_rpm, rng):
    """
    Parameter-driven mechanical engine synthesizer supporting 6 signature sound profiles:
      - 'turbo_i6'      : 2JZ inline-6 exhaust roar + Garrett air-jet spool
      - 'rotary'        : Wankel high-harmonic buzz/brap
      - 'v8_crossplane' : Deep lopsided American V8 rumble
      - 'radial'        : Low-RPM booming aircraft 9-cyl prop roar
      - 'v10_scream'    : 19,000 RPM F1 V10 high-pitch metallic wail
      - 'two_stroke'    : Raspy chainsaw/dirt-bike ring-ding-ding
    """
    n = len(t_arr)
    u_rpm = np.clip(rpm_s / max(max_rpm, 1.0), 0.0, 1.0)
    rough = lowpass(rng.standard_normal(n), 38.0, order=2) * 0.025

    if engine_type == "rotary":
        f_fire = np.clip((rpm_s / 60.0) * 2.0 * (0.22 + 0.78 * (speed_s ** 0.5)), 28.0, 520.0)
        ph = np.cumsum(2.0 * np.pi * f_fire * (1.0 + rough) / SR)
        raw = np.tanh(3.8 * (np.sin(ph) + 0.7 * np.sin(2 * ph) + 0.5 * np.sin(3 * ph) + 0.35 * np.sin(4 * ph)))
        roar = bandpass(raw, 180.0, 2600.0, order=2) * 0.65 + lowpass(raw, 220.0, order=2) * 0.45
        return roar, np.zeros(n), np.zeros(n)

    if engine_type == "v10_scream":
        f_fire = np.clip((rpm_s / 60.0) * 5.0 * (0.20 + 0.80 * (speed_s ** 0.48)), 40.0, 1650.0)
        ph = np.cumsum(2.0 * np.pi * f_fire * (1.0 + rough * 0.5) / SR)
        raw = np.tanh(2.8 * (np.sin(ph) + 0.6 * np.sin(2 * ph) + 0.4 * np.sin(3 * ph)))
        roar = bandpass(raw, 400.0, 4800.0, order=2) * 0.72 + lowpass(raw, 420.0, order=2) * 0.35
        return roar, np.zeros(n), np.zeros(n)

    if engine_type == "v8_crossplane":
        f_fire = np.clip((rpm_s / 60.0) * 4.0 * (0.20 + 0.80 * (speed_s ** 0.52)), 24.0, 420.0)
        ph = np.cumsum(2.0 * np.pi * f_fire * (1.0 + rough * 1.4) / SR)
        # Lopsided 0.5x + 0.75x sub-harmonic gives unmistakable V8 burble
        raw = np.tanh(3.4 * (np.sin(ph) + 0.62 * np.sin(0.5 * ph) + 0.38 * np.sin(0.75 * ph) + 0.35 * np.sin(2 * ph)))
        roar = lowpass(raw, 420.0, order=2) * 0.85 + bandpass(raw, 320.0, 1300.0, order=2) * 0.52
        return roar, np.zeros(n), np.zeros(n)

    if engine_type == "radial":
        f_fire = np.clip((rpm_s / 60.0) * 4.5 * (0.20 + 0.80 * (speed_s ** 0.52)), 24.0, 260.0)
        ph = np.cumsum(2.0 * np.pi * f_fire * (1.0 + rough * 1.3) / SR)
        raw = np.tanh(2.8 * (np.sin(ph) + 0.65 * np.sin(0.5 * ph) + 0.35 * np.sin(2 * ph)))
        roar = lowpass(raw, 360.0, order=2) * 0.90 + bandpass(raw, 220.0, 900.0, order=2) * 0.45
        return roar, np.zeros(n), np.zeros(n)

    # Default: 'turbo_i6' (2JZ gritty inline-6 growl + Garrett rushing air-jet turbine spool!)
    eng_rpm = 1350.0 + u_rpm * 6650.0
    f_fire = np.clip((eng_rpm / 60.0) * 3.0 * (0.20 + 0.80 * (speed_s ** 0.52)), 28.0, 420.0)
    ph = np.cumsum(2.0 * np.pi * f_fire * (1.0 + rough) / SR)
    pulse = np.tanh(3.2 * (np.sin(ph) + 0.55 * np.sin(2.0 * ph + 0.5) + 0.35 * np.sin(3.0 * ph + 1.1)))
    sub_growl = np.sin(0.5 * ph) * 0.45 + np.sin(1.5 * ph) * 0.28
    rasp = bandpass(rng.standard_normal(n), 350.0, 2200.0, order=2) * (0.45 + 0.55 * np.maximum(0.0, np.sin(ph)))
    raw_exh = pulse * 0.58 + sub_growl * 0.36 + rasp * 0.28
    roar = np.tanh((lowpass(raw_exh, 340.0, order=2) * 0.85 + bandpass(raw_exh, 380.0, 1450.0, order=2) * 0.65) * 1.45) * 0.72

    # Swept Garrett air-jet spool
    white = rng.standard_normal(n)
    air_lo = bandpass(white, 700.0, 1800.0, order=2)
    air_mid = bandpass(white, 1600.0, 3600.0, order=2)
    air_hi = bandpass(white, 3200.0, 6800.0, order=2)
    u_eff = u_rpm * (0.25 + 0.75 * (speed_s ** 0.45))
    turbo_air = air_lo * (1.0 - u_eff) * 0.55 + air_mid * np.sin(u_eff * np.pi) * 0.95 + air_hi * (u_eff ** 1.3) * 0.85

    f_spool = np.clip((260.0 + u_rpm * 1550.0) * (0.22 + 0.78 * (speed_s ** 0.42)), 90.0, 1880.0)
    ph_w1 = np.cumsum(2.0 * np.pi * f_spool / SR)
    ph_w2 = np.cumsum(2.0 * np.pi * (f_spool * 1.006) / SR)
    whine = (0.55 * np.sin(ph_w1) + 0.45 * np.sin(ph_w2)) * (u_eff ** 1.6) * 0.16
    jet_l = turbo_air * (0.12 + 0.42 * (u_eff ** 1.2)) + whine
    jet_r = np.roll(turbo_air, 17) * (0.12 + 0.42 * (u_eff ** 1.2)) + whine
    return roar, jet_l, jet_r


def synthesize_audio(scene_module, out_wav_path):
    """
    Universal frame-synced Cinema / Dark-Techno DSP soundtrack generator.
    Reads scene_module.DURATION, scene_module.FPS, scene_module.get_timeline_state(t),
    scene_module.precompute_kinematics(), and scene_module.get_audio_spec().
    """
    duration = float(scene_module.DURATION)
    fps = int(scene_module.FPS)
    spec = scene_module.get_audio_spec()

    n_samples = int(round(duration * SR))
    t_arr = np.arange(n_samples, dtype=np.float64) / SR
    rng = np.random.default_rng(spec.get("seed", 2026))

    _, bang_events = scene_module.precompute_kinematics(fps=fps, duration=duration)

    ctrl_n = int(duration * 100) + 1
    ctrl_t = np.linspace(0.0, duration, ctrl_n)
    ctrl_rpm = np.zeros(ctrl_n)
    ctrl_speed = np.zeros(ctrl_n)
    for i, ct in enumerate(ctrl_t):
        st = scene_module.get_timeline_state(ct)
        ctrl_rpm[i] = st["rpm"]
        ctrl_speed[i] = st["sim_speed"]

    rpm_s = np.interp(t_arr, ctrl_t, ctrl_rpm)
    speed_s = np.interp(t_arr, ctrl_t, ctrl_speed)

    ir_l, ir_r = make_stereo_reverb_ir(rt60=spec.get("reverb_rt60", 1.25))
    dry_l = np.zeros(n_samples, dtype=np.float64)
    dry_r = np.zeros(n_samples, dtype=np.float64)
    rev_l = np.zeros(n_samples, dtype=np.float64)
    rev_r = np.zeros(n_samples, dtype=np.float64)

    bpm = float(spec.get("bpm", 130.0))
    beat_sec = 60.0 / bpm
    sc_env = np.ones(n_samples, dtype=np.float64)

    # Optional duck windows (e.g. BOV STUTUTU solo or pre-drop vacuum)
    duck_env = np.ones(n_samples, dtype=np.float64)
    for (d0, d1, depth) in spec.get("duck_windows", []):
        m = ((t_arr >= d0) & (t_arr <= d1)).astype(np.float64)
        duck_env *= (1.0 - depth * lowpass(m, 22.0))

    # 1. Cinema 3-layer slow-mo & riser BANG! kicks (supports L/R bank panning for V8/Boxer!)
    for ev in bang_events:
        t_fire = ev[0]
        intensity = ev[1] if len(ev) > 1 else 10.0
        spd = ev[2] if len(ev) > 2 else 0.05
        bank = ev[4] if len(ev) > 4 else "C"
        if spd >= 0.85:
            continue
        idx0 = int(round(t_fire * SR))
        if idx0 < 0 or idx0 >= n_samples or duck_env[idx0] < 0.35:
            continue

        k_dur = 0.42 if spd <= 0.05 else (0.22 if spd <= 0.20 else 0.085)
        k_len = min(int(k_dur * SR), n_samples - idx0)
        if k_len < 48:
            continue
        kt = np.arange(k_len, dtype=np.float64) / SR

        pitch_shift = 1.08 if bank == "R" else (0.94 if bank == "L" else 1.0)
        f_hi = (165.0 + intensity * 3.0) * pitch_shift
        f_lo = (39.0 + min(22.0, spd * 30.0)) * pitch_shift
        tau = 0.028 if spd <= 0.12 else 0.014
        ph_k = 2.0 * np.pi * (f_lo * kt + (f_hi - f_lo) * tau * (1.0 - np.exp(-kt / tau)))
        sub_decay = 0.16 if spd <= 0.05 else (0.075 if spd <= 0.25 else 0.028)
        sub_hit = np.tanh(np.sin(ph_k) * 1.45) * np.exp(-kt / sub_decay)

        body_n = bandpass(rng.standard_normal(k_len), 180.0, 950.0, order=2)
        body_hit = body_n * np.exp(-kt / (0.048 if spd <= 0.10 else 0.020)) * 0.55
        crack_n = bandpass(rng.standard_normal(k_len), 1800.0, 6200.0, order=2)
        crack_hit = crack_n * np.exp(-kt / 0.012) * 0.42

        gain = (0.82 + 0.018 * intensity) * (1.0 if spd < 0.30 else 0.72)
        hit = (sub_hit * 0.88 + body_hit * 0.55 + crack_hit * 0.48) * gain
        pan_l = 1.15 if bank == "L" else (0.85 if bank == "R" else 1.0)
        pan_r = 0.85 if bank == "L" else (1.15 if bank == "R" else 1.0)
        dry_l[idx0:idx0 + k_len] += hit * pan_l
        dry_r[idx0:idx0 + k_len] += hit * pan_r
        if spd <= 0.28:
            rs = (body_hit * 0.65 + crack_hit * 0.70) * gain * (1.1 if spd <= 0.05 else 0.55)
            rev_l[idx0:idx0 + k_len] += rs * pan_l
            rev_r[idx0:idx0 + k_len] += rs * pan_r

    # 2. Continuous physical engine voice + optional turbo air jet
    roar, jet_l, jet_r = synth_engine_voice(
        t_arr, rpm_s, speed_s,
        spec.get("engine_type", "turbo_i6"),
        float(spec.get("max_rpm", 150000.0)),
        rng
    )
    roar_env = np.clip((speed_s ** 0.55) * 0.85, 0.04, 0.82) * duck_env
    dry_l += roar * roar_env * 0.68
    dry_r += roar * roar_env * 0.68
    jet_env = (0.12 + 0.88 * (speed_s ** 0.42)) * duck_env
    dry_l += jet_l * jet_env * 0.62
    dry_r += jet_r * jet_env * 0.62
    rev_l += jet_l * jet_env * 0.16
    rev_r += jet_r * jet_env * 0.16

    # 3. Tape-stop drop impact + X2 metallic snaps + EDM white-noise riser
    t_drop = spec.get("tape_stop_impact_time")
    if t_drop is not None:
        idx_d = int(t_drop * SR)
        d_len = min(int(1.10 * SR), n_samples - idx_d)
        dt_d = np.arange(d_len) / SR
        ph_d = 2.0 * np.pi * (36.0 * dt_d + 95.0 * 0.075 * (1.0 - np.exp(-dt_d / 0.075)))
        boom = np.tanh(np.sin(ph_d) * 1.6) * np.exp(-dt_d / 0.34) * 0.92
        bc = bandpass(rng.standard_normal(d_len), 300.0, 2800.0, order=2) * np.exp(-dt_d / 0.04) * 0.45
        dry_l[idx_d:idx_d + d_len] += boom + bc
        dry_r[idx_d:idx_d + d_len] += boom + bc
        rev_l[idx_d:idx_d + d_len] += bc * 1.2
        rev_r[idx_d:idx_d + d_len] += bc * 1.2

    for tx in spec.get("x2_times", []):
        ix = int(tx * SR)
        sl = min(int(0.14 * SR), n_samples - ix)
        if sl > 16:
            st_a = np.arange(sl) / SR
            snap = bandpass(rng.standard_normal(sl), 1400.0, 5800.0, order=2) * np.exp(-st_a / 0.018) * 0.42
            dry_l[ix:ix + sl] += snap
            dry_r[ix:ix + sl] += snap
            rev_l[ix:ix + sl] += snap * 0.9
            rev_r[ix:ix + sl] += snap * 0.9

    r_win = spec.get("riser_window")
    if r_win:
        r0, r1 = int(r_win[0] * SR), int(r_win[1] * SR)
        if r1 > r0:
            ru = np.linspace(0.0, 1.0, r1 - r0)
            wn = rng.standard_normal(r1 - r0)
            riser = (
                bandpass(wn, 300.0, 1200.0, order=2) * (1.0 - ru) * 0.25
                + bandpass(wn, 1200.0, 3800.0, order=2) * np.sin(ru * np.pi) * 0.55
                + bandpass(wn, 3500.0, 9500.0, order=2) * (ru ** 1.8) * 0.95
            ) * (ru ** 1.5) * 0.34
            rev_l[r0:r1] += riser
            rev_r[r0:r1] += np.roll(riser, 23)

    # 4. Dark Reese Bass + 130 BPM Club Groove on active Drop intervals
    drop_windows = spec.get("drop_windows", [(0.0, 2.85), (duration - 9.5, duration)])
    def in_windows(t_val, wins):
        return any(a <= t_val < b for (a, b) in wins)

    bass_freq = np.full(n_samples, 73.42)  # D2
    riff_notes = spec.get("bass_riff", [73.42, 73.42, 87.31, 73.42, 98.00, 87.31, 73.42, 65.41])
    step_sec = beat_sec * 0.5
    for idx_s in range(int(duration / step_sec) + 1):
        ts0 = idx_s * step_sec
        if in_windows(ts0, drop_windows):
            i0 = int(ts0 * SR)
            i1 = min(n_samples, int((ts0 + step_sec) * SR))
            bass_freq[i0:i1] = riff_notes[idx_s % len(riff_notes)]

    reese_l, reese_r = synth_supersaw_reese(t_arr, bass_freq)
    sub_bass = np.sin(np.cumsum(2.0 * np.pi * (bass_freq * 0.5) / SR)) * 0.55
    r_dark_l, r_dark_r = lowpass(reese_l, 260.0, order=3), lowpass(reese_r, 260.0, order=3)
    r_mid_l, r_mid_r = lowpass(reese_l, 950.0, order=3), lowpass(reese_r, 950.0, order=3)
    r_hi_l, r_hi_r = lowpass(reese_l, 2800.0, order=3), lowpass(reese_r, 2800.0, order=3)

    r_start = r_win[0] if r_win else duration * 0.4
    r_span = (r_win[1] - r_win[0]) if r_win else duration * 0.3
    bright = np.clip((t_arr - r_start) / max(r_span, 1.0), 0.0, 1.0)
    is_drop = np.zeros(n_samples, dtype=np.float64)
    for (a, b) in drop_windows:
        is_drop[(t_arr >= a) & (t_arr < b)] = 1.0
    is_drop = lowpass(is_drop, 18.0)

    r_mix_l = r_dark_l * (1.0 - bright) * (1.0 - is_drop) + r_mid_l * bright * (1.0 - is_drop) + r_hi_l * is_drop
    r_mix_r = r_dark_r * (1.0 - bright) * (1.0 - is_drop) + r_mid_r * bright * (1.0 - is_drop) + r_hi_r * is_drop

    sixteenth = beat_sec * 0.25
    for s_idx in range(int(duration / sixteenth) + 1):
        ts = s_idx * sixteenth
        ib = int(ts * SR)
        if ib >= n_samples:
            continue
        in_d = in_windows(ts, drop_windows)
        in_r = bool(r_win and r_win[0] <= ts < r_win[1])
        if in_d or (in_r and s_idx % 2 == 0):
            hl = min(int(0.045 * SR), n_samples - ib)
            ht = np.arange(hl) / SR
            accent = 1.0 if (s_idx % 4 == 2) else 0.55
            hat = highpass(rng.standard_normal(hl), 7200.0, order=2) * np.exp(-ht / 0.011) * 0.20 * accent
            if in_r:
                hat *= np.clip((ts - r_win[0]) / max(r_span, 1.0), 0.2, 1.0) * 0.75
            dry_l[ib:ib + hl] += hat * 0.90
            dry_r[ib:ib + hl] += hat * 1.10
        if not in_d:
            continue
        if s_idx % 4 == 0:
            kl = min(int(0.18 * SR), n_samples - ib)
            kt = np.arange(kl) / SR
            kph = 2.0 * np.pi * (44.0 * kt + 145.0 * 0.018 * (1.0 - np.exp(-kt / 0.018)))
            kick = np.tanh(np.sin(kph) * 1.55) * np.exp(-kt / 0.068) * 0.78
            click = bandpass(rng.standard_normal(kl), 1800.0, 5000.0, order=2) * np.exp(-kt / 0.004) * 0.28
            dry_l[ib:ib + kl] += kick + click
            dry_r[ib:ib + kl] += kick + click
            sc_len = min(int(0.15 * SR), n_samples - ib)
            sc_env[ib:ib + sc_len] = np.minimum(sc_env[ib:ib + sc_len], 0.25 + 0.75 * (np.arange(sc_len) / sc_len))
        if s_idx % 8 == 4:
            sl = min(int(0.16 * SR), n_samples - ib)
            st_a = np.arange(sl) / SR
            sn_tone = np.sin(2.0 * np.pi * 195.0 * st_a) * np.exp(-st_a / 0.032) * 0.38
            sn_noise = bandpass(rng.standard_normal(sl), 1100.0, 6800.0, order=2) * np.exp(-st_a / 0.048) * 0.56
            dry_l[ib:ib + sl] += sn_tone + sn_noise
            dry_r[ib:ib + sl] += sn_tone + sn_noise
            rev_l[ib:ib + sl] += sn_noise * 0.75
            rev_r[ib:ib + sl] += sn_noise * 0.75

    bass_lvl = (0.24 + 0.28 * bright + 0.24 * is_drop) * sc_env * duck_env
    dry_l += (r_mix_l * 0.58 + sub_bass * 0.42) * bass_lvl
    dry_r += (r_mix_r * 0.58 + sub_bass * 0.42) * bass_lvl

    # 5. Special Mechanical Signature FX (BOV STUTUTU flutter, Exhaust Backfire BRAPS, etc.)
    for fx in spec.get("special_fx", []):
        if fx["type"] == "bov_flutter":
            t0 = fx["start"]
            p_offs = [0.00, 0.19, 0.40, 0.63, 0.89, 1.18]
            p_amps = [1.05, 0.92, 0.78, 0.62, 0.44, 0.26]
            p_f0 = [1350, 1210, 1080, 960, 860, 780]
            ix_pop = int((t0 - 0.02) * SR)
            pl_pop = min(int(0.05 * SR), n_samples - ix_pop)
            if pl_pop > 16:
                pt_p = np.arange(pl_pop) / SR
                pop_s = bandpass(rng.standard_normal(pl_pop), 900.0, 4200.0, order=2) * np.exp(-pt_p / 0.007) * 0.72
                dry_l[ix_pop:ix_pop + pl_pop] += pop_s
                dry_r[ix_pop:ix_pop + pl_pop] += pop_s
            for po, pa, pf in zip(p_offs, p_amps, p_f0):
                idx_p = int((t0 + po) * SR)
                plen = min(int(0.21 * SR), n_samples - idx_p)
                if plen < 64:
                    continue
                pt = np.arange(plen) / SR
                env = np.minimum(1.0, pt / 0.005) * np.exp(-pt / 0.052)
                raw_n = rng.standard_normal(plen)
                air_core = bandpass(raw_n, pf * 0.85, pf * 2.1, order=4) * 2.4
                air_hiss = bandpass(raw_n, 2800.0, 8200.0, order=2) * 1.1
                f_ch = pf * (1.12 - 0.28 * (pt / 0.16))
                stall = np.tanh(np.sin(np.cumsum(2.0 * np.pi * f_ch / SR)) * 1.4) * np.exp(-pt / 0.036) * 0.34
                sig_p = np.tanh((air_core + air_hiss + stall) * 1.15) * env * pa * 0.92
                dry_l[idx_p:idx_p + plen] += sig_p * 0.88
                dry_r[idx_p:idx_p + plen] += sig_p * 1.12
                rev_l[idx_p:idx_p + plen] += sig_p * 0.62
                rev_r[idx_p:idx_p + plen] += sig_p * 0.72
        elif fx["type"] == "exhaust_brap":
            for tb in fx.get("times", []):
                ix = int(tb * SR)
                bl = min(int(0.12 * SR), n_samples - ix)
                if bl > 32:
                    bt = np.arange(bl) / SR
                    brap = bandpass(rng.standard_normal(bl), 160.0, 2400.0, order=2) * np.exp(-bt / 0.022) * 0.95
                    dry_l[ix:ix + bl] += brap
                    dry_r[ix:ix + bl] += brap
                    rev_l[ix:ix + bl] += brap * 0.8
                    rev_r[ix:ix + bl] += brap * 0.8

    # 6. Stereo Hall Reverb + Mastering
    wet_l = fftconvolve(rev_l, ir_l, mode="full")[:n_samples]
    wet_r = fftconvolve(rev_r, ir_r, mode="full")[:n_samples]
    stereo = np.stack([dry_l + wet_l * 0.75, dry_r + wet_r * 0.75], axis=1)
    stereo[:, 0] = highpass(stereo[:, 0], 28.0)
    stereo[:, 1] = highpass(stereo[:, 1], 28.0)

    fade_n = int(0.035 * SR)
    stereo[:fade_n] *= np.linspace(0.0, 1.0, fade_n)[:, None]
    stereo[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)[:, None]

    rms_cur = np.sqrt(np.mean(stereo ** 2)) + 1e-12
    target_db = float(spec.get("target_rms_db", -13.5))
    stereo *= (10.0 ** (target_db / 20.0)) / rms_cur
    stereo = np.tanh(stereo * 1.25) * 0.82

    final_rms = 20.0 * math.log10(float(np.sqrt(np.mean(stereo ** 2))) + 1e-12)
    final_peak = 20.0 * math.log10(float(np.max(np.abs(stereo))) + 1e-12)

    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(out_wav_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    return {"duration": duration, "rms_db": final_rms, "peak_db": final_peak, "bangs": len(bang_events)}
