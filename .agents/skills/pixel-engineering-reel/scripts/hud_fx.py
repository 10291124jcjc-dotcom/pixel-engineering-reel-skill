import math
import numpy as np
from PIL import Image, ImageDraw

W, H = 270, 480

# Built-in razor-sharp 5x7 pixel bitmap font (100% pixel-locked, zero blurry anti-aliasing)
FONT_5X7 = {
    'A': ["01110","10001","10001","11111","10001","10001","10001"],
    'B': ["11110","10001","10001","11110","10001","10001","11110"],
    'C': ["01111","10000","10000","10000","10000","10000","01111"],
    'D': ["11110","10001","10001","10001","10001","10001","11110"],
    'E': ["11111","10000","10000","11110","10000","10000","11111"],
    'F': ["11111","10000","10000","11110","10000","10000","10000"],
    'G': ["01111","10000","10000","10111","10001","10001","01110"],
    'H': ["10001","10001","10001","11111","10001","10001","10001"],
    'I': ["11111","00100","00100","00100","00100","00100","11111"],
    'J': ["00111","00010","00010","00010","10010","10010","01100"],
    'K': ["10001","10010","10100","11000","10100","10010","10001"],
    'L': ["10000","10000","10000","10000","10000","10000","11111"],
    'M': ["10001","11011","10101","10101","10001","10001","10001"],
    'N': ["10001","11001","10101","10011","10001","10001","10001"],
    'O': ["01110","10001","10001","10001","10001","10001","01110"],
    'P': ["11110","10001","10001","11110","10000","10000","10000"],
    'Q': ["01110","10001","10001","10001","10101","10010","01101"],
    'R': ["11110","10001","10001","11110","10100","10010","10001"],
    'S': ["01111","10000","10000","01110","00001","00001","11110"],
    'T': ["11111","00100","00100","00100","00100","00100","00100"],
    'U': ["10001","10001","10001","10001","10001","10001","01110"],
    'V': ["10001","10001","10001","10001","10001","01010","00100"],
    'W': ["10001","10001","10001","10101","10101","11011","10001"],
    'X': ["10001","10001","01010","00100","01010","10001","10001"],
    'Y': ["10001","10001","01010","00100","00100","00100","00100"],
    'Z': ["11111","00001","00010","00100","01000","10000","11111"],
    '0': ["01110","10011","10101","10101","11001","10001","01110"],
    '1': ["00100","01100","00100","00100","00100","00100","01110"],
    '2': ["01110","10001","00001","00110","01000","10000","11111"],
    '3': ["11110","00001","00001","01110","00001","00001","11110"],
    '4': ["00010","00110","01010","10010","11111","00010","00010"],
    '5': ["11111","10000","11110","00001","00001","10001","01110"],
    '6': ["01110","10000","11110","10001","10001","10001","01110"],
    '7': ["11111","00001","00010","00100","01000","01000","01000"],
    '8': ["01110","10001","10001","01110","10001","10001","01110"],
    '9': ["01110","10001","10001","01111","00001","00001","01110"],
    ':': ["00000","00100","00100","00000","00100","00100","00000"],
    '.': ["00000","00000","00000","00000","00000","01100","01100"],
    ',': ["00000","00000","00000","00000","00100","00100","01000"],
    '!': ["00100","00100","00100","00100","00100","00000","00100"],
    '?': ["01110","10001","00001","00110","00100","00000","00100"],
    '-': ["00000","00000","00000","11111","00000","00000","00000"],
    '+': ["00000","00100","00100","11111","00100","00100","00000"],
    '=': ["00000","00000","11111","00000","11111","00000","00000"],
    '/': ["00001","00010","00010","00100","01000","01000","10000"],
    '>': ["10000","01000","00100","00010","00100","01000","10000"],
    '<': ["00001","00010","00100","01000","00100","00010","00001"],
    '@': ["01110","10001","10111","10101","10110","10000","01110"],
    ' ': ["00000","00000","00000","00000","00000","00000","00000"],
}


def text_width(text, scale=1, spacing=1):
    if not text:
        return 0
    return len(text) * (5 * scale + spacing) - spacing


def draw_pixel_text(arr, x, y, text, color=(255, 255, 255), scale=1, spacing=1, shadow=None):
    text = text.upper()
    cx = int(round(x))
    cy = int(round(y))
    for ch in text:
        glyph = FONT_5X7.get(ch, FONT_5X7[' '])
        for ry, row in enumerate(glyph):
            for rx, bit in enumerate(row):
                if bit == '1':
                    px = cx + rx * scale
                    py = cy + ry * scale
                    if shadow is not None:
                        sx0, sy0 = max(0, px + scale), max(0, py + scale)
                        sx1, sy1 = min(W, px + 2 * scale), min(H, py + 2 * scale)
                        if sx0 < sx1 and sy0 < sy1:
                            arr[sy0:sy1, sx0:sx1] = shadow
                    x0, y0 = max(0, px), max(0, py)
                    x1, y1 = min(W, px + scale), min(H, py + scale)
                    if x0 < x1 and y0 < y1:
                        arr[y0:y1, x0:x1] = color
        cx += 5 * scale + spacing


def draw_rect_bordered(arr, x0, y0, x1, y1, fill=(12, 16, 30), border=(185, 200, 225)):
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    x0c, y0c = max(0, x0), max(0, y0)
    x1c, y1c = min(W - 1, x1), min(H - 1, y1)
    if x0c >= x1c or y0c >= y1c:
        return
    arr[y0c:y1c + 1, x0c:x1c + 1] = fill
    if border is not None:
        arr[y0c, x0c:x1c + 1] = border
        arr[y1c, x0c:x1c + 1] = border
        arr[y0c:y1c + 1, x0c] = border
        arr[y0c:y1c + 1, x1c] = border


def make_workshop_bg(theme="navy"):
    """
    Creates retro ribbed workshop / blueprint grid backdrop with subtle Bayer dithering.
    Themes: 'navy' (engines/automotive), 'olive' (aviation/military), 'charcoal' (F1/motorsport).
    """
    palettes = {
        "navy": ((18, 22, 42), (10, 12, 18), (16, 20, 36), (26, 32, 56)),
        "olive": ((24, 30, 20), (8, 10, 6), (20, 25, 16), (34, 42, 26)),
        "charcoal": ((20, 22, 26), (8, 8, 10), (16, 18, 22), (32, 34, 40)),
    }
    base_c, amp_c, flr_c, grid_c = palettes.get(theme, palettes["navy"])
    bg = np.zeros((H, W, 3), dtype=np.uint8)
    ys = np.linspace(0, 1, H)[:, None]
    for ch in range(3):
        bg[:, :, ch] = (base_c[ch] + amp_c[ch] * np.sin(ys * math.pi)).astype(np.uint8)

    for x in range(0, W, 18):
        bg[:365, x:min(W, x + 2)] = np.clip(bg[:365, x:min(W, x + 2)].astype(np.int16) - 6, 0, 255).astype(np.uint8)

    yy, xx = np.indices((H, W))
    dither = (xx % 2 == 0) & (yy % 2 == 0)
    bg[dither] = np.clip(bg[dither].astype(np.int16) + 3, 0, 255).astype(np.uint8)

    bg[365:, :] = flr_c
    bg[365, :] = tuple(min(255, c + 12) for c in grid_c)
    for gy in [380, 400, 425, 455]:
        bg[gy, :] = grid_c
    for gx_top in range(-120, W + 121, 30):
        for py in range(366, H):
            frac = (py - 365) / (H - 365)
            px = int(W * 0.5 + (gx_top - W * 0.5) * (1.0 + frac * 1.45))
            if 0 <= px < W:
                bg[py, px] = grid_c
    return bg


def draw_speed_badge(arr, mode, label):
    x0, y0 = 8, 12
    w_txt = text_width(label, scale=1, spacing=1)
    x1 = x0 + 14 + w_txt + 6
    y1 = y0 + 13
    border = (245, 195, 70) if mode == "real" else (145, 205, 245)
    txt_col = (255, 210, 85) if mode == "real" else (175, 225, 255)
    draw_rect_bordered(arr, x0, y0, x1, y1, fill=(10, 12, 22), border=border)
    if mode == "real":
        for dy in range(7):
            half = 3 - abs(dy - 3)
            arr[y0 + 3 + dy, x0 + 4:x0 + 5 + half] = txt_col
    else:
        arr[y0 + 3:y0 + 10, x0 + 4:x0 + 6] = txt_col
        arr[y0 + 3:y0 + 10, x0 + 8:x0 + 10] = txt_col
    draw_pixel_text(arr, x0 + 14, y0 + 3, label, color=txt_col, scale=1, spacing=1)


def draw_x2_pop(arr, flash_amt, label="X2"):
    if flash_amt <= 0.05:
        return
    tw = text_width(label, scale=2, spacing=2)
    draw_pixel_text(arr, W - tw - 10, 12, label, color=(255, 220, 45), scale=2, spacing=2, shadow=(15, 10, 0))


def draw_title_card(arr, lines, sub_bar=None, show_sub=True):
    """
    Act 0 opening title card.
    lines: list of (text, rgb_color, scale) tuples (typically 2-3 lines).
    sub_bar: optional shocking stat string (e.g. '150,000 RPM: 2,500 SPINS A SECOND').
    """
    box_h = 12 + sum(17 if sc == 2 else 11 for _, _, sc in lines)
    y0 = 34
    draw_rect_bordered(arr, 14, y0, W - 14, y0 + box_h, fill=(10, 12, 22), border=(215, 220, 235))
    y = y0 + 6
    for txt, col, sc in lines:
        sp = 2 if sc == 2 else 1
        tw = text_width(txt, scale=sc, spacing=sp)
        draw_pixel_text(arr, (W - tw) // 2, y, txt, color=col, scale=sc, spacing=sp, shadow=(20, 18, 12))
        y += 17 if sc == 2 else 11

    if sub_bar and show_sub:
        tw = text_width(sub_bar, scale=1, spacing=1)
        bx0 = max(6, (W - tw) // 2 - 5)
        bx1 = min(W - 6, (W + tw) // 2 + 5)
        sy0 = y0 + box_h + 4
        draw_rect_bordered(arr, bx0, sy0, bx1, sy0 + 13, fill=(14, 16, 28), border=(245, 190, 65))
        draw_pixel_text(arr, (W - tw) // 2, sy0 + 3, sub_bar, color=(255, 220, 110), scale=1, spacing=1)


def draw_caption_box(arr, caption):
    if caption is None:
        return
    l1, l2 = caption
    w1 = text_width(l1, scale=1, spacing=1)
    w2 = text_width(l2, scale=1, spacing=1) if l2 else 0
    bw = max(w1, w2) + 14
    bh = 25 if l2 else 15
    x0 = (W - bw) // 2
    y0 = 36
    draw_rect_bordered(arr, x0, y0, x0 + bw, y0 + bh, fill=(10, 13, 24), border=(190, 208, 235))
    draw_pixel_text(arr, (W - w1) // 2, y0 + 4, l1, color=(248, 250, 255), scale=1, spacing=1)
    if l2:
        col2 = (255, 208, 65) if any(k in l2.upper() for k in ("BANG", "BOOST", "WHINE", "VALVE", "RED", "SCREAM", "RUMBLE")) else (130, 235, 255)
        draw_pixel_text(arr, (W - w2) // 2, y0 + 14, l2, color=col2, scale=1, spacing=1)


def draw_chapter_pill(arr, chapter):
    if chapter is None:
        return
    num, title = chapter
    x0, y0 = 10, 412
    tw = text_width(title, scale=1, spacing=1)
    draw_rect_bordered(arr, x0, y0, x0 + 16 + tw + 8, y0 + 15, fill=(10, 13, 24), border=(210, 220, 240))
    draw_rect_bordered(arr, x0 + 2, y0 + 2, x0 + 12, y0 + 13, fill=(255, 205, 55), border=None)
    draw_pixel_text(arr, x0 + 5, y0 + 4, num, color=(12, 14, 22), scale=1, spacing=1)
    draw_pixel_text(arr, x0 + 17, y0 + 4, title, color=(248, 250, 255), scale=1, spacing=1)


def draw_gauge_bar(arr, label, value, max_val, alert_label=None, alert_active=False):
    """Bottom-left 16-segment LED bar meter (Boost PSI, Exhaust Temp, Pressure, etc.)."""
    x0, y0, x1, y1 = 10, 434, 148, 468
    border = (95, 240, 255) if alert_active else (130, 155, 195)
    draw_rect_bordered(arr, x0, y0, x1, y1, fill=(10, 13, 24), border=border)
    lbl = alert_label if (alert_active and alert_label) else label
    lbl_col = (105, 245, 255) if alert_active else ((255, 105, 75) if value > max_val * 0.78 else (150, 230, 255))
    draw_pixel_text(arr, x0 + 6, y0 + 5, lbl, color=lbl_col, scale=1, spacing=1)

    n_segs = 16
    filled = int(round(min(1.0, max(0.0, value / max(max_val, 1e-6))) * n_segs))
    for i in range(n_segs):
        sx, sy = x0 + 6 + i * 8, y0 + 17
        if i < filled:
            col = (255, 72, 52) if i >= 13 else ((255, 198, 48) if i >= 9 else (72, 225, 255))
        else:
            col = (28, 34, 56)
        arr[sy:sy + 11, sx:sx + 6] = col


def draw_firing_order_strip(arr, sequence, active_idx, title="FIRING ORDER"):
    """Radial / V10 style bottom firing-order ticker highlighting the currently firing cylinder."""
    x0, y0 = 10, 436
    cell_w = 13
    bw = max(text_width(title) + 12, len(sequence) * cell_w + 10)
    draw_rect_bordered(arr, x0, y0, x0 + bw, y0 + 30, fill=(10, 13, 24), border=(150, 175, 210))
    draw_pixel_text(arr, x0 + 5, y0 + 4, title, color=(185, 200, 225), scale=1, spacing=1)
    for i, cyl in enumerate(sequence):
        cx = x0 + 5 + i * cell_w
        cy = y0 + 15
        is_act = (i == active_idx)
        fill = (255, 215, 55) if is_act else (24, 30, 50)
        tcol = (14, 16, 26) if is_act else (180, 195, 220)
        draw_rect_bordered(arr, cx, cy, cx + 11, cy + 11, fill=fill, border=(95, 110, 145))
        draw_pixel_text(arr, cx + 3, cy + 2, str(cyl), color=tcol, scale=1, spacing=1)


def draw_step_sequencer(arr, steps_l, steps_r, active_step, title="CROSS-PLANE CRANK"):
    """V8-style 2-row cyan/pink drum-machine sequencer visualizing uneven left/right bank rhythms."""
    x0, y0 = 10, 424
    n = len(steps_l)
    cell_w = 16
    bw = n * cell_w + 10
    draw_rect_bordered(arr, x0, y0, x0 + bw, y0 + 42, fill=(10, 13, 24), border=(150, 175, 210))
    draw_pixel_text(arr, x0 + 5, y0 + 4, title, color=(215, 225, 242), scale=1, spacing=1)
    for i in range(n):
        cx = x0 + 5 + i * cell_w
        is_now = (i == active_step)
        # Top row = Left bank (cyan)
        c_l = (90, 240, 255) if steps_l[i] else (24, 30, 50)
        b_l = (255, 255, 255) if is_now else (75, 95, 130)
        draw_rect_bordered(arr, cx, y0 + 14, cx + 13, y0 + 24, fill=c_l, border=b_l)
        # Bottom row = Right bank (pink)
        c_r = (255, 95, 190) if steps_r[i] else (24, 30, 50)
        b_r = (255, 255, 255) if is_now else (75, 95, 130)
        draw_rect_bordered(arr, cx, y0 + 27, cx + 13, y0 + 37, fill=c_r, border=b_r)


def draw_tachometer(arr, rpm, max_rpm=160000.0):
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    cx, cy, r = 228, 438, 30
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(12, 14, 24), outline=(185, 195, 220))
    draw.ellipse([cx - r + 2, cy - r + 2, cx + r - 2, cy + r - 2], outline=(55, 65, 92))

    for i in range(9):
        frac = i / 8.0
        ang = math.radians(145.0 + frac * 250.0)
        x_out, y_out = cx + (r - 4) * math.cos(ang), cy + (r - 4) * math.sin(ang)
        x_in, y_in = cx + (r - 9) * math.cos(ang), cy + (r - 9) * math.sin(ang)
        col = (255, 65, 55) if frac >= 0.78 else (210, 220, 238)
        draw.line([(x_in, y_in), (x_out, y_out)], fill=col, width=1)

    for deg in range(340, 396, 3):
        ang = math.radians(deg)
        draw.point((int(round(cx + (r - 6) * math.cos(ang))), int(round(cy + (r - 6) * math.sin(ang)))), fill=(255, 60, 50))

    frac_r = min(1.0, max(0.0, rpm / max(max_rpm, 1.0)))
    n_ang = math.radians(145.0 + frac_r * 250.0)
    needle_col = (255, 85, 55) if frac_r > 0.78 else (255, 210, 60)
    draw.line([(cx, cy), (cx + (r - 8) * math.cos(n_ang), cy + (r - 8) * math.sin(n_ang))], fill=needle_col, width=2)
    draw.rectangle([cx - 2, cy - 2, cx + 2, cy + 2], fill=(235, 240, 250))

    out = np.array(img)
    rpm_str = f"{int(round(rpm / 1000.0))}K" if max_rpm >= 30000 else f"{int(round(rpm / 25.0) * 25)}"
    tw = text_width(rpm_str, scale=1, spacing=1)
    draw_pixel_text(out, cx - tw // 2, cy + 8, rpm_str, color=(255, 215, 70), scale=1, spacing=1)
    tw2 = text_width("RPM", scale=1, spacing=1)
    draw_pixel_text(out, cx - tw2 // 2, cy + 17, "RPM", color=(175, 190, 215), scale=1, spacing=1)
    arr[:] = out


def draw_callout(arr, anchor_xy, box_xy, text, border_col=(255, 210, 70), text_col=(255, 235, 130)):
    if anchor_xy is None:
        return
    ax, ay = int(round(anchor_xy[0])), int(round(anchor_xy[1]))
    bx, by = int(round(box_xy[0])), int(round(box_xy[1]))
    tw = text_width(text, scale=1, spacing=1)
    x0 = max(4, min(W - tw - 10, bx - tw // 2 - 4))
    y0 = max(58, min(H - 60, by - 6))
    x1, y1 = x0 + tw + 8, y0 + 13

    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    draw.line([(ax, ay), ((x0 + x1) // 2, (y0 + y1) // 2)], fill=border_col, width=1)
    draw.rectangle([ax - 1, ay - 1, ax + 1, ay + 1], fill=(255, 255, 255), outline=(12, 14, 24))
    arr[:] = np.array(img)
    draw_rect_bordered(arr, x0, y0, x1, y1, fill=(10, 12, 22), border=border_col)
    draw_pixel_text(arr, x0 + 4, y0 + 3, text, color=text_col, scale=1, spacing=1)


def draw_bang_text(arr, xy, text="BANG!", scale=2, color=(255, 232, 55)):
    if xy is None:
        return
    tw = text_width(text, scale=scale, spacing=1)
    bx, by = int(round(xy[0] - tw / 2)), int(round(xy[1] - 6))
    for ox, oy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        draw_pixel_text(arr, bx + ox, by + oy, text, color=(16, 12, 10), scale=scale, spacing=1)
    draw_pixel_text(arr, bx, by, text, color=color, scale=scale, spacing=1)


def draw_outlined_square(arr, x, y, size, fill_col, outline_col=(14, 16, 26)):
    hs = size // 2
    x0, y0 = int(round(x)) - hs, int(round(y)) - hs
    x1, y1 = x0 + size, y0 + size
    if x1 < 0 or y1 < 0 or x0 >= W or y0 >= H:
        return
    ox0, oy0, ox1, oy1 = max(0, x0 - 1), max(0, y0 - 1), min(W, x1 + 1), min(H, y1 + 1)
    if ox0 < ox1 and oy0 < oy1:
        arr[oy0:oy1, ox0:ox1] = outline_col
    fx0, fy0, fx1, fy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if fx0 < fx1 and fy0 < fy1:
        arr[fy0:fy1, fx0:fx1] = fill_col
