import math
import numpy as np

W, H = 270, 480


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / max(edge1 - edge0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def lerp_color(c1, c2, t):
    t = max(0.0, min(1.0, float(t)))
    return (
        c1[0] + (c2[0] - c1[0]) * t,
        c1[1] + (c2[1] - c1[1]) * t,
        c1[2] + (c2[2] - c1[2]) * t,
    )


def normalize(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


def look_at_matrix(eye, target, up=(0.0, 1.0, 0.0)):
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)
    fwd = normalize(target - eye)
    right = normalize(np.cross(fwd, up))
    true_up = np.cross(right, fwd)
    M = np.eye(4, dtype=np.float32)
    M[0, :3] = right
    M[1, :3] = true_up
    M[2, :3] = -fwd
    M[0, 3] = -np.dot(right, eye)
    M[1, 3] = -np.dot(true_up, eye)
    M[2, 3] = np.dot(fwd, eye)
    return M


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


class MeshBatch:
    """Collects 3D triangles with flat cel colors, emissive factors, and object IDs for the 1px outline shader."""
    def __init__(self):
        self.v0 = []
        self.v1 = []
        self.v2 = []
        self.colors = []
        self.obj_ids = []
        self.emissive = []

    def add_tris(self, verts, faces, color, obj_id, emissive=0.0):
        verts = np.asarray(verts, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int32)
        if len(faces) == 0:
            return
        self.v0.append(verts[faces[:, 0]])
        self.v1.append(verts[faces[:, 1]])
        self.v2.append(verts[faces[:, 2]])
        n = len(faces)
        self.colors.append(np.tile(np.asarray(color, dtype=np.float32), (n, 1)))
        self.obj_ids.append(np.full(n, obj_id, dtype=np.int32))
        self.emissive.append(np.full(n, emissive, dtype=np.float32))

    def compile(self):
        if not self.v0:
            return None
        return (
            np.concatenate(self.v0, axis=0),
            np.concatenate(self.v1, axis=0),
            np.concatenate(self.v2, axis=0),
            np.concatenate(self.colors, axis=0),
            np.concatenate(self.obj_ids, axis=0),
            np.concatenate(self.emissive, axis=0),
        )


# =============================================================================
# 3D MECHANICAL GEOMETRY PRIMITIVES
# =============================================================================

def make_box(center, size, rot=None):
    cx, cy, cz = center
    sx, sy, sz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    v = np.array([
        [-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz],
        [-sx, -sy,  sz], [sx, -sy,  sz], [sx, sy,  sz], [-sx, sy,  sz],
    ], dtype=np.float32)
    if rot is not None:
        v = v @ rot.T
    v += np.array([cx, cy, cz], dtype=np.float32)
    f = [
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ]
    return v, f


def make_cylinder(center, radius_a, radius_b, length, axis="z", segs=18,
                  cap_a=True, cap_b=True, cutaway_front=0.0, rot=None):
    half = length * 0.5
    angles = np.linspace(0, 2 * math.pi, segs, endpoint=False)
    verts = []
    for a in angles:
        ca, sa = math.cos(a), math.sin(a)
        if axis == "z":
            verts.append([radius_a * ca, radius_a * sa, -half])
            verts.append([radius_b * ca, radius_b * sa, +half])
        elif axis == "x":
            verts.append([-half, radius_a * ca, radius_a * sa])
            verts.append([+half, radius_b * ca, radius_b * sa])
        else:
            verts.append([radius_a * ca, -half, radius_a * sa])
            verts.append([radius_b * ca, +half, radius_b * sa])

    c_idx_a = len(verts)
    c_idx_b = len(verts) + 1
    if axis == "z":
        verts.append([0, 0, -half])
        verts.append([0, 0, +half])
    elif axis == "x":
        verts.append([-half, 0, 0])
        verts.append([+half, 0, 0])
    else:
        verts.append([0, -half, 0])
        verts.append([0, +half, 0])

    verts = np.array(verts, dtype=np.float32)
    faces = []
    for i in range(segs):
        j = (i + 1) % segs
        a_mid = (angles[i] + math.pi / segs) % (2 * math.pi)
        if cutaway_front > 0.0 and axis == "y":
            if math.sin(a_mid) > (1.0 - cutaway_front * 1.15):
                continue
        i0, i1 = 2 * i, 2 * i + 1
        j0, j1 = 2 * j, 2 * j + 1
        faces.append([i0, j0, j1])
        faces.append([i0, j1, i1])
        if cap_a:
            faces.append([c_idx_a, j0, i0])
        if cap_b and not (cutaway_front > 0.35 and axis == "z"):
            faces.append([c_idx_b, i1, j1])

    if rot is not None:
        verts = verts @ rot.T
    verts += np.asarray(center, dtype=np.float32)
    return verts, faces


def make_torus(center, r_maj=1.0, r_tube=0.22, u_segs=24, v_segs=10, axis="z", cutaway_front=0.0):
    """3D torus / ring (useful for flywheels, radial collector rings, clutch springs)."""
    cx, cy, cz = center
    verts = []
    u_vals = np.linspace(0, 2 * math.pi, u_segs, endpoint=False)
    v_vals = np.linspace(0, 2 * math.pi, v_segs, endpoint=False)
    for u in u_vals:
        cu, su = math.cos(u), math.sin(u)
        for v in v_vals:
            cv, sv = math.cos(v), math.sin(v)
            rr = r_maj + r_tube * cv
            if axis == "z":
                verts.append([cx + rr * cu, cy + rr * su, cz + r_tube * sv])
            elif axis == "x":
                verts.append([cx + r_tube * sv, cy + rr * cu, cz + rr * su])
            else:
                verts.append([cx + rr * cu, cy + r_tube * sv, cz + rr * su])
    verts = np.array(verts, dtype=np.float32)
    faces = []
    for ui in range(u_segs):
        un = (ui + 1) % u_segs
        for vi in range(v_segs):
            vn = (vi + 1) % v_segs
            a = ui * v_segs + vi
            b = ui * v_segs + vn
            c = un * v_segs + vn
            d = un * v_segs + vi
            if cutaway_front > 0.0:
                mz = 0.25 * (verts[a, 2] + verts[b, 2] + verts[c, 2] + verts[d, 2])
                if (mz - cz) > r_tube * (1.0 - cutaway_front * 1.15):
                    continue
            faces.append([a, b, c])
            faces.append([a, c, d])
    return verts, faces


def make_gear(center, r_root=0.42, r_tip=0.52, thickness=0.20, teeth=14, spin_angle=0.0, axis="z"):
    """3D toothed spur gear (useful for rotary sun/ring gears, cam gears, transmissions, watches)."""
    half = thickness * 0.5
    segs = teeth * 4
    verts = []
    for i in range(segs):
        a = spin_angle + i * (2.0 * math.pi / segs)
        r = r_tip if (i % 4 in (1, 2)) else r_root
        ca, sa = math.cos(a), math.sin(a)
        if axis == "z":
            verts.append([r * ca, r * sa, -half])
            verts.append([r * ca, r * sa, +half])
        elif axis == "x":
            verts.append([-half, r * ca, r * sa])
            verts.append([+half, r * ca, r * sa])
        else:
            verts.append([r * ca, -half, r * sa])
            verts.append([r * ca, +half, r * sa])
    c_a = len(verts)
    c_b = len(verts) + 1
    if axis == "z":
        verts.extend([[0, 0, -half], [0, 0, +half]])
    elif axis == "x":
        verts.extend([[-half, 0, 0], [+half, 0, 0]])
    else:
        verts.extend([[0, -half, 0], [0, +half, 0]])

    verts = np.array(verts, dtype=np.float32) + np.asarray(center, dtype=np.float32)
    faces = []
    for i in range(segs):
        j = (i + 1) % segs
        i0, i1, j0, j1 = 2 * i, 2 * i + 1, 2 * j, 2 * j + 1
        faces.append([i0, j0, j1])
        faces.append([i0, j1, i1])
        faces.append([c_a, j0, i0])
        faces.append([c_b, i1, j1])
    return verts, faces


def make_rotor_triangle(center, radius=1.05, depth=0.55, spin_angle=0.0, segs_per_side=8):
    """3D Reuleaux-style curved triangular Wankel rotor facing +Z."""
    half = depth * 0.5
    verts = []
    total = segs_per_side * 3
    for i in range(total):
        a = spin_angle + i * (2.0 * math.pi / total)
        # Reuleaux bulge: 3-lobed triangular profile
        local = (i % segs_per_side) / segs_per_side
        bulge = 0.72 + 0.28 * (1.0 - 4.0 * (local - 0.5) ** 2) * 0.35
        r = radius * (0.68 + 0.32 * abs(math.cos(1.5 * (a - spin_angle))))
        r = lerp(r, radius * bulge, 0.25)
        x, y = r * math.cos(a), r * math.sin(a)
        verts.append([x, y, -half])
        verts.append([x, y, +half])
    c_a = len(verts)
    c_b = len(verts) + 1
    verts.extend([[0, 0, -half], [0, 0, +half]])
    verts = np.array(verts, dtype=np.float32) + np.asarray(center, dtype=np.float32)
    faces = []
    for i in range(total):
        j = (i + 1) % total
        i0, i1, j0, j1 = 2 * i, 2 * i + 1, 2 * j, 2 * j + 1
        faces.append([i0, j0, j1])
        faces.append([i0, j1, i1])
        faces.append([c_a, j0, i0])
        faces.append([c_b, i1, j1])
    return verts, faces


def make_impeller(center, radius, depth, n_blades, spin_angle, twist=0.55):
    """True 3D curved turbocharger / jet-engine impeller wheel rotating around the X shaft."""
    verts = []
    faces = []
    cx, cy, cz = center

    hub_segs = 14
    for s in range(hub_segs):
        a = s * 2.0 * math.pi / hub_segs + spin_angle
        ca, sa = math.cos(a), math.sin(a)
        verts.append([cx - depth * 0.45, cy + radius * 0.28 * ca, cz + radius * 0.28 * sa])
        verts.append([cx + depth * 0.45, cy + radius * 0.16 * ca, cz + radius * 0.16 * sa])
    for s in range(hub_segs):
        ns = (s + 1) % hub_segs
        i0, i1, j0, j1 = 2 * s, 2 * s + 1, 2 * ns, 2 * ns + 1
        faces.append([i0, j0, j1])
        faces.append([i0, j1, i1])

    for b in range(n_blades):
        a0 = b * 2.0 * math.pi / n_blades + spin_angle
        a1 = a0 + twist
        base_idx = len(verts)
        steps = 3
        for k in range(steps + 1):
            frac = k / steps
            r = lerp(radius * 0.22, radius, frac)
            x_back = cx - depth * 0.42 + depth * 0.12 * (frac ** 1.4)
            x_front = cx + depth * 0.44 - depth * 0.36 * (frac ** 1.3)
            ang_back = a0 + 0.18 * frac
            ang_front = a1 + 0.28 * frac
            verts.append([x_back, cy + r * math.cos(ang_back), cz + r * math.sin(ang_back)])
            verts.append([x_front, cy + r * math.cos(ang_front), cz + r * math.sin(ang_front)])
        for k in range(steps):
            p0, p1 = base_idx + 2 * k, base_idx + 2 * k + 1
            p2, p3 = base_idx + 2 * (k + 1) + 1, base_idx + 2 * (k + 1)
            faces.append([p0, p1, p2])
            faces.append([p0, p2, p3])
            faces.append([p0, p2, p1])
            faces.append([p0, p3, p2])

    return np.array(verts, dtype=np.float32), faces


def make_horizontal_snail(center, side=-1, radius_maj=0.92, tube_r=0.34, cutaway=0.0, u_segs=26, v_segs=12):
    """True 3D logarithmic volute snail casing wrapping around a horizontal X shaft, with front cutaway."""
    cx, cy, cz = center
    verts = []
    faces = []
    u_vals = np.linspace(0.0, 2.0 * math.pi, u_segs + 1)
    v_vals = np.linspace(0.0, 2.0 * math.pi, v_segs, endpoint=False)

    for ui, u in enumerate(u_vals):
        frac = ui / u_segs
        R_m = radius_maj * (0.86 + 0.22 * frac)
        r_t = tube_r * (0.72 + 0.38 * frac)
        ca, sa = math.cos(u), math.sin(u)
        for v in v_vals:
            cv, sv = math.cos(v), math.sin(v)
            rr = R_m + r_t * cv
            verts.append([cx + r_t * sv * 1.15, cy + rr * ca, cz + rr * sa])

    for ui in range(u_segs):
        u_mid = (u_vals[ui] + u_vals[ui + 1]) * 0.5
        if cutaway > 0.05 and math.sin(u_mid) > (1.0 - cutaway * 1.18):
            continue
        for vi in range(v_segs):
            vj = (vi + 1) % v_segs
            a, b = ui * v_segs + vi, ui * v_segs + vj
            c, d = (ui + 1) * v_segs + vj, (ui + 1) * v_segs + vi
            faces.append([a, b, c])
            faces.append([a, c, d])
            if cutaway > 0.05:
                faces.append([a, c, b])
                faces.append([a, d, c])

    return np.array(verts, dtype=np.float32), faces


def make_pipe(points, radius=0.20, segs=10, cutaway_front=0.0):
    """Swept 3D tubular pipe along a 3D waypoint polyline with optional front cutaway."""
    pts = np.asarray(points, dtype=np.float32)
    n = len(pts)
    verts = []
    angles = np.linspace(0, 2 * math.pi, segs, endpoint=False)
    for i in range(n):
        if i == 0:
            tang = normalize(pts[1] - pts[0])
        elif i == n - 1:
            tang = normalize(pts[-1] - pts[-2])
        else:
            tang = normalize(pts[i + 1] - pts[i - 1])
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if abs(np.dot(tang, ref)) > 0.92:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        b1 = normalize(np.cross(tang, ref))
        b2 = np.cross(tang, b1)
        for a in angles:
            verts.append(pts[i] + radius * (math.cos(a) * b1 + math.sin(a) * b2))

    verts = np.array(verts, dtype=np.float32)
    faces = []
    for i in range(n - 1):
        for s in range(segs):
            ns = (s + 1) % segs
            p0, p1 = i * segs + s, i * segs + ns
            p2, p3 = (i + 1) * segs + ns, (i + 1) * segs + s
            if cutaway_front > 0.0:
                mid_z = 0.25 * (verts[p0, 2] + verts[p1, 2] + verts[p2, 2] + verts[p3, 2])
                ctr_z = 0.5 * (pts[i, 2] + pts[i + 1, 2])
                if (mid_z - ctr_z) > radius * (1.0 - cutaway_front * 1.1):
                    continue
            faces.append([p0, p1, p2])
            faces.append([p0, p2, p3])
            if cutaway_front > 0.0:
                faces.append([p0, p2, p1])
                faces.append([p0, p3, p2])
    return verts, faces


# =============================================================================
# 270x480 Z-BUFFER + CEL-SHADING + 1PX OUTLINE RASTERIZER
# =============================================================================

def render_3d_pixel_frame(mesh_compiled, cam_params, bg_img, outline_color=(14, 16, 26)):
    """
    NumPy per-pixel Z-buffer + 3-band Cel Shading + Screen-Space 1px Silhouette & Crease Outline Shader
    at exact native 270x480 resolution (scales cleanly 4x nearest-neighbor to 1080x1920).
    Returns (rgb_270x480, project_3d_to_2d_fn).
    """
    yaw, pitch, dist, tx, ty = cam_params
    eye = np.array([
        tx + dist * math.sin(yaw) * math.cos(pitch),
        ty + dist * math.sin(pitch),
        dist * math.cos(yaw) * math.cos(pitch),
    ], dtype=np.float32)
    target = np.array([tx, ty, 0.0], dtype=np.float32)
    V = look_at_matrix(eye, target)

    fov_y = math.radians(36.0)
    f_len = 1.0 / math.tan(fov_y * 0.5)
    aspect = W / H

    def project_point(pt3):
        p = np.array([pt3[0], pt3[1], pt3[2], 1.0], dtype=np.float32)
        vc = V @ p
        z = -vc[2]
        if z < 0.1:
            return None
        ndc_x = (vc[0] * f_len / aspect) / z
        ndc_y = (vc[1] * f_len) / z
        return ((ndc_x * 0.5 + 0.5) * W, (0.5 - ndc_y * 0.5) * H, z)

    v0, v1, v2, colors, obj_ids, emissive = mesh_compiled
    R = V[:3, :3]
    T = V[:3, 3]
    c0 = v0 @ R.T + T
    c1 = v1 @ R.T + T
    c2 = v2 @ R.T + T

    normals = normalize(np.cross(c1 - c0, c2 - c0))
    z0, z1, z2 = -c0[:, 2], -c1[:, 2], -c2[:, 2]
    valid = (z0 > 0.2) & (z1 > 0.2) & (z2 > 0.2)

    sx0 = ((c0[:, 0] * f_len / aspect) / np.maximum(z0, 0.1) * 0.5 + 0.5) * W
    sy0 = (0.5 - (c0[:, 1] * f_len) / np.maximum(z0, 0.1) * 0.5) * H
    sx1 = ((c1[:, 0] * f_len / aspect) / np.maximum(z1, 0.1) * 0.5 + 0.5) * W
    sy1 = (0.5 - (c1[:, 1] * f_len) / np.maximum(z1, 0.1) * 0.5) * H
    sx2 = ((c2[:, 0] * f_len / aspect) / np.maximum(z2, 0.1) * 0.5 + 0.5) * W
    sy2 = (0.5 - (c2[:, 1] * f_len) / np.maximum(z2, 0.1) * 0.5) * H

    area = (sx1 - sx0) * (sy2 - sy0) - (sx2 - sx0) * (sy1 - sy0)
    valid &= (area < -0.05)

    light_dir = normalize(np.array([-0.42, 0.68, 0.60], dtype=np.float32))
    ndotl = np.sum(normals * light_dir, axis=1)
    shade = np.where(ndotl > 0.55, 1.12, np.where(ndotl > 0.08, 0.86, 0.56))
    shade = shade * (1.0 - emissive) + 1.0 * emissive
    tri_rgb = np.clip(colors * shade[:, None], 0, 255).astype(np.uint8)

    fb_rgb = bg_img.copy()
    fb_z = np.full((H, W), 1e9, dtype=np.float32)
    fb_id = np.zeros((H, W), dtype=np.int32)
    fb_nx = np.zeros((H, W), dtype=np.float32)
    fb_ny = np.zeros((H, W), dtype=np.float32)

    for idx in np.nonzero(valid)[0]:
        x0, y0 = sx0[idx], sy0[idx]
        x1, y1 = sx1[idx], sy1[idx]
        x2, y2 = sx2[idx], sy2[idx]
        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(W - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(H - 1, int(math.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue

        xs = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)

        inv_a = 1.0 / area[idx]
        w0 = ((x1 - gx) * (y2 - gy) - (x2 - gx) * (y1 - gy)) * inv_a
        w1 = ((x2 - gx) * (y0 - gy) - (x0 - gx) * (y2 - gy)) * inv_a
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        z_pix = w0 * z0[idx] + w1 * z1[idx] + w2 * z2[idx]
        z_sub = fb_z[min_y:max_y + 1, min_x:max_x + 1]
        mask = inside & (z_pix < z_sub)
        if not np.any(mask):
            continue

        z_sub[mask] = z_pix[mask]
        fb_rgb[min_y:max_y + 1, min_x:max_x + 1][mask] = tri_rgb[idx]
        fb_id[min_y:max_y + 1, min_x:max_x + 1][mask] = obj_ids[idx]
        fb_nx[min_y:max_y + 1, min_x:max_x + 1][mask] = normals[idx, 0]
        fb_ny[min_y:max_y + 1, min_x:max_x + 1][mask] = normals[idx, 1]

    # Screen-space 1px silhouette & mechanical crease outline pass
    edge = np.zeros((H, W), dtype=bool)
    edge[:, :-1] |= (fb_id[:, :-1] != fb_id[:, 1:]) & ((fb_id[:, :-1] > 0) | (fb_id[:, 1:] > 0))
    edge[:-1, :] |= (fb_id[:-1, :] != fb_id[1:, :]) & ((fb_id[:-1, :] > 0) | (fb_id[1:, :] > 0))
    dz_x = np.abs(fb_z[:, :-1] - fb_z[:, 1:])
    dz_y = np.abs(fb_z[:-1, :] - fb_z[1:, :])
    edge[:, :-1] |= (fb_id[:, :-1] > 0) & (fb_id[:, 1:] > 0) & (dz_x > 0.28)
    edge[:-1, :] |= (fb_id[:-1, :] > 0) & (fb_id[1:, :] > 0) & (dz_y > 0.28)
    dn_x = np.abs(fb_nx[:, :-1] - fb_nx[:, 1:]) + np.abs(fb_ny[:, :-1] - fb_ny[:, 1:])
    dn_y = np.abs(fb_nx[:-1, :] - fb_nx[1:, :]) + np.abs(fb_ny[:-1, :] - fb_ny[1:, :])
    edge[:, :-1] |= (fb_id[:, :-1] > 0) & (fb_id[:, 1:] > 0) & (dn_x > 0.65)
    edge[:-1, :] |= (fb_id[:-1, :] > 0) & (fb_id[1:, :] > 0) & (dn_y > 0.65)

    fb_rgb[edge] = outline_color
    return fb_rgb, project_point
