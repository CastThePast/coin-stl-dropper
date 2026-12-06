from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
import struct
from typing import Tuple

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter, ImageOps


INNER_ZONE_RATIO = 35.0 / 48.0  # preserve the original Dropper proportions

# Fixed angular samples keep guide registration fast enough for class batches.
_GUIDE_ANGLES = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
_GUIDE_CA = np.cos(_GUIDE_ANGLES)
_GUIDE_SA = np.sin(_GUIDE_ANGLES)


@dataclass
class CoinSettings:
    diameter_mm: float = 44.0
    body_thickness_mm: float = 4.0
    relief_mm: float = 0.8
    inner_zone_ratio: float = INNER_ZONE_RATIO

    # Edge / handling features
    reeds: int = 96
    reed_depth_mm: float = 0.18
    reed_transition_mm: float = 0.55
    rear_socket: bool = True
    rear_socket_diameter_mm: float = 5.0
    rear_socket_depth_mm: float = 1.4

    # Image interpretation
    process_px: int = 2048
    black_threshold: int = 175
    line_strength: int = 1
    blur_px: float = 1.0
    guide_guard_mm: float = 0.65
    outer_margin_mm: float = 0.75
    mirror: bool = False

    # Mesh quality
    radial_steps: int = 192
    angular_steps: int = 768

    def validate(self) -> None:
        if not (35.0 <= self.diameter_mm <= 60.0):
            raise ValueError("Coin diameter must be between 35 and 60 mm.")
        if not (2.5 <= self.body_thickness_mm <= 8.0):
            raise ValueError("Body thickness must be between 2.5 and 8 mm.")
        if not (0.2 <= self.relief_mm <= 1.5):
            raise ValueError("Relief must be between 0.2 and 1.5 mm.")
        if self.relief_mm >= self.body_thickness_mm - 0.8:
            raise ValueError("Relief is too deep for the selected body thickness.")
        if not (0.55 <= self.inner_zone_ratio <= 0.86):
            raise ValueError("Inner-zone ratio is outside the safe range.")
        if self.reeds < 0 or self.reeds > 180:
            raise ValueError("Reed count must be between 0 and 180.")
        if self.reed_depth_mm < 0 or self.reed_depth_mm > 0.5:
            raise ValueError("Reed depth must be between 0 and 0.5 mm.")
        if self.rear_socket:
            if not (2.0 <= self.rear_socket_diameter_mm <= 10.0):
                raise ValueError("Rear socket diameter must be between 2 and 10 mm.")
            if not (0.4 <= self.rear_socket_depth_mm <= self.body_thickness_mm - 1.2):
                raise ValueError("Rear socket depth leaves too little material above it.")
        if self.radial_steps < 48 or self.angular_steps < 192:
            raise ValueError("Mesh resolution is too low.")
        if self.angular_steps % max(1, self.reeds) != 0 and self.reeds > 0:
            # Not fatal, but keeping an integer number of angular samples per reed gives cleaner sides.
            pass


@dataclass
class GuideGeometry:
    """Affine image geometry of the printed guide pair.

    A photographed circle is usually a slight ellipse.  Storing the outer
    guide as an ellipse lets us rectify mild camera tilt instead of forcing a
    circle onto the photo.  The inner guide uses the same transform at the
    fixed template ratio.
    """
    cx: float
    cy: float
    outer_a: float
    outer_b: float
    angle_rad: float
    inner_ratio: float = INNER_ZONE_RATIO

    @property
    def outer_r(self) -> float:
        # Compatibility / useful scalar scale.
        return math.sqrt(self.outer_a * self.outer_b)

    @property
    def inner_r(self) -> float:
        return self.outer_r * self.inner_ratio

    def image_to_normalised(self, xx: np.ndarray, yy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Map image pixels to unit-circle coordinates of the outer guide."""
        c, s = math.cos(self.angle_rad), math.sin(self.angle_rad)
        dx = xx - self.cx
        dy = yy - self.cy
        # inverse rotation
        xr = c * dx + s * dy
        yr = -s * dx + c * dy
        return xr / self.outer_a, yr / self.outer_b

    def normalised_to_image(self, u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Map unit-circle coordinates to image pixels."""
        c, s = math.cos(self.angle_rad), math.sin(self.angle_rad)
        xr = self.outer_a * u
        yr = self.outer_b * v
        return self.cx + c * xr - s * yr, self.cy + s * xr + c * yr


@dataclass
class PreparedArtwork:
    ink: np.ndarray
    guides: GuideGeometry
    preview_png: bytes


def _load_and_resize(image_bytes: bytes, max_px: int) -> Image.Image:
    img = Image.open(BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    scale = min(1.0, float(max_px) / max(w, h))
    if scale < 1.0:
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    return img


def _ellipse_edge_score(distance_to_edge: np.ndarray, cx: float, cy: float,
                        a: float, b: float, angle_rad: float) -> float:
    """Continuity score for one candidate ellipse using grayscale edges only."""
    if a <= 10 or b <= 10:
        return -1.0
    h, w = distance_to_edge.shape
    ca, sa = _GUIDE_CA, _GUIDE_SA
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    xs = np.rint(cx + c * (a * ca) - s * (b * sa)).astype(np.int32)
    ys = np.rint(cy + s * (a * ca) + c * (b * sa)).astype(np.int32)
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if ok.mean() < 0.93:
        return -1.0

    d = distance_to_edge[ys[ok], xs[ok]]
    # At the 700px search scale, this allows line thickness / blur but is still
    # tight enough not to reward arbitrary artwork nearby.
    band = 2.2
    near = d <= band
    coverage = float(np.mean(near))
    closeness = float(np.mean(np.exp(-(d * d) / (2.0 * band * band))))

    # A printed guide is present around the whole circumference.  Artwork may
    # accidentally make a circle-like arc, but rarely in every angular sector.
    usable = (len(near) // 18) * 18
    if usable >= 18:
        sector_scores = near[:usable].reshape(18, usable // 18).mean(axis=1)
        sector_floor = float(np.percentile(sector_scores, 25))
    else:
        sector_floor = 0.0
    return 0.50 * coverage + 0.30 * closeness + 0.20 * sector_floor


def _paired_ellipse_score(distance_to_edge: np.ndarray, cx: float, cy: float,
                          a: float, b: float, angle_rad: float) -> float:
    """Score the known pair of guides with one shared affine transform."""
    so = _ellipse_edge_score(distance_to_edge, cx, cy, a, b, angle_rad)
    si = _ellipse_edge_score(
        distance_to_edge, cx, cy,
        a * INNER_ZONE_RATIO, b * INNER_ZONE_RATIO, angle_rad,
    )
    if so < 0 or si < 0:
        return -1.0
    # Strongly penalise a candidate where only one of the two guides fits.
    return so + si + 0.90 * min(so, si)


def _refine_ellipse(distance_to_edge: np.ndarray, initial: Tuple[float, float, float, float, float]):
    """Deterministic coordinate descent around the best global circle match."""
    cx, cy, a, b, ang = initial
    best = (_paired_ellipse_score(distance_to_edge, cx, cy, a, b, ang), cx, cy, a, b, ang)

    # First permit mild affine distortion from camera tilt.  The limits are
    # intentionally conservative: this is registration, not free-form fitting.
    for xy_step, r_step, angle_step in (
        (5.0, 5.0, math.radians(2.0)),
        (2.5, 2.5, math.radians(1.0)),
        (1.0, 1.0, math.radians(0.4)),
    ):
        improved = True
        rounds = 0
        while improved and rounds < 8:
            improved = False
            rounds += 1
            base = best
            candidates = []
            # One-coordinate-at-a-time moves keep the search quick and stable.
            for idx, step in ((1, xy_step), (2, xy_step), (3, r_step), (4, r_step), (5, angle_step)):
                for sign in (-1.0, 1.0):
                    vals = list(base[1:])
                    vals[idx - 1] += sign * step
                    ccx, ccy, aa, bb, theta = vals
                    mean_r = 0.5 * (aa + bb)
                    if mean_r <= 20:
                        continue
                    aspect = aa / bb if bb else 99.0
                    if not (0.86 <= aspect <= 1.16):
                        continue
                    score = _paired_ellipse_score(distance_to_edge, ccx, ccy, aa, bb, theta)
                    candidates.append((score, ccx, ccy, aa, bb, theta))
            if candidates:
                cand = max(candidates, key=lambda x: x[0])
                if cand[0] > best[0] + 1e-5:
                    best = cand
                    improved = True
    return best


def _detect_guides(img: Image.Image) -> GuideGeometry:
    """v4.6: global shape registration, with no colour assumptions.

    We do *not* ask Hough to guess a circle.  Instead we search the plausible
    centre/radius space for the known TWO-ring pattern, then refine it as a
    shared ellipse pair.  This is slower than Hough but far harder to fool and
    is still quick at a 700px working scale.
    """
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    gray0 = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    h0, w0 = gray0.shape

    scale = min(1.0, 700.0 / max(h0, w0))
    if scale < 1.0:
        gray = cv2.resize(gray0, (max(1, round(w0 * scale)), max(1, round(h0 * scale))), interpolation=cv2.INTER_AREA)
    else:
        gray = gray0.copy()

    # Local contrast makes the faint printed guides visible under uneven light.
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    norm = clahe.apply(gray)
    blur = cv2.GaussianBlur(norm, (5, 5), 1.15)
    edges = cv2.Canny(blur, 34, 105)
    distance_to_edge = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)

    hs, ws = gray.shape
    md = min(hs, ws)

    # Global coarse search.  The outer guide normally occupies most of the
    # photograph, but we allow generous margins and off-centre framing.
    best = (-1.0, 0.0, 0.0, 0.0)
    x_values = np.arange(ws * 0.28, ws * 0.72 + 0.1, 9.0)
    y_values = np.arange(hs * 0.28, hs * 0.72 + 0.1, 9.0)
    r_values = np.arange(md * 0.34, md * 0.485 + 0.1, 4.5)
    for cy in y_values:
        for cx in x_values:
            for r in r_values:
                score = _paired_ellipse_score(distance_to_edge, cx, cy, r, r, 0.0)
                if score > best[0]:
                    best = (score, cx, cy, r)

    if best[0] < 0:
        raise ValueError("I could not locate the two printed guide rings. Keep the whole pair visible in the photograph.")

    # Fine circular search around the global maximum before allowing ellipse
    # refinement.  This prevents a local artwork arc from dragging the fit.
    score0, cx0, cy0, r0 = best
    fine = best
    for cy in np.arange(cy0 - 12, cy0 + 12.1, 2.0):
        for cx in np.arange(cx0 - 12, cx0 + 12.1, 2.0):
            for r in np.arange(r0 - 12, r0 + 12.1, 2.0):
                score = _paired_ellipse_score(distance_to_edge, cx, cy, r, r, 0.0)
                if score > fine[0]:
                    fine = (score, cx, cy, r)

    _, cx1, cy1, r1 = fine
    refined = _refine_ellipse(distance_to_edge, (cx1, cy1, r1, r1, 0.0))
    score, cx, cy, a, b, angle = refined

    # Refuse genuinely weak registrations instead of silently inventing one.
    if score < 1.18:
        raise ValueError(
            "The two guide rings are not clear enough to register safely. Keep both complete rings in frame and photograph the sheet more square-on."
        )

    inv = 1.0 / scale
    return GuideGeometry(
        cx=float(cx * inv),
        cy=float(cy * inv),
        outer_a=float(a * inv),
        outer_b=float(b * inv),
        angle_rad=float(angle),
    )


def _remove_tiny_components(binary: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 1:
        return binary
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    out = np.zeros_like(binary, dtype=np.uint8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 1
    return out


def _prepare_artwork(image_bytes: bytes, settings: CoinSettings) -> PreparedArtwork:
    settings.validate()
    img = _load_and_resize(image_bytes, settings.process_px)
    if settings.mirror:
        img = ImageOps.mirror(img)

    guides = _detect_guides(img)
    arr = np.asarray(img, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # ---- Illumination-normalised artwork extraction (v4.6) ----
    # A global threshold fails when one side of the phone photo is in shadow.
    # Estimate the local paper brightness and detect strokes by how much darker
    # they are than their immediate surroundings.
    sigma = max(12.0, guides.outer_r * 0.035)
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.0)
    background = cv2.GaussianBlur(smooth, (0, 0), sigma)
    darkness = background.astype(np.float32) - smooth.astype(np.float32)
    darkness = np.clip(darkness, 0, 255)

    # Auto threshold from local contrast, with safe bounds.  The old
    # black_threshold slider still nudges sensitivity: larger = more sensitive.
    probe = np.clip(darkness, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(probe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    base_thr = float(np.clip(otsu * 0.78, 9.0, 24.0))
    sensitivity_shift = (175.0 - float(settings.black_threshold)) * 0.08
    local_thr = float(np.clip(base_thr + sensitivity_shift, 7.0, 30.0))
    ink = (darkness >= local_thr).astype(np.uint8)

    # Suppress isolated paper texture / JPEG specks while retaining handwriting.
    min_area = max(3, int(round((guides.outer_r / 500.0) ** 2 * 4)))
    ink = _remove_tiny_components(ink, min_area=min_area)

    ink_img = Image.fromarray((ink * 255).astype(np.uint8), mode="L")
    if settings.line_strength > 0:
        k = 1 + 2 * int(settings.line_strength)
        ink_img = ink_img.filter(ImageFilter.MaxFilter(k))
    if settings.blur_px > 0:
        ink_img = ink_img.filter(ImageFilter.GaussianBlur(float(settings.blur_px)))
    ink_f = np.asarray(ink_img).astype(np.float32) / 255.0

    h, w = ink_f.shape
    yy, xx = np.mgrid[0:h, 0:w]
    u, v = guides.image_to_normalised(xx.astype(np.float32), yy.astype(np.float32))
    rho = np.sqrt(u * u + v * v)

    R = settings.diameter_mm * 0.5
    guard_norm = settings.guide_guard_mm / R
    outer_margin_norm = settings.outer_margin_mm / R

    # Masks are applied AFTER line strengthening so border strokes cannot bleed
    # across the inner guide.  Using normalised ellipse coordinates also
    # rectifies mild camera tilt.
    center_allowed = rho <= (settings.inner_zone_ratio - guard_norm)
    outer_allowed = (rho >= (settings.inner_zone_ratio + guard_norm)) & (rho <= (1.0 - outer_margin_norm))
    ink_f *= (center_allowed | outer_allowed).astype(np.float32)

    # Diagnostic preview.
    preview = img.copy().convert("RGBA")
    overlay = Image.new("RGBA", preview.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    ang = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=True)
    for ratio in (1.0, settings.inner_zone_ratio):
        uu = ratio * np.cos(ang)
        vv = ratio * np.sin(ang)
        px, py = guides.normalised_to_image(uu, vv)
        pts = [(float(x), float(y)) for x, y in zip(px, py)]
        od.line(pts, fill=(0, 185, 255, 230), width=max(2, int(round(guides.outer_r / 260))))

    alpha = (np.clip(ink_f, 0, 1) * 110).astype(np.uint8)
    tint = np.zeros((h, w, 4), dtype=np.uint8)
    tint[..., 0] = 235
    tint[..., 1] = 50
    tint[..., 2] = 50
    tint[..., 3] = alpha
    overlay = Image.alpha_composite(overlay, Image.fromarray(tint, mode="RGBA"))
    preview = Image.alpha_composite(preview, overlay).convert("RGB")
    out = BytesIO()
    preview.save(out, format="PNG", optimize=True)

    return PreparedArtwork(ink=ink_f, guides=guides, preview_png=out.getvalue())

def _bilinear_sample(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = x - x0
    wy = y - y0
    return (
        img[y0, x0] * (1 - wx) * (1 - wy)
        + img[y0, x1] * wx * (1 - wy)
        + img[y1, x0] * (1 - wx) * wy
        + img[y1, x1] * wx * wy
    )


def _reeded_radius(theta: np.ndarray, R: float, settings: CoinSettings) -> np.ndarray:
    if settings.reeds <= 0 or settings.reed_depth_mm <= 0:
        return np.full_like(theta, R, dtype=np.float64)
    # Grooves cut inward from the nominal diameter. The peak remains at R, so overall diameter
    # stays exactly what the user selected.
    wave = 0.5 * (1.0 + np.cos(settings.reeds * theta))
    return R - settings.reed_depth_mm * wave


def _normal(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    n = np.cross(b - a, c - a)
    mag = float(np.linalg.norm(n))
    if mag > 1e-12:
        n /= mag
    return n.astype(np.float32)


def _binary_stl(vertices: np.ndarray, faces: np.ndarray, name: str = "CoinSTL") -> bytes:
    header = (name[:80]).encode("ascii", errors="replace").ljust(80, b" ")
    out = bytearray(header)
    out.extend(struct.pack("<I", len(faces)))
    for f in faces:
        a, b, c = vertices[f[0]], vertices[f[1]], vertices[f[2]]
        n = _normal(a, b, c)
        out.extend(struct.pack("<12fH", n[0], n[1], n[2],
                               a[0], a[1], a[2],
                               b[0], b[1], b[2],
                               c[0], c[1], c[2], 0))
    return bytes(out)


def build_coin_stl(image_bytes: bytes, settings: CoinSettings | None = None) -> Tuple[bytes, bytes]:
    """Return (binary STL bytes, check-image PNG bytes)."""
    if settings is None:
        settings = CoinSettings()
    settings.validate()
    prepared = _prepare_artwork(image_bytes, settings)

    ink = prepared.ink
    g = prepared.guides
    R = settings.diameter_mm * 0.5
    inner_R = R * settings.inner_zone_ratio
    nr = int(settings.radial_steps)
    nt = int(settings.angular_steps)

    theta = np.linspace(0.0, 2.0 * np.pi, nt, endpoint=False)
    edge_r = _reeded_radius(theta, R, settings)

    vertices = []
    faces = []

    # ---- Top face ----
    top_center = len(vertices)
    center_ink = float(_bilinear_sample(ink, np.array([g.cx]), np.array([g.cy]))[0])
    vertices.append([0.0, 0.0, settings.body_thickness_mm + settings.relief_mm * center_ink])

    top_rings = []
    for j in range(1, nr + 1):
        nominal_r = R * j / nr
        if settings.reeds > 0 and settings.reed_transition_mm > 0:
            t = np.clip((nominal_r - (R - settings.reed_transition_mm)) / settings.reed_transition_mm, 0.0, 1.0)
            ring_r = nominal_r + (edge_r - R) * t
        else:
            ring_r = np.full(nt, nominal_r)

        x = ring_r * np.cos(theta)
        y = ring_r * np.sin(theta)
        # Map the physical circular coin into the photographed guide ellipse.
        # This rectifies mild camera tilt instead of assuming the photo is perfectly square-on.
        sx, sy = g.normalised_to_image(x / R, -y / R)
        art = _bilinear_sample(ink, sx, sy)
        phys_r = np.sqrt(x * x + y * y)
        sign = np.where(phys_r <= inner_R, 1.0, -1.0)
        z = settings.body_thickness_mm + sign * settings.relief_mm * art

        ring = []
        for i in range(nt):
            ring.append(len(vertices))
            vertices.append([float(x[i]), float(y[i]), float(z[i])])
        top_rings.append(ring)

    first = top_rings[0]
    for i in range(nt):
        faces.append([top_center, first[i], first[(i + 1) % nt]])
    for j in range(nr - 1):
        lo = top_rings[j]
        hi = top_rings[j + 1]
        for i in range(nt):
            ip = (i + 1) % nt
            faces.append([lo[i], hi[i], hi[ip]])
            faces.append([lo[i], hi[ip], lo[ip]])

    top_edge = top_rings[-1]

    # ---- Bottom and rear socket ----
    bottom_edge = []
    for i in range(nt):
        bottom_edge.append(len(vertices))
        vertices.append([float(edge_r[i] * math.cos(theta[i])), float(edge_r[i] * math.sin(theta[i])), 0.0])

    # Outer side wall (outward orientation)
    for i in range(nt):
        ip = (i + 1) % nt
        faces.append([bottom_edge[i], bottom_edge[ip], top_edge[ip]])
        faces.append([bottom_edge[i], top_edge[ip], top_edge[i]])

    if settings.rear_socket:
        sr = settings.rear_socket_diameter_mm * 0.5
        sd = settings.rear_socket_depth_mm
        if sr >= R - 1.0:
            raise ValueError("Rear socket is too wide for this coin diameter.")

        outer_inner = []  # inner edge of flat annulus, z=0
        floor_ring = []   # same radius, socket floor z=depth
        for i in range(nt):
            c, s = math.cos(theta[i]), math.sin(theta[i])
            outer_inner.append(len(vertices))
            vertices.append([sr * c, sr * s, 0.0])
            floor_ring.append(len(vertices))
            vertices.append([sr * c, sr * s, sd])

        # Flat bottom annulus, normal downward.
        for i in range(nt):
            ip = (i + 1) % nt
            faces.append([outer_inner[i], bottom_edge[ip], bottom_edge[i]])
            faces.append([outer_inner[i], outer_inner[ip], bottom_edge[ip]])

        # Vertical wall inside the socket; normal points toward the socket cavity.
        for i in range(nt):
            ip = (i + 1) % nt
            faces.append([outer_inner[i], floor_ring[ip], outer_inner[ip]])
            faces.append([outer_inner[i], floor_ring[i], floor_ring[ip]])

        floor_center = len(vertices)
        vertices.append([0.0, 0.0, sd])
        # Floor is an external surface facing downward into the recess.
        for i in range(nt):
            ip = (i + 1) % nt
            faces.append([floor_center, floor_ring[ip], floor_ring[i]])
    else:
        bottom_center = len(vertices)
        vertices.append([0.0, 0.0, 0.0])
        for i in range(nt):
            ip = (i + 1) % nt
            faces.append([bottom_center, bottom_edge[ip], bottom_edge[i]])

    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    stl = _binary_stl(v, f, name=f"Coin_{settings.diameter_mm:.1f}x{settings.body_thickness_mm:.1f}")
    return stl, prepared.preview_png


def settings_summary(settings: CoinSettings) -> str:
    inner = settings.diameter_mm * settings.inner_zone_ratio
    lines = [
        f"Coin diameter: {settings.diameter_mm:.2f} mm",
        f"Body thickness: {settings.body_thickness_mm:.2f} mm",
        f"Inner design zone: {inner:.2f} mm (scaled from original 35/48 proportion)",
        f"Artwork relief/recess: +/- {settings.relief_mm:.2f} mm",
        f"Edge reeding: {settings.reeds} grooves, {settings.reed_depth_mm:.2f} mm depth",
        f"Rear extraction socket: {'ON' if settings.rear_socket else 'OFF'}",
    ]
    if settings.rear_socket:
        lines.append(f"Socket: {settings.rear_socket_diameter_mm:.2f} mm diameter x {settings.rear_socket_depth_mm:.2f} mm deep")
    lines += [
        f"Mesh: {settings.radial_steps} radial x {settings.angular_steps} angular steps",
        f"Source processing: up to {settings.process_px}px",
        f"Mirroring: {'ON' if settings.mirror else 'OFF'}",
        "Centre artwork: raised on PLA / raised on final direct-sand casting",
        "Outer-band artwork: recessed on PLA / recessed on final direct-sand casting",
    ]
    return "\n".join(lines)
