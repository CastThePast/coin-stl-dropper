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
    cx: float
    cy: float
    inner_r: float
    outer_r: float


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


def _ring_edge_score(distance_to_edge: np.ndarray, cx: float, cy: float, radius: float) -> float:
    """Score how continuously a candidate circle follows image edges.

    This deliberately uses grayscale edge geometry only.  It does not inspect
    hue, saturation, or any other colour information.  A true printed guide
    should produce edge support around most of its circumference; ordinary
    artwork tends to produce only short arcs.
    """
    h, w = distance_to_edge.shape
    ang = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    xs = np.rint(cx + radius * np.cos(ang)).astype(np.int32)
    ys = np.rint(cy + radius * np.sin(ang)).astype(np.int32)
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if ok.mean() < 0.90:
        return -1.0

    d = distance_to_edge[ys[ok], xs[ok]]
    # 2.6 px on the downscaled working image is tolerant of antialiasing,
    # camera blur and the double edge of a printed line.
    band = 2.6
    coverage = float(np.mean(d <= band))
    closeness = float(np.mean(np.exp(-(d * d) / (2.0 * band * band))))
    return 0.62 * coverage + 0.38 * closeness


def _paired_guide_score(distance_to_edge: np.ndarray, cx: float, cy: float, outer_r: float) -> float:
    """Score the *known* pair of concentric template circles.

    The inner guide is never detected independently.  Its radius is forced to
    the template's exact 35/48 ratio and its centre is forced to match the
    outer guide.  This is the key v4.5 change: unrelated circles/arcs cannot be
    combined into a false guide pair.
    """
    if outer_r <= 0:
        return -1.0
    s_outer = _ring_edge_score(distance_to_edge, cx, cy, outer_r)
    s_inner = _ring_edge_score(distance_to_edge, cx, cy, outer_r * INNER_ZONE_RATIO)
    if s_outer < 0 or s_inner < 0:
        return -1.0
    # Reward both total support and, especially, the weaker of the two rings.
    # A single excellent circle plus a poor second circle should lose.
    return s_outer + s_inner + 0.75 * min(s_outer, s_inner)


def _refine_circle(distance_to_edge: np.ndarray, cx: float, cy: float, radius: float) -> Tuple[float, float, float, float]:
    """Small deterministic local search around a Hough proposal."""
    best = (_paired_guide_score(distance_to_edge, cx, cy, radius), cx, cy, radius)
    for step in (8.0, 4.0, 2.0, 1.0):
        improved = True
        while improved:
            improved = False
            base = best
            for dx in (-step, 0.0, step):
                for dy in (-step, 0.0, step):
                    for dr in (-step, 0.0, step):
                        if dx == dy == dr == 0.0:
                            continue
                        cand_r = base[3] + dr
                        if cand_r <= 10:
                            continue
                        score = _paired_guide_score(distance_to_edge, base[1] + dx, base[2] + dy, cand_r)
                        if score > best[0] + 1e-6:
                            best = (score, base[1] + dx, base[2] + dy, cand_r)
                            improved = True
            # Prevent pathological wandering on noisy images.
            if math.hypot(best[1] - cx, best[2] - cy) > max(30.0, radius * 0.08):
                best = base
                break
    return best


def _detect_guides(img: Image.Image) -> GuideGeometry:
    """Detect the template guides from shape alone (v4.5).

    Pipeline:
      1. grayscale + local contrast normalization;
      2. Canny edge map;
      3. Hough proposals for a large outer circle;
      4. score each proposal against TWO concentric circles at the fixed 35/48
         radius ratio;
      5. locally refine the best proposal.

    No colour threshold is used anywhere in guide detection.
    """
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    gray0 = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    h0, w0 = gray0.shape
    scale = min(1.0, 1000.0 / max(h0, w0))
    if scale < 1.0:
        gray = cv2.resize(gray0, (max(1, round(w0 * scale)), max(1, round(h0 * scale))), interpolation=cv2.INTER_AREA)
    else:
        gray = gray0.copy()

    # CLAHE pulls faint printed guides out of uneven phone-photo lighting while
    # staying completely colour agnostic.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    norm = clahe.apply(gray)
    blur = cv2.GaussianBlur(norm, (5, 5), 1.25)
    edges = cv2.Canny(blur, 38, 112)

    # Distance from every pixel to the nearest edge.  This lets the scoring
    # tolerate a few pixels of camera blur / Hough imprecision.
    distance_to_edge = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    hs, ws = gray.shape
    md = min(hs, ws)

    proposals = []
    # We only ask Hough for plausible OUTER guides.  The inner guide is inferred
    # from the exact template ratio and then checked by the paired score.
    for p2 in (72, 60, 50, 42, 34):
        circles = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=1.20,
            minDist=max(24, int(md * 0.055)),
            param1=105,
            param2=p2,
            minRadius=max(30, int(md * 0.285)),
            maxRadius=max(40, int(md * 0.495)),
        )
        if circles is None:
            continue
        for c in circles[0][:120]:
            proposals.append((float(c[0]), float(c[1]), float(c[2])))
        if len(proposals) >= 20:
            break

    # Geometry-only fallbacks in case Hough is unusually conservative.  These
    # are merely starting proposals; the fixed two-ring score decides whether
    # they are credible.
    if len(proposals) < 8:
        cx0, cy0 = ws * 0.5, hs * 0.5
        for frac in (0.34, 0.38, 0.42, 0.46, 0.485):
            r = md * frac
            for dx in (-0.06 * ws, 0.0, 0.06 * ws):
                for dy in (-0.06 * hs, 0.0, 0.06 * hs):
                    proposals.append((cx0 + dx, cy0 + dy, r))

    if not proposals:
        raise ValueError(
            "Guide circles were not found. Include the whole pair of printed circles and photograph the sheet reasonably square-on."
        )

    # Remove near-duplicate proposals cheaply, then score the known concentric
    # pair.  A false artwork arc can score one circle, but not both at the exact
    # template ratio over most of 360 degrees.
    uniq = []
    for cx, cy, r in proposals:
        if r < md * 0.28:
            continue
        if any(abs(cx-u[0]) < 7 and abs(cy-u[1]) < 7 and abs(r-u[2]) < 7 for u in uniq):
            continue
        uniq.append((cx, cy, r))

    ranked = []
    for cx, cy, r in uniq:
        score = _paired_guide_score(distance_to_edge, cx, cy, r)
        if score >= 0:
            ranked.append((score, cx, cy, r))
    ranked.sort(reverse=True, key=lambda x: x[0])

    if not ranked:
        raise ValueError(
            "I could not find the two concentric guide circles. Keep both complete circles in frame and try a straighter photo."
        )

    # Refine only the strongest few proposals; this is fast enough for batches
    # and avoids a noisy Hough candidate winning by accident.
    best = (-1.0, 0.0, 0.0, 0.0)
    for score, cx, cy, r in ranked[:6]:
        cand = _refine_circle(distance_to_edge, cx, cy, r)
        if cand[0] > best[0]:
            best = cand

    score, cx, cy, outer_r = best
    # On clean photos a true pair is normally much higher than this.  Refusing a
    # dubious photo is safer than silently shifting a pupil's design.
    if score < 1.05:
        raise ValueError(
            "The guide-circle geometry is ambiguous. Please photograph the whole template more square-on; the app has refused to guess rather than shift the design."
        )

    inv = 1.0 / scale
    outer_full = float(outer_r * inv)
    return GuideGeometry(
        cx=float(cx * inv),
        cy=float(cy * inv),
        inner_r=float(outer_full * INNER_ZONE_RATIO),
        outer_r=outer_full,
    )

def _prepare_artwork(image_bytes: bytes, settings: CoinSettings) -> PreparedArtwork:
    settings.validate()
    img = _load_and_resize(image_bytes, settings.process_px)
    if settings.mirror:
        img = ImageOps.mirror(img)

    guides = _detect_guides(img)
    arr = np.asarray(img).astype(np.float32)

    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    # Artwork extraction is also colour-agnostic.  Printed guide lines are
    # removed geometrically by the protected bands around the known circles.
    ink = (gray < settings.black_threshold).astype(np.uint8) * 255
    ink_img = Image.fromarray(ink, mode="L")

    # Strengthen thin pencil/marker strokes slightly, but keep it intentionally modest.
    if settings.line_strength > 0:
        k = 1 + 2 * int(settings.line_strength)
        ink_img = ink_img.filter(ImageFilter.MaxFilter(k))
    if settings.blur_px > 0:
        ink_img = ink_img.filter(ImageFilter.GaussianBlur(float(settings.blur_px)))

    ink_f = np.asarray(ink_img).astype(np.float32) / 255.0

    h, w = ink_f.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.sqrt((xx - guides.cx) ** 2 + (yy - guides.cy) ** 2)

    physical_r = settings.diameter_mm * 0.5
    px_per_mm = guides.outer_r / physical_r
    guard_px = settings.guide_guard_mm * px_per_mm
    outer_margin_px = settings.outer_margin_mm * px_per_mm

    # IMPORTANT: masks are applied after line strengthening, so thickened border artwork can never
    # bleed across the inner guide into the central field (the v4.1 border-creep fix).
    center_allowed = rr <= (guides.inner_r - guard_px)
    outer_allowed = (rr >= (guides.inner_r + guard_px)) & (rr <= (guides.outer_r - outer_margin_px))
    allowed = center_allowed | outer_allowed
    ink_f *= allowed.astype(np.float32)

    # Check image: original plus detected guide circles and a semi-transparent artwork mask.
    preview = img.copy().convert("RGBA")
    overlay = Image.new("RGBA", preview.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for rad, colour in ((guides.outer_r, (0, 120, 255, 210)), (guides.inner_r, (0, 120, 255, 210))):
        od.ellipse(
            (guides.cx - rad, guides.cy - rad, guides.cx + rad, guides.cy + rad),
            outline=colour,
            width=max(2, int(round(guides.outer_r / 250))),
        )
    alpha = (np.clip(ink_f, 0, 1) * 115).astype(np.uint8)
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
        # Map physical coordinates back into the photographed outer guide circle.
        sx = g.cx + (x / R) * g.outer_r
        sy = g.cy - (y / R) * g.outer_r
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
