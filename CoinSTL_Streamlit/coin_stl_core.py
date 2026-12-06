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


def _blue_excess(arr: np.ndarray) -> np.ndarray:
    """Return a blue-vs-red/green signal that survives dull phone-camera colour."""
    a = arr.astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return b - 0.5 * (r + g)


def _blue_mask(arr: np.ndarray) -> np.ndarray:
    # Printed blue often photographs as a very unsaturated blue-grey.  The old
    # fixed threshold required b-r > 32 and could therefore see only fragments
    # of the guide circles, shifting the detected centre.  Blue-excess is much
    # more tolerant while still rejecting black/grey artwork.
    a = arr.astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    excess2 = 2 * b - r - g
    return (b > 70) & (excess2 > 16) & ((b - r) > 6) & ((b - g) > 3)


def _ring_support(signal: np.ndarray, cx: float, cy: float, radius: float) -> float:
    """Mean blue-excess signal sampled around a candidate circle."""
    h, w = signal.shape
    ang = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    xs = np.rint(cx + radius * np.cos(ang)).astype(np.int32)
    ys = np.rint(cy + radius * np.sin(ang)).astype(np.int32)
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if ok.sum() < 180:
        return 0.0
    return float(np.mean(signal[ys[ok], xs[ok]]))


def _detect_guides_hough(img: Image.Image) -> GuideGeometry | None:
    """Detect the two printed guide circles by shape, not by saturated colour.

    We run Hough detection on a blue-excess image.  Black artwork therefore
    contributes almost nothing, while even washed-out printed blue still leaves
    a useful signal.  The known 35/48 radius ratio is used to select the correct
    concentric pair.
    """
    arr = np.asarray(img, dtype=np.uint8)
    excess = _blue_excess(arr)

    # Convert the subtle colour difference into a high-contrast 8-bit image.
    # Subtracting a low percentile makes the method tolerant of a cool/blue cast
    # across the whole photograph.
    baseline = float(np.percentile(excess, 60.0))
    hi = float(np.percentile(excess, 99.7))
    span = max(6.0, hi - baseline)
    signal = np.clip((excess - baseline) * (255.0 / span), 0.0, 255.0).astype(np.uint8)

    h0, w0 = signal.shape
    scale = min(1.0, 1000.0 / max(h0, w0))
    if scale < 1.0:
        small = cv2.resize(signal, (round(w0 * scale), round(h0 * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = signal

    small = cv2.GaussianBlur(small, (5, 5), 1.2)
    hs, ws = small.shape
    md = min(hs, ws)
    target_ratio = INNER_ZONE_RATIO
    best = None

    # A few progressively more permissive passes are more reliable than one
    # extremely permissive Hough call.
    for p2 in (42, 34, 28, 23):
        circles = cv2.HoughCircles(
            small, cv2.HOUGH_GRADIENT, dp=1.15,
            minDist=max(18, int(md * 0.055)),
            param1=70, param2=p2,
            minRadius=max(20, int(md * 0.16)),
            maxRadius=max(30, int(md * 0.49)),
        )
        if circles is None:
            continue
        c = circles[0].astype(np.float64)
        # Hough can return many near-duplicates.  Limit pair search to strongest
        # initial candidates to keep processing quick on Streamlit Cloud.
        c = c[:80]
        for i in range(len(c)):
            for j in range(i + 1, len(c)):
                a, b = c[i], c[j]
                inner, outer = (a, b) if a[2] < b[2] else (b, a)
                ratio = inner[2] / max(outer[2], 1e-6)
                if not (0.64 <= ratio <= 0.82):
                    continue
                dc = math.hypot(inner[0] - outer[0], inner[1] - outer[1])
                centre_frac = dc / max(outer[2], 1e-6)
                if centre_frac > 0.11:
                    continue

                # Prefer the expected ratio, genuinely concentric circles, and
                # circles with blue signal along their circumferences.
                support = _ring_support(small, inner[0], inner[1], inner[2]) + _ring_support(small, outer[0], outer[1], outer[2])
                score = 9.0 * abs(ratio - target_ratio) + 5.0 * centre_frac - 0.0022 * support
                if best is None or score < best[0]:
                    best = (score, inner.copy(), outer.copy())
        if best is not None and best[0] < 0.42:
            break

    if best is None:
        return None

    _, inner, outer = best
    # The two rings should share a centre; radius-weighted averaging slightly
    # favours the more accurately located outer guide.
    cx_s = (inner[0] * inner[2] + outer[0] * outer[2]) / (inner[2] + outer[2])
    cy_s = (inner[1] * inner[2] + outer[1] * outer[2]) / (inner[2] + outer[2])
    inv = 1.0 / scale
    return GuideGeometry(
        cx=float(cx_s * inv), cy=float(cy_s * inv),
        inner_r=float(inner[2] * inv), outer_r=float(outer[2] * inv),
    )


def _detect_guides_colour_fallback(img: Image.Image) -> GuideGeometry:
    """Fallback for unusually clean scans where colour segmentation is enough."""
    arr = np.asarray(img)
    blue = _blue_mask(arr)
    ys, xs = np.nonzero(blue)
    if len(xs) < 300:
        raise ValueError(
            "Guide circles were not found. Use the supplied template, include the whole outer circle, "
            "and photograph it reasonably square-on."
        )

    # Bounding-box centre is much safer than the old median/mean centroid: an
    # incomplete circle has a biased centroid, but its opposite extrema still
    # locate the centre well.  Robust percentiles reject isolated blue noise.
    x0, x1 = np.percentile(xs, [0.4, 99.6])
    y0, y1 = np.percentile(ys, [0.4, 99.6])
    cx = float((x0 + x1) * 0.5)
    cy = float((y0 + y1) * 0.5)
    outer_r = float(0.25 * ((x1 - x0) + (y1 - y0)))
    inner_r = outer_r * INNER_ZONE_RATIO
    if outer_r < 40:
        raise ValueError("The guide circles were detected too small. Photograph more of the template at a higher resolution.")
    return GuideGeometry(cx=cx, cy=cy, inner_r=inner_r, outer_r=outer_r)


def _detect_guides(img: Image.Image) -> GuideGeometry:
    guides = _detect_guides_hough(img)
    if guides is not None:
        ratio = guides.inner_r / guides.outer_r
        if 0.64 <= ratio <= 0.82:
            return guides
    return _detect_guides_colour_fallback(img)

def _prepare_artwork(image_bytes: bytes, settings: CoinSettings) -> PreparedArtwork:
    settings.validate()
    img = _load_and_resize(image_bytes, settings.process_px)
    if settings.mirror:
        img = ImageOps.mirror(img)

    guides = _detect_guides(img)
    arr = np.asarray(img).astype(np.float32)
    blue = _blue_mask(arr.astype(np.uint8))

    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    # Only dark, non-blue marks count as artwork. This removes the printed guide rings.
    ink = ((gray < settings.black_threshold) & (~blue)).astype(np.uint8) * 255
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
