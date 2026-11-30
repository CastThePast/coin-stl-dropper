from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
import struct
from typing import Tuple

import numpy as np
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


def _blue_mask(arr: np.ndarray) -> np.ndarray:
    a = arr.astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    # Tuned for the saturated blue template guides but tolerant of phone-camera exposure.
    return (
        (b > 105)
        & ((b - r) > 32)
        & ((b - g) > 8)
        & (b > (r * 1.10))
    )


def _two_radial_peaks(distances: np.ndarray) -> Tuple[float, float]:
    if distances.size < 300:
        raise ValueError("Not enough blue guide pixels were detected. Use the supplied template and photograph the whole pair of blue circles.")

    max_r = max(10.0, float(np.percentile(distances, 99.8)))
    bin_w = 1.5
    bins = max(32, int(max_r / bin_w) + 2)
    hist, edges = np.histogram(distances, bins=bins, range=(0, bins * bin_w))
    kernel = np.array([1, 2, 3, 4, 3, 2, 1], dtype=np.float64)
    smooth = np.convolve(hist.astype(np.float64), kernel / kernel.sum(), mode="same")

    candidates = np.argsort(smooth)[::-1]
    chosen = []
    min_sep_bins = max(8, int(0.12 * bins))
    for idx in candidates:
        if edges[idx] < max_r * 0.35:
            continue
        if all(abs(int(idx) - int(c)) >= min_sep_bins for c in chosen):
            chosen.append(int(idx))
        if len(chosen) == 2:
            break

    if len(chosen) != 2:
        raise ValueError("I could not separate the two blue guide circles. Try a straighter photo with the whole template visible.")

    radii = sorted([(edges[i] + edges[i + 1]) * 0.5 for i in chosen])
    inner_r, outer_r = radii
    ratio = inner_r / outer_r
    if not (0.55 <= ratio <= 0.88):
        raise ValueError(f"The detected guide circles do not look concentric enough (ratio {ratio:.2f}). Retake the photo more square-on.")
    return inner_r, outer_r


def _detect_guides(img: Image.Image) -> GuideGeometry:
    arr = np.asarray(img)
    blue = _blue_mask(arr)
    ys, xs = np.nonzero(blue)
    if len(xs) < 300:
        raise ValueError("Blue guide circles were not found. Use the supplied A4 template and draw in black ink/marker.")

    # Two complete concentric circles have the same centroid. Median is robust to small marks/noise.
    cx = float(np.median(xs))
    cy = float(np.median(ys))
    d = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    inner_r, outer_r = _two_radial_peaks(d)

    # Re-estimate centre from blue pixels near either detected ring; this rejects any stray blue pixels.
    near = (np.abs(d - inner_r) < 5.0) | (np.abs(d - outer_r) < 5.0)
    if near.sum() > 150:
        cx = float(np.mean(xs[near]))
        cy = float(np.mean(ys[near]))
        d2 = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
        inner_r, outer_r = _two_radial_peaks(d2)

    return GuideGeometry(cx=cx, cy=cy, inner_r=inner_r, outer_r=outer_r)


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
