from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re
import zipfile

import streamlit as st

from coin_stl_core import CoinSettings, INNER_ZONE_RATIO, build_coin_stl, settings_summary


APP_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Coin STL Dropper", page_icon="🪙", layout="centered")
st.title("🪙 Coin STL Dropper")
st.caption("Children's drawings → printable PLA masters → direct sand casting • Engine v4.6")

st.info(
    "Prototype default is **44 mm diameter × 4.0 mm body**. **v4.6 registers the two guide rings globally from shape only, rectifies mild camera tilt, and corrects uneven page lighting before reading the drawing.** "
    "The original 35/48 face-zone proportion is preserved automatically, giving an inner design zone of about **32.1 mm**."
)

col1, col2 = st.columns(2)
svg_path = APP_DIR / "coin_template_A4.svg"
pdf_path = APP_DIR / "coin_template_A4.pdf"
with col1:
    if svg_path.exists():
        st.download_button(
            "Download A4 drawing template (SVG)",
            data=svg_path.read_bytes(),
            file_name="coin_template_A4.svg",
            mime="image/svg+xml",
            use_container_width=True,
        )
with col2:
    if pdf_path.exists():
        st.download_button(
            "Download printable A4 template (PDF)",
            data=pdf_path.read_bytes(),
            file_name="coin_template_A4.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

st.subheader("Drop the class images here")
uploads = st.file_uploader(
    "Photograph/scan the supplied template. Use black pencil/pen/marker; keep both printed guide circles visible.",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)
numbered = st.checkbox("Use numbered filenames while processing", value=False)

with st.expander("Advanced print settings", expanded=False):
    st.markdown("**Coin geometry**")
    c1, c2 = st.columns(2)
    with c1:
        diameter = st.number_input("Diameter (mm)", min_value=40.0, max_value=50.0, value=44.0, step=0.5)
    with c2:
        thickness = st.number_input("Body thickness (mm)", min_value=3.0, max_value=5.0, value=4.0, step=0.25)

    st.caption(f"Inner design zone auto-scales to {diameter * INNER_ZONE_RATIO:.1f} mm (same 35/48 proportion as the original 48 mm coin).")
    relief = st.slider("Maximum face relief/recess (mm)", 0.4, 1.2, 0.8, 0.05)

    st.markdown("**Edge and extraction**")
    c3, c4 = st.columns(2)
    with c3:
        reeds = st.number_input("Edge reeds", min_value=0, max_value=160, value=96, step=8)
        reed_depth = st.number_input("Reed depth (mm)", min_value=0.0, max_value=0.40, value=0.18, step=0.02)
    with c4:
        rear_socket = st.checkbox("Rear extraction socket", value=True)
        socket_diameter = st.number_input("Socket diameter (mm)", 2.0, 8.0, 5.0, 0.5, disabled=not rear_socket)
        socket_depth = st.number_input("Socket depth (mm)", 0.5, 2.0, 1.4, 0.1, disabled=not rear_socket)

    st.markdown("**Image interpretation**")
    c5, c6 = st.columns(2)
    with c5:
        black_threshold = st.slider("Ink threshold", 120, 220, 175, 5)
        line_strength = st.slider("Thin-line strengthening", 0, 3, 1, 1)
    with c6:
        guide_guard = st.number_input("No-bleed guard at inner circle (mm)", 0.2, 1.5, 0.65, 0.05)
        mirror = st.checkbox("Mirror artwork", value=False, help="Direct-sand workflow normally leaves this OFF.")

    st.markdown("**STL quality**")
    quality = st.selectbox("Mesh quality", ["High (recommended)", "Standard", "Draft"], index=0)
    process_px = st.selectbox("Image processing resolution", [2048, 1536, 1024], index=0)

if quality == "High (recommended)":
    radial_steps, angular_steps = 192, 768
elif quality == "Standard":
    radial_steps, angular_steps = 144, 576
else:
    radial_steps, angular_steps = 96, 384

settings = CoinSettings(
    diameter_mm=float(diameter),
    body_thickness_mm=float(thickness),
    relief_mm=float(relief),
    inner_zone_ratio=INNER_ZONE_RATIO,
    reeds=int(reeds),
    reed_depth_mm=float(reed_depth),
    rear_socket=bool(rear_socket),
    rear_socket_diameter_mm=float(socket_diameter),
    rear_socket_depth_mm=float(socket_depth),
    process_px=int(process_px),
    black_threshold=int(black_threshold),
    line_strength=int(line_strength),
    guide_guard_mm=float(guide_guard),
    mirror=bool(mirror),
    radial_steps=radial_steps,
    angular_steps=angular_steps,
)


def safe_stem(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return stem[:80] or "drawing"


if st.button("MAKE STL FILES", type="primary", use_container_width=True, disabled=not uploads):
    try:
        settings.validate()
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    out = BytesIO()
    successes = 0
    checks = []
    errors = []
    progress = st.progress(0)

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("SETTINGS.txt", settings_summary(settings))
        total = len(uploads)
        for idx, uploaded in enumerate(uploads, start=1):
            name = f"drawing_{idx:03d}" if numbered else safe_stem(uploaded.name)
            try:
                stl, check_png = build_coin_stl(uploaded.getvalue(), settings)
                zf.writestr(f"{name}.stl", stl)
                zf.writestr(f"checks/{name}_check.png", check_png)
                checks.append((name, check_png))
                successes += 1
            except Exception as exc:
                errors.append(f"{uploaded.name}: {exc}")
            progress.progress(idx / total)

    st.success(f"Done — {successes}/{len(uploads)} STL files created successfully")
    if errors:
        st.warning("Some files could not be processed:\n\n" + "\n".join(f"- {e}" for e in errors))

    st.download_button(
        "DOWNLOAD ALL STLs + CHECK IMAGES (.ZIP)",
        data=out.getvalue(),
        file_name=f"coin_stls_{settings.diameter_mm:.0f}mm.zip",
        mime="application/zip",
        use_container_width=True,
    )

    if checks:
        with st.expander("Visual checks — make sure the guide circles were detected correctly"):
            st.caption("Cyan = registered guide rings. Red tint = locally corrected artwork that will affect the STL. The inner no-bleed band is deliberately kept clear.")
            for name, png in checks:
                st.image(png, caption=name, use_container_width=True)

st.divider()
st.caption(
    "Direct-sand prototype logic: centre artwork is raised; outer-band artwork is recessed. "
    "The two zones are separated after line strengthening so border marks cannot creep across the inner guide."
)
