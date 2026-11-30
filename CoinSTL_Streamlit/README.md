# Coin STL Dropper — 44 × 4 prototype

This is the Streamlit version of the Cast the Past / Coin STL Dropper, revised for the next physical casting test.

## Prototype defaults

- Finished master diameter: **44.0 mm**
- Body thickness: **4.0 mm**
- Inner design zone: **32.08 mm** (automatically scaled from the original 35/48 proportion)
- Face relief/recess: **±0.8 mm**
- Edge: **96 reeds**, 0.18 mm inward depth
- Rear extraction socket: **5 mm diameter × 1.4 mm deep**
- Mirroring: **off** for the direct-sand workflow
- Centre artwork: raised
- Outer-band artwork: recessed

The Advanced settings expose diameter (40–50 mm) and body thickness (3–5 mm), so 42 × 4, 44 × 4 and 44 × 4.5 can be tested without changing code.

## Border-creep fix

The app detects the **blue printed guide circles first**. After thin black lines are strengthened, it applies a protected no-bleed band around the inner guide. That means outer-band marks cannot be enlarged into the centre zone.

## GitHub / Streamlit

Upload the contents of this folder to the existing repository, replacing the corresponding files. Keep the hidden `.streamlit/config.toml` file.

Streamlit entry point: `streamlit_app.py`

## Template

Use `coin_template_A4.pdf` for ordinary printing at **Actual size / 100%**. The SVG is also included because the app offers it as a download.

Photograph or scan the whole pair of blue circles. Draw in black. The blue guides are ignored by the STL engine.
