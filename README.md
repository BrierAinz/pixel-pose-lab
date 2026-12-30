<picture>
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-dia.svg">
  <img src="assets/hero-noche.svg" width="100%" alt="Pixel Pose Lab · Hand gripping a stylus">
</picture>

# Pixel Pose Lab

[Español](README.es.md)

**Draw a hand that actually grips.**

Draw pixel art or code your own sprites? Compare two views of each grip. In the middle example, the thumb misses the cylinder by [11.8% of the palm’s width](examples/cylinder.txt).

<picture>
  <source media="(prefers-color-scheme: light)" srcset="assets/demo-dia.svg">
  <img src="assets/demo-noche.svg" width="100%" alt="generate a pose → locate the hand → measure contact">
</picture>

![Three cylinder grips from two angles](examples/cylinder.png)

## Why use it?

A thumb can rest on another finger and look closed. Compare the middle grip with the largest cylinder. The gap changes from positive to negative, so you can see where the thumb starts to overlap the surface.

## Quick start

From the project root, create and activate a local environment with Python 3.11.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS (bash, zsh)**

```sh
python3.11 -m venv .venv
source .venv/bin/activate
```

In the same terminal, run

```sh
python -m pip install -r requirements.txt
python gallery.py --output sheet.png
python gallery.py --shape sphere --output ball.png
```

Each command writes a contact sheet with three radii viewed at 0° and 55°. The CPU searches for a thumb pose for each radius. Allow time for all six grips.

![Two views of three sphere sizes](examples/sphere.png)

<picture>
  <source media="(prefers-color-scheme: light)" srcset="assets/divider-dia.svg">
  <img src="assets/divider-noche.svg" width="100%" alt="">
</picture>

## How it works

<picture>
  <source media="(prefers-color-scheme: light)" srcset="assets/flow-dia.svg">
  <img src="assets/flow-noche.svg" width="100%" alt="pose → contact → measure">
</picture>

The solver bends finger segments against a signed distance field. A negative gap means overlap. A positive gap means clearance. Radii use palm widths. Gaps use percent of palm width. Use `python hand.py guide.png --radius 0.15` for the part map, shading, depth, lines and per-segment measurements. Use `python draw.py grip.png --shape sphere --radius 0.40` for a single color study.

## Limits and tests

The cylinder test checks four fingers between −3% and +0.5%. The thumb has a separate finger-contact check. At sphere radius 0.30 it clears the sphere by 12.2%. See [sphere data](examples/sphere.txt). Sampling estimates geometry and cannot establish grip force or anatomical accuracy. `body.py` and `poses.py` write fixed filenames beside the scripts. Use a disposable copy to run them.

```sh
python -B -m unittest -v
```

## Next steps

Vary yaw with `python draw.py angle.png --yaw 35` and check the index and thumb at final size.

## License

[MIT](LICENSE) · BrierStudios · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)
