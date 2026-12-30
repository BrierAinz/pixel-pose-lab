"""Build a labeled contact sheet with signed gaps for each grip."""

import argparse
from pathlib import Path
from PIL import Image, ImageDraw
from draw import draw
from hand import Hand


def gallery(shape, output):
    sheet = Image.new("RGB", (660, 510), "#101929")
    labels = ImageDraw.Draw(sheet)
    for col, radius in enumerate(
        (0.11, 0.15, 0.20) if shape == "cylinder" else (0.30, 0.40, 0.50)
    ):
        grip = Hand(radius, shape=shape)
        gaps = grip.measure()
        print(
            shape,
            f"r={radius:.2f}",
            " ".join(f"{key}={data['target_%']:+.1f}%" for key, data in gaps.items()),
        )
        x = col * 220
        labels.text(
            (x + 12, 10),
            f"{shape.upper()}   R {radius:.2f}",
            fill="#ffd488",
            font_size=15,
        )
        for row, yaw in enumerate((0, 55)):
            y = 34 + row * 235
            labels.rectangle((x + 6, y, x + 213, y + 227), fill="#22324a")
            im, _ = draw(
                grip,
                width=206,
                height=202,
                center=(103, 105),
                scale=58,
                yaw=yaw,
                mirror=True,
            )
            sheet.paste(im, (x + 7, y + 1), im)
            labels.text(
                (x + 16, y + 205),
                f"Yaw {yaw}   /   Palm {gaps['palm']['target_%']:+.1f}%",
                fill="#a2ebed",
                font_size=14,
            )
    sheet.save(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shape", choices=["cylinder", "sphere"], default="cylinder")
    p.add_argument("--output", type=Path, default=Path("sheet.png"))
    args = p.parse_args()
    gallery(args.shape, args.output)
