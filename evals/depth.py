"""Food volume from Nutrition5k's overhead depth images.

A stand-in for a phone's LiDAR/depth map: does a measured volume help the
model size portions? ``python -m evals.depth --dataset nutrition5k-dev``
downloads each case's depth image and stores the measurements in the case's
``meta["depth"]``; ``run --depth-hint`` then passes them to the model.

Method: the plate floor is a plane fitted to the farthest raised pixels (so a
tilted plate isn't counted as food), the plate's outer band is ignored (rims
look like food), and food is anything more than 5 mm above the floor. On 510
non-test dishes the volume correlates 0.69 with the weighed mass.
Needs numpy, scipy and pillow.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import sys

import httpx

from .cases import load_cases, write_cases
from .import_nutrition5k import BASE

DEPTH = BASE + "/imagery/realsense_overhead/{dish}/depth_raw.png"
FX = 616.0       # RealSense focal length in pixels at 640x480
RIM_PX = 45      # ignore this band at the plate's edge
FOOD_MM = 5.0    # minimum height above the plate floor


def food_volume(depth_mm, fx: float = FX, rim_px: int = RIM_PX, food_mm: float = FOOD_MM) -> dict | None:
    """Food volume from an overhead depth map in millimetres (0 = no reading).

    Source-agnostic: works for Nutrition5k's RealSense frames and for a phone
    depth map converted to mm, given the camera's focal length in pixels at
    the depth map's resolution (scale it if the map is downsampled).
    """
    import numpy as np
    from scipy.ndimage import binary_erosion, binary_fill_holes

    a = np.asarray(depth_mm, dtype=float)
    valid = a > 0
    if not valid.any():
        return None
    H, W = a.shape
    edge = max(4, W // 16)
    border = np.concatenate([a[:, :edge].ravel(), a[:, -edge:].ravel()])
    border = border[border > 0]
    centre = np.median(a[H // 4:3 * H // 4, W // 4:3 * W // 4][valid[H // 4:3 * H // 4, W // 4:3 * W // 4]])
    border = border[np.abs(border - centre) < 300]   # drop the floor / far background
    if border.size < 50:
        return None
    table = np.median(border)
    raised = valid & (a < table - 20) & (a > table - 250)
    if raised.sum() < 0.016 * H * W:
        return None
    ys, xs = np.nonzero(raised)
    zs = a[raised]
    far = zs >= np.percentile(zs, 60)
    A = np.c_[xs[far], ys[far], np.ones(far.sum())]
    coef, *_ = np.linalg.lstsq(A, zs[far], rcond=None)
    for _ in range(2):
        keep = np.abs(A @ coef - zs[far]) < 6
        coef, *_ = np.linalg.lstsq(A[keep], zs[far][keep], rcond=None)
    yy, xx = np.mgrid[0:H, 0:W]
    plane = coef[0] * xx + coef[1] * yy + coef[2]
    rim = max(1, round(rim_px * W / 640))
    inner = binary_erosion(binary_fill_holes(raised), iterations=rim)
    h = np.where(raised & inner, plane - a, 0.0)          # mm above the floor
    pix_cm2 = (a / fx) ** 2 / 100.0
    food = h > food_mm
    if food.sum() < 50:
        return {"volume_ml": 0.0, "area_cm2": 0.0, "height_cm": 0.0}
    return {
        "volume_ml": round(float((h / 10 * pix_cm2 * food).sum()), 1),
        "area_cm2": round(float((pix_cm2 * food).sum()), 1),
        "height_cm": round(float(np.percentile(h[food], 95)) / 10, 1),
    }


def depth_features(png: bytes) -> dict | None:
    """Nutrition5k overhead depth PNG (0.1 mm units, some files in mm)."""
    import numpy as np
    from PIL import Image

    a = np.array(Image.open(io.BytesIO(png))).astype(float)
    if not (a > 0).any():
        return None
    if np.median(a[a > 0]) > 1000:
        a = a / 10.0
    return food_volume(a)


def depth_hint_text(d: dict) -> str:
    return (f"A depth sensor measured the food on the plate: about {d['volume_ml']:.0f} ml "
            f"of food covering {d['area_cm2']:.0f} cm2, up to {d['height_cm']:.1f} cm high. "
            "It is approximate (it can miss food near the plate's edge or count a raised "
            "plate rim); use it to size the portions.")


async def _fetch(dataset: str) -> None:
    root, cases = load_cases(dataset, include_unverified=True)
    sem = asyncio.Semaphore(16)
    found = 0

    async with httpx.AsyncClient(timeout=60) as client:
        async def one(c):
            nonlocal found
            if c.meta.get("depth") is not None or not c.id.startswith("dish_"):
                return c
            async with sem:
                r = await client.get(DEPTH.format(dish=c.id))
            meta = dict(c.meta)
            meta["depth"] = depth_features(r.content) if r.status_code == 200 else None
            found += meta["depth"] is not None
            return c.model_copy(update={"meta": meta})

        cases = await asyncio.gather(*(one(c) for c in cases))
    write_cases(root, list(cases))
    have = sum(1 for c in cases if c.meta.get("depth"))
    print(f"{have} of {len(cases)} cases have depth measurements ({found} new)", file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="nutrition5k")
    asyncio.run(_fetch(ap.parse_args(argv).dataset))


if __name__ == "__main__":
    main()
