import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

def extract_checkpoints(mask_path, spacing=15, start_xy=None):
    mask_img = Image.open(mask_path).convert("L")
    mask = np.array(mask_img) > 200

    skeleton = skeletonize(mask)
    ys, xs = np.where(skeleton)
    points = list(zip(xs, ys))

    if not points:
        raise ValueError("No skeleton points found — check mask threshold/path")

    if start_xy is None:
        start_xy = points[0]

    remaining = points.copy()
    start_idx = min(
        range(len(remaining)),
        key=lambda i: (remaining[i][0]-start_xy[0])**2 + (remaining[i][1]-start_xy[1])**2
    )
    ordered = [remaining.pop(start_idx)]

    remaining_arr = np.array(remaining)

    while remaining_arr.size > 0:
        last = np.array(ordered[-1])
        dists = np.sum((remaining_arr - last) ** 2, axis=1)
        nearest_idx = np.argmin(dists)

        if dists[nearest_idx] > 400:
            break

        ordered.append(tuple(remaining_arr[nearest_idx]))
        remaining_arr = np.delete(remaining_arr, nearest_idx, axis=0)

    checkpoints = ordered[::spacing]
    return checkpoints


if __name__ == "__main__":
    checkpoints = extract_checkpoints(
        "assets/track_mask.png",
        spacing=15,
        start_xy=(510, 85)
    )
    print(f"Found {len(checkpoints)} checkpoints:")
    print(checkpoints)