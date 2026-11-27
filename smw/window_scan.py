"""Token orders for the window branch: which pixel of the feature map the window SSM visits 1st, 2nd, 3rd, ...

Everything here is pure index bookkeeping (no learning). A scan is a permutation of the H*W positions, computed once
per (H, W, shift) and reused (proposal section 3.2: "every candidate is a permutation of the tokens").

Three levels:
1. One base order inside a w x w window (`window_order`), as a list of (row, col):
     z           row by row, left to right (raster). The control.
     s           row by row, alternating direction (snake): consecutive cells are always neighbours.
     centre_out  square spiral from the centre outwards (needs an even w). Starts at the top-right cell of the 2x2
                 centre, goes down 1, left 1, up 2, right 2, down 3, left 3, ... (step lengths 1,1,2,2,3,3,...),
                 clockwise. It never jumps and finishes each ring r = min(i, j, w-1-i, w-1-j) (proposal eq. 2)
                 before it enters the next ring outwards.
     random      a fixed random permutation (seeded); control for "does the order matter at all".
2. Directions per scan type (`window_orders`), like MaIR's four stripe directions: the base order and its three
   mirror images (left-right flip, up-down flip, both). For centre_out these are the four spirals Ahmad drew
   (2026-11-11): each starts at a different one of the 4 centre cells, two run clockwise, two counter-clockwise.
   With reverse=True (default, Ahmad 2026-11-11) each of the four is also read backwards: 8 directions, four
   centre-out and four outside-in.
3. Over the whole map (`map_scan_indices`): windows in raster order (left to right, top to bottom), the cells inside
   each window in one of the four orders. Maps whose sides are not a multiple of w (150x150 val/test images) are
   zero-padded at the bottom/right first. Shifted grid (odd blocks), two ways:
     roll  (Swin) move the window grid by w/2 down and right with wrap-around: the last row/column of windows is made
           of the bottom/right image border plus the top/left border. No extra tokens, but those windows mix pixels
           from opposite borders (Swin hides this with an attention mask; an SSM has no such mask).
     pad   add w/2 zero rows/columns at the top/left instead: border windows are partly zeros, never wrap,
           but the map gets one more row and column of windows (64x64 -> 72x72 tokens, +27%).

Run this file to print the four orders for a small window:  python smw/window_scan.py
"""
import random

import torch

SCANS = ("z", "s", "centre_out", "random")
SHIFT_MODES = ("roll", "pad")


def centre_out_order(w):
    """Clockwise square spiral from the centre of a w x w window (w even). Returns a list of (row, col)."""
    if w % 2:
        raise ValueError(f"centre_out needs an even window size, got {w}")
    i, j = w // 2 - 1, w // 2                    # top-right cell of the 2x2 centre
    order = [(i, j)]
    dirs = [(1, 0), (0, -1), (-1, 0), (0, 1)]    # down, left, up, right (row step, col step)
    length, k = 1, 0                              # current side length, index of the current direction
    while len(order) < w * w:
        for _ in range(2):                        # every side length is used twice: 1,1,2,2,3,3,...
            di, dj = dirs[k % 4]
            for _ in range(length):
                if len(order) == w * w:           # the last side is cut short when the window is full
                    break
                i, j = i + di, j + dj
                order.append((i, j))
            k += 1
        length += 1
    return order


def window_order(w, scan, seed=0):
    """Base visiting order of the cells of one w x w window, as a list of (row, col)."""
    if scan == "z":
        return [(i, j) for i in range(w) for j in range(w)]
    if scan == "s":
        order = []
        for i in range(w):
            cols = range(w) if i % 2 == 0 else range(w - 1, -1, -1)   # even rows go right, odd rows go left
            for j in cols:
                order.append((i, j))
        return order
    if scan == "centre_out":
        return centre_out_order(w)
    if scan == "random":
        order = [(i, j) for i in range(w) for j in range(w)]
        random.Random(seed).shuffle(order)      # own Random object: does not touch the global random state
        return order
    raise ValueError(f"unknown window scan '{scan}', choose from {SCANS}")


def window_orders(w, scan, seed=0, reverse=True):
    """The directions of one scan type: base order, left-right flip, up-down flip, both flips (4 orders), and with
    reverse=True also each of these four read backwards (8 orders). An SSM only carries information forwards along the
    sequence, so a reversed scan lets every cell also see the cells that come after it in the forward scan
    (for centre_out: the reversed spirals run outside-in, so the centre cells see the outer ring)."""
    base = window_order(w, scan, seed)
    flips = [lambda i, j: (i, j),                  # as drawn
             lambda i, j: (i, w - 1 - j),          # mirror left <-> right
             lambda i, j: (w - 1 - i, j),          # mirror top <-> bottom
             lambda i, j: (w - 1 - i, w - 1 - j)]  # both (= rotate by 180 degrees)
    orders = [[f(i, j) for (i, j) in base] for f in flips]
    if reverse:
        orders += [o[::-1] for o in orders]        # o[::-1]: the same list read from the end to the start
    return orders


def map_scan_indices(H, W, w, cells, shifted, shift_mode="roll"):
    """Permutation for the whole (padded) map, for one in-window order `cells` (list of (row, col)).

    Returns (scan_idx, inv_idx, pads):
      scan_idx[k] = flat position (row * Wp + col in the zero-padded Hp x Wp map) of the k-th token in scan order
      inv_idx[p]  = where flat position p sits in the scan order (so seq[..., inv_idx] restores the map order)
      pads        = (top, bottom, left, right) zero padding applied before scanning
    Tokens of window 0 come first (w*w of them), then window 1, ... so the sequence splits into whole windows.
    """
    if shift_mode not in SHIFT_MODES:
        raise ValueError(f"shift_mode must be one of {SHIFT_MODES}, got '{shift_mode}'")
    s = w // 2 if shifted else 0                  # how far the window grid moves (0 on unshifted blocks)
    top = left = s if shift_mode == "pad" else 0  # pad: zeros before the image push the grid down/right
    Hp = -(-(H + top) // w) * w                   # -(-a // w) * w = a rounded up to a multiple of w
    Wp = -(-(W + left) // w) * w
    bottom, right = Hp - H - top, Wp - W - left
    roll = s if shift_mode == "roll" else 0       # roll: the grid starts at s and wraps around the border
    scan_idx = []
    for wy in range(Hp // w):                     # window row
        for wx in range(Wp // w):                 # window column
            for (i, j) in cells:                  # cell inside the window, in scan order
                r = (wy * w + i + roll) % Hp      # % Hp: wrap around (only matters for roll)
                c = (wx * w + j + roll) % Wp
                scan_idx.append(r * Wp + c)
    scan_idx = torch.tensor(scan_idx, dtype=torch.long)
    inv_idx = torch.empty_like(scan_idx)
    inv_idx[scan_idx] = torch.arange(scan_idx.numel())   # inverse permutation
    return scan_idx, inv_idx, (top, bottom, left, right)


def _print_window(w, cells, title):
    """Print the step number at which each cell of a w x w window is visited."""
    step = [[0] * w for _ in range(w)]
    for k, (i, j) in enumerate(cells):
        step[i][j] = k
    print(title)
    for row in step:
        print("  " + " ".join(f"{v:2d}" for v in row))


if __name__ == "__main__":
    names = ["as drawn", "left-right flip", "up-down flip", "both flips"]
    names += [n + ", reversed" for n in names]
    for s in SCANS:
        for name, cells in zip(names, window_orders(4, s)):
            _print_window(4, cells, f"{s} (w=4), {name}:")
