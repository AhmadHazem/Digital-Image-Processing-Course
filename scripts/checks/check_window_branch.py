"""Checks for the window branch (smw/window_scan.py, smw/mairwin_arch.py). No training.

Run from the project root (WSL, env smw):
    python scripts/checks/check_window_branch.py          # CPU part only (index logic + tiny branch + param counts)
    python scripts/checks/check_window_branch.py --gpu    # + full models on the GPU (under a minute, ~2-4 GB)
    python scripts/checks/check_window_branch.py --gpu --batch 2 --variant "window only"   # one model, batch 2
Ends with "ALL WINDOW CHECKS PASSED" or stops at the first failing check.

CPU part
  C1  every scan type (z, s, centre_out, random): 8 orders (4 mirror images + the same 4 reversed; 4 with
      reverse=False), each visits each of the 64 cells once
  C2  s and centre_out: consecutive cells are neighbours (no jumps); z jumps once per row (7 times)
  C3  centre_out: for w = 4 the first four orders are exactly the four spirals drawn by Ahmad (2026-11-11) and the
      last four are the same spirals read backwards; for w = 8 the four forward spirals start in the four centre cells
      and finish each ring before moving outwards, the four reversed ones start in the four corners and only move inwards
  C4  map scan for 64x64 and 150x150, fixed / shifted grid, roll / pad: padding, inverse is exact, every group of 64
      tokens is one window, scan -> inverse gives back the map; roll: the first shifted window starts at (4, 4) and
      the last one wraps around to the top-left border
  C5  a tiny branch (D = 8) with mamba_ssm's pure-PyTorch reference scan: output shape B x 8D x H x W;
      window_seq=independent keeps windows separate, concat lets a change flow into later windows
  C6  parameter count: MaIR, MaIRWin shared, MaIRWin separate (E1 yml), window only (no stripe SSM left)
  C7  router (fusion: router): starts at w_s = w_w = 0.5 everywhere; its per-window average equals an independent
      computation (torch.roll + average pooling) on fixed / roll-shifted / pad-shifted grids, 16x16 and 20x20 maps;
      every pixel gets its window's weights; w_s + w_w = 1; router parameter count
  C8  alternating blocks (block_layout: alternate, E3 yml): block types S W S' W' S W S' W' ... over the 24 blocks
      (' = shifted), stripe blocks hold no window parameters and window blocks no stripe SSM parameters, the stripe
      shift (RMB.shift_size) is set only on shifted stripe blocks, total = MaIR's parameter count exactly; refused
      with fusion: router
GPU part (--gpu)
  G1  MaIRWin with window_branch=false loaded with MaIR's weights gives exactly MaIR's output (wrapper changes nothing)
  G2  MaIRWin (E1 yml and its variants): output shapes for 64x64 and 150x150 inputs
  G3  one forward+backward at the training size (--batch, default 4; 64x64) per variant: time, peak memory, gradients
  G4  router at its start (0.5 / 0.5) with E1's weights gives E1's output (up to the LayerNorm eps)
      reach all window-branch tensors, peak memory below 85% of the GPU (else training spills to system RAM)
"""
import argparse
import os
import sys
import time

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "2025-CVPR-MaIR"))
sys.path.append(PROJECT_ROOT)

from smw.window_scan import SCANS, map_scan_indices, window_orders  # noqa: E402

E1_YML = "configs/train_MaIRWin_S_x4_AID_100ep.yml"
E0_YML = "configs/train_MaIR_S_x4_AID_100ep.yml"
WINONLY_YML = "configs/train_WinOnly_S_x4_AID_100ep.yml"
# Variants checked next to E1 (the planned follow-up experiments): yml overrides of network_g.
VARIANTS = {"E1 (shared, roll)": {}, "separate proj": {"window_proj": "separate"}, "pad shift": {"window_shift_mode": "pad"},
            "window only": {"stripe_branch": False}, "router": {"fusion": "router"},
            "alternate": {"block_layout": "alternate", "window_reverse": False}}       # E3 (improvements.md I15)
ALT_YML = "configs/train_MaIRWinAlt_S_x4_AID_100ep.yml"

# The four centre-out spirals as drawn on paper (w = 4), cells as (row, col), in visiting order.
DRAWN = [
    [(1, 2), (2, 2), (2, 1), (1, 1), (0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (3, 3), (3, 2), (3, 1), (3, 0), (2, 0), (1, 0), (0, 0)],
    [(1, 1), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1), (0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 3), (2, 3), (1, 3), (0, 3)],
    [(2, 2), (1, 2), (1, 1), (2, 1), (3, 1), (3, 2), (3, 3), (2, 3), (1, 3), (0, 3), (0, 2), (0, 1), (0, 0), (1, 0), (2, 0), (3, 0)],
    [(2, 1), (1, 1), (1, 2), (2, 2), (3, 2), (3, 1), (3, 0), (2, 0), (1, 0), (0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (3, 3)],
]


def check(cond, msg):
    """Print the check and stop the script if it failed."""
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        sys.exit(1)


def net_opt(path, **override):
    """network_g section of a yml as constructor kwargs (without 'type'), with optional overrides."""
    import yaml
    opt = yaml.safe_load(open(os.path.join(PROJECT_ROOT, path)))["network_g"]
    opt.pop("type")
    opt.update(override)
    return opt


def cpu_checks():
    w = 8
    print("C1 orders are permutations of the window")
    for s in SCANS:
        orders = window_orders(w, s)
        ok = len(orders) == 8 and all(len(o) == w * w and len(set(o)) == w * w for o in orders)
        check(ok and len(window_orders(w, s, reverse=False)) == 4,
              f"{s}: 8 orders (4 without reverse), each visits {w * w} distinct cells")

    print("C2 continuity (number of steps that are not to a neighbouring cell)")
    for s, expected in [("z", w - 1), ("s", 0), ("centre_out", 0)]:
        for k, cells in enumerate(window_orders(w, s)):
            jumps = sum(abs(i1 - i0) + abs(j1 - j0) != 1 for (i0, j0), (i1, j1) in zip(cells[:-1], cells[1:]))
            check(jumps == expected, f"{s} direction {k}: {jumps} jumps (expected {expected})")

    print("C3 centre_out spirals")
    o4 = window_orders(4, "centre_out")
    check(o4[:4] == DRAWN, "w=4: directions 0-3 equal the four drawn spirals")
    check(o4[4:] == [d[::-1] for d in DRAWN], "w=4: directions 4-7 are the four drawn spirals read backwards")
    ring = lambda c: min(c[0], c[1], w - 1 - c[0], w - 1 - c[1])  # noqa: E731  ring index, proposal eq. 2
    starts_out, starts_in = set(), set()
    for k, cells in enumerate(window_orders(w, "centre_out")):
        r = [ring(c) for c in cells]
        if k < 4:                                                          # forward: centre -> outer ring
            check(all(a >= b for a, b in zip(r[:-1], r[1:])), f"w=8 direction {k}: starts at {cells[0]}, ring 3 -> 0, never back")
            starts_out.add(cells[0])
        else:                                                              # reversed: outer ring -> centre
            check(all(a <= b for a, b in zip(r[:-1], r[1:])), f"w=8 direction {k}: starts at {cells[0]}, ring 0 -> 3, never back")
            starts_in.add(cells[0])
    check(starts_out == {(3, 3), (3, 4), (4, 3), (4, 4)}, "w=8: the four forward spirals start in the four centre cells")
    check(starts_in == {(0, 0), (0, 7), (7, 0), (7, 7)}, "w=8: the four reversed spirals start in the four corners")

    print("C4 whole-map scan")
    cells = window_orders(w, "centre_out")[0]
    for H, W in [(64, 64), (150, 150)]:
        for mode in ("roll", "pad"):
            for shifted in (False, True):
                scan_idx, inv_idx, (t, b, l, r) = map_scan_indices(H, W, w, cells, shifted, mode)
                Hp, Wp = H + t + b, W + l + r
                tag = f"{H}x{W} {mode} {'shifted' if shifted else 'fixed'}"
                pad_top = w // 2 if (shifted and mode == "pad") else 0
                check(Hp % w == 0 and Wp % w == 0 and t == pad_top, f"{tag}: padded to {Hp}x{Wp}, top pad {t}")
                n = Hp * Wp
                check(torch.equal(scan_idx[inv_idx], torch.arange(n)) and torch.equal(torch.sort(scan_idx).values, torch.arange(n)),
                      f"{tag}: scan is a permutation of {n} positions and inv undoes it")
                rows, cols = scan_idx // Wp, scan_idx % Wp                # padded coordinates of each token
                roll = w // 2 if (shifted and mode == "roll") else 0
                gr, gc = (rows - roll) % Hp, (cols - roll) % Wp           # coordinates in the (rolled) window grid
                win_id = (gr // w) * (Wp // w) + gc // w                  # which window each token belongs to
                blocks = win_id.view(-1, w * w)                           # consecutive groups of 64 tokens
                check(bool((blocks == blocks[:, :1]).all()), f"{tag}: every group of {w * w} tokens is one window")
                x = torch.randn(2, 3, Hp, Wp)
                back = x.reshape(2, 3, n)[:, :, scan_idx][:, :, inv_idx].view(2, 3, Hp, Wp)
                check(torch.equal(back, x), f"{tag}: scan then inverse returns the same map")
                if H == 64 and mode == "roll" and shifted:
                    first = set(rows[:w * w].tolist()), set(cols[:w * w].tolist())
                    last = set(rows[-w * w:].tolist()), set(cols[-w * w:].tolist())
                    check(first == (set(range(4, 12)), set(range(4, 12))), f"{tag}: first window = rows/cols 4..11")
                    wrap = set(range(60, 64)) | set(range(0, 4))
                    check(last == (wrap, wrap), f"{tag}: last window = rows/cols 60..63 + 0..3 (wraps around)")

    print("C5 tiny window branch on the CPU (reference scan)")
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref
    from smw.mairwin_arch import WindowVMM
    torch.manual_seed(0)
    H = W = 16                                                             # 2 x 2 windows of 8 x 8
    out = {}
    for seq in ("independent", "concat"):
        m = WindowVMM(d_model=8, d_state=4, expand=1.0, window_size=w, window_scan="centre_out", shifted=False,
                      window_seq=seq)
        m.selective_scan = selective_scan_ref                             # pure-PyTorch scan: runs on the CPU
        torch.manual_seed(1)
        x = torch.randn(1, m.d_inner, H, W)
        x2 = x.clone()
        x2[:, :, 0, 0] += 5.0                                              # change one pixel in window 0 (top-left)
        with torch.no_grad():
            y, y2 = m.forward_window(x), m.forward_window(x2)
        check(y.shape == (1, 8 * m.d_inner, H, W), f"{seq}: output {tuple(y.shape)} = B x 8D x H x W")
        diff = (y2 - y).abs().amax(dim=1)[0]                               # H x W map of the largest change
        out[seq] = [float(diff[:8, :8].max()), float(diff[:8, 8:].max()), float(diff[8:, :8].max())]
    c, i = out["concat"], out["independent"]
    check(i[0] > 0 and i[1] == 0 and i[2] == 0, f"independent: change stays in window 0 (other windows: {i[1]:.1e}, {i[2]:.1e})")
    check(c[0] > 0 and c[1] > 0 and c[2] > 0, f"concat: change reaches later windows ({c[1]:.1e}, {c[2]:.1e})")

    print("C6 parameter count (E1 yml)")
    from basicsr.archs.mair_arch import MaIR
    from smw.mairwin_arch import MaIRWin
    n_mair = sum(p.numel() for p in MaIR(**net_opt(E0_YML)).parameters())
    print(f"  info MaIR-S light: {n_mair:,}")
    for name in ("shared", "separate"):
        net = MaIRWin(**net_opt(E1_YML, window_proj=name))
        n_win = sum(p.numel() for p in net.parameters())
        n_branch = sum(p.numel() for n, p in net.named_parameters() if ".win_" in n)
        check(n_win == n_mair + n_branch, f"{name}: MaIR {n_mair:,} + window branch {n_branch:,} = {n_win:,} "
                                          f"(+{100 * n_branch / n_mair:.1f}%)")
    only = MaIRWin(**net_opt(WINONLY_YML))
    n_only = sum(p.numel() for p in only.parameters())
    stripe_names = (".x_proj_weight", ".dt_projs_weight", ".dt_projs_bias", ".A_logs", ".Ds", ".gating.")
    left = [n for n, _ in only.named_parameters() if n.endswith(stripe_names[:5]) or stripe_names[5] in n
            if ".win_" not in n]
    check(not left, f"window only: no stripe SSM parameters left; total {n_only:,} ({100 * (n_only / n_mair - 1):+.1f}% vs MaIR)")


def router_checks():
    print("C7 router (fusion: router)")
    import torch.nn.functional as F
    from smw.mairwin_arch import MaIRWin, WindowVMM
    w = 8
    for H, shifted, mode in [(16, False, "roll"), (16, True, "roll"), (16, True, "pad"), (20, False, "roll"),
                             (20, True, "roll"), (20, True, "pad")]:
        tag = f"{H}x{H} {'shifted ' + mode if shifted else 'fixed'}"
        m = WindowVMM(d_model=8, d_state=4, expand=1.0, window_size=w, shifted=shifted, window_shift_mode=mode,
                      fusion="router").eval()
        torch.manual_seed(2)
        x = torch.randn(2, m.d_inner, H, H)
        with torch.no_grad():
            r0 = m.forward_router(x)                                       # zero router: 0.5 / 0.5
            check(r0.shape == (2, 2, H, H) and bool((r0 - 0.5).abs().max() < 1e-7), f"{tag}: start 0.5 / 0.5")
            m.win_router_weight[0, 0] = 1.0                                # stripe logit = window mean of channel 0
            r = m.forward_router(x)
        # Independent route: pad as the window branch does, roll the shifted grid to the origin, average-pool the
        # w x w windows (zeros do not count: divide by the pooled mask of real pixels), sigmoid (softmax of (a, 0)),
        # copy back to the pixels (repeat_interleave), undo the roll, crop.
        s_ = w // 2 if shifted else 0
        top = left = s_ if mode == "pad" else 0
        Hp = -(-(H + top) // w) * w
        pads = (left, Hp - H - left, top, Hp - H - top)
        xp = F.pad(x[:, :1], pads)                                         # B x 1 x Hp x Hp (channel 0 only)
        mk = F.pad(torch.ones(1, 1, H, H), pads)                           # 1 on real pixels
        roll = s_ if mode == "roll" else 0
        xp, mk = torch.roll(xp, (-roll, -roll), (2, 3)), torch.roll(mk, (-roll, -roll), (2, 3))
        mean = F.avg_pool2d(xp, w) / F.avg_pool2d(mk, w)                   # B x 1 x Hp/w x Hp/w
        ws = torch.sigmoid(mean).repeat_interleave(w, 2).repeat_interleave(w, 3)
        ws = torch.roll(ws, (roll, roll), (2, 3))[:, :, top:top + H, left:left + H]
        d = (r[:, :1] - ws).abs().max().item()
        check(d < 1e-6, f"{tag}: per-window weights = independent pooling (max diff {d:.1e})")
        check(bool(((r.sum(1) - 1).abs() < 1e-6).all()), f"{tag}: w_s + w_w = 1 at every pixel")
        st = m.pop_router_stats()
        check(st is not None and st["windows"] == 2 * 2 * (Hp // w) ** 2,
              f"{tag}: eval statistics over {st['windows']} windows (2 calls x batch 2 x {(Hp // w) ** 2})")
    with torch.no_grad():
        m.train()
        m.forward_router(x)
    check(m.pop_router_stats() is None, "no statistics collected in training mode")
    try:
        WindowVMM(d_model=8, d_state=4, expand=1.0, stripe_branch=False, fusion="router")
        check(False, "router without the stripe branch must be refused")
    except ValueError:
        check(True, "router without the stripe branch is refused")
    net_s = MaIRWin(**net_opt(E1_YML))
    net_r = MaIRWin(**net_opt(E1_YML, fusion="router"))
    n_s, n_r = (sum(p.numel() for p in n.parameters()) for n in (net_s, net_r))
    n_rt = sum(p.numel() for n, p in net_r.named_parameters() if "win_router" in n)
    check(n_r == n_s + n_rt == n_s + 24 * (2 * 84 + 2), f"router adds {n_rt:,} parameters (24 blocks x (2x84 + 2)); "
                                                       f"total {n_r:,}")
    zero = all(float(p.abs().max()) == 0 for n, p in net_r.named_parameters() if "win_router" in n)
    check(zero, "router weights are still zero after MaIR's _init_weights")
    names = [blk.self_attention.block_name for layer in net_r.layers for blk in layer.residual_group.blocks]
    check(names[0] == "g0b0" and names[-1] == "g3b5" and len(set(names)) == 24, "block names g0b0 .. g3b5")


def alternate_checks():
    print("C8 alternating blocks (E3 yml)")
    from basicsr.archs.mair_arch import MaIR
    from smw.mairwin_arch import MaIRWin
    net = MaIRWin(**net_opt(ALT_YML))
    expected = (["S", "W", "S'", "W'"] * 6)                               # 24 blocks: type + "'" if shifted
    check(net.block_types == expected, f"block types {' '.join(net.block_types[:8])} ... (24 blocks)")
    blocks = [blk for layer in net.layers for blk in layer.residual_group.blocks]
    ok_s, ok_w, ok_shift = True, True, True
    for t, blk in zip(net.block_types, blocks):
        vmm = blk.self_attention
        names = [n for n, _ in vmm.named_parameters()]
        has_win = any(n.startswith("win_") for n in names)
        has_stripe = any(n in names for n in ("x_proj_weight", "A_logs", "Ds"))
        if t.startswith("S"):
            ok_s &= vmm.stripe_branch and not vmm.window_branch and not has_win
            ok_shift &= blk.shift_size == (net.scan_len // 2 if t.endswith("'") else 0)   # MaIR's stripe shift
        else:
            ok_w &= vmm.window_branch and not vmm.stripe_branch and not has_stripe and vmm.K == 4
            ok_shift &= vmm.shifted == t.endswith("'") and blk.shift_size == 0
    check(ok_s, "stripe blocks: stripe SSM only, no win_* parameters")
    check(ok_w, "window blocks: window SSM only (4 directions), no stripe SSM parameters")
    check(ok_shift, f"shifts: stripe blocks shift_size {net.scan_len // 2} only when shifted; window grid shifted only on W' blocks")
    n_alt = sum(p.numel() for p in net.parameters())
    n_mair = sum(p.numel() for p in MaIR(**net_opt(E0_YML)).parameters())
    check(n_alt == n_mair, f"parameters {n_alt:,} = MaIR {n_mair:,}")
    try:
        MaIRWin(**net_opt(ALT_YML, fusion="router"))
        check(False, "alternate with fusion: router must be refused")
    except ValueError:
        check(True, "alternate with fusion: router is refused")


def gpu_checks(batch=4, only=None):
    from basicsr.archs.mair_arch import MaIR
    from smw.mairwin_arch import MaIRWin
    dev = "cuda"

    print("G1 window_branch=false is exactly MaIR")
    torch.manual_seed(0)
    mair = MaIR(**net_opt(E0_YML)).to(dev).eval()
    off = MaIRWin(**net_opt(E1_YML, window_branch=False)).to(dev).eval()
    off.load_state_dict(mair.state_dict(), strict=True)                     # same parameter names -> strict works
    for s in (64, 150):
        x = torch.rand(1, 3, s, s, device=dev)
        with torch.no_grad():
            d = (off(x) - mair(x)).abs().max().item()
        check(d == 0.0, f"{s}x{s}: max |MaIRWin(off) - MaIR| = {d:.1e}")
    del mair, off

    print("G4 router at its start equals E1 (plain sum)")
    torch.manual_seed(0)
    e1 = MaIRWin(**net_opt(E1_YML)).to(dev).eval()
    rt = MaIRWin(**net_opt(E1_YML, fusion="router")).to(dev).eval()
    missing, unexpected = rt.load_state_dict(e1.state_dict(), strict=False)    # router weights stay zero
    check(not unexpected and all("win_router" in k for k in missing) and len(missing) == 48,
          f"E1 weights load into the router model; only the 48 router tensors are missing")
    for s in (64, 150):
        x = torch.rand(1, 3, s, s, device=dev)
        with torch.no_grad():
            a, b = e1(x), rt(x)
        d = (a - b).abs().max().item()
        check(d < 1e-3, f"{s}x{s}: max |router(0.5/0.5) - E1| = {d:.1e} (output range ~0..1; only the LayerNorm eps differs)")
    for m in rt.modules():                                                  # clear the eval statistics again
        if hasattr(m, "pop_router_stats"):
            m.pop_router_stats()
    del e1, rt
    torch.cuda.empty_cache()

    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30   # GPU memory in GB
    for name, override in VARIANTS.items():
        if only and only not in name:                                      # --variant: check just one model
            continue
        print(f"G2/G3 {name}")
        net = MaIRWin(**net_opt(E1_YML, **override)).to(dev)
        net.eval()
        for s in (64, 150):
            with torch.no_grad():
                y = net(torch.rand(1, 3, s, s, device=dev))
            check(tuple(y.shape) == (1, 3, 4 * s, 4 * s), f"{s}x{s} -> {tuple(y.shape)}")
        net.train()
        x = torch.rand(batch, 3, 64, 64, device=dev)
        gt = torch.rand(batch, 3, 256, 256, device=dev)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        for k in range(2):                                                 # 2nd step is the timed one (no warm-up)
            t0 = time.time()
            net.zero_grad()
            loss = (net(x) - gt).abs().mean()                              # L1, as in training
            loss.backward()
            torch.cuda.synchronize()
            dt = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        g = [p.grad.abs().sum().item() for n, p in net.named_parameters() if ".win_" in n]
        check(len(g) > 0 and all(v > 0 for v in g), f"gradients reach all {len(g)} window-branch tensors")
        print(f"  info fwd+bwd batch {batch} x 64x64: {dt:.2f} s, peak {peak:.2f} GB (E0 smoke: 0.44 s/iter, ~4 GB whole GPU)")
        # Above ~85% of the card, the Windows driver moves memory to system RAM and training becomes ~30x slower
        # (seen 2026-11-11: window only, batch 4, 7.1 GB on the 6 GB card -> 16 s/iter). Stop here so a chained
        # training command does not start.
        check(peak < 0.85 * total, f"peak {peak:.2f} GB fits in 85% of the {total:.1f} GB GPU")
        del net, x, gt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", action="store_true", help="also run the full-model checks on the GPU")
    p.add_argument("--batch", type=int, default=4, help="batch size for the G3 memory/time test (training batch)")
    p.add_argument("--variant", default=None, help="G2/G3 only for the variant whose name contains this text, "
                                                    "e.g. 'window only'")
    args = p.parse_args()
    cpu_checks()
    router_checks()
    alternate_checks()
    if args.gpu:
        gpu_checks(args.batch, args.variant)
    print("ALL WINDOW CHECKS PASSED" + ("" if args.gpu else " (CPU part; add --gpu for the model checks)"))
