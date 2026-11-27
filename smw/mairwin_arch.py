"""MaIR + a shifted-window Mamba branch ("stripe meets window"), registered in BasicSR as `MaIRWin`.

Proposal section 3.2 (window branch, equal weights; the proposal calls this experiment E2, our log calls the first
run E1). MaIR's own code in 2025-CVPR-MaIR/ is not modified: we subclass its modules here.

Where the branch sits. Inside every MaIR block (RMB), the stripe Mamba module (VMM) does, for an input B x H x W x C:
  1. in_proj (Linear C -> 2D) and split into x and gate z           B x H x W x C -> x, z: B x H x W x D  (D = d_inner)
  2. depth-wise 3x3 conv + SiLU on x                                x: B x D x H x W
  3. four stripe scans (NSS), one SSM each, back to map order       B x 4D x H x W
  4. learned direction weights (ShuffleAttn), sum of the four       y_S: B x D x H x W
  5. LayerNorm, times SiLU(z), out_proj (Linear D -> C)             B x H x W x C
`WindowVMM` adds one step between 4 and 5, built the same way as steps 3-4 but in window order:
  4b. window features xw: the same x as step 2 (window_proj: shared) or own Linear C -> D + own 3x3 conv
      (window_proj: separate)                                                          xw: B x D x H x W
      K window scans, one SSM each: the four mirror images of one in-window order and, with
      window_reverse (default), the same four read backwards (K = 8)                    B x K*D x H x W
      own direction weights (a second ShuffleAttn), sum of the K                        y_W: B x D x H x W
      y = y_S + y_W   (fusion: sum, plain equal-weight sum: the control for the router)
  4c. fusion: router (proposal step 5, CLAUDE.md "Router"): one weight pair per window, from the same features x:
      average-pool each w x w window (same grid as the window branch of this block)    B x D x nW
      Linear D -> 2 (router logits per window)                                          B x 2 x nW
      softmax over the 2 (w_s + w_w = 1 in every window)                                B x 2 x nW
      copy each window's pair to its pixels                                             B x 2 x H x W
      y = w_s * y_S + w_w * y_W                                                         B x D x H x W
      The Linear starts at zero, so every window starts at w_s = w_w = 0.5, which equals the plain sum after the
      LayerNorm of step 5 (it ignores the overall scale): the router run starts as E1 and only learns away from it.
Gate z, LayerNorm and out_proj stay shared in both modes. The LayerNorm in step 5 rescales y, so "sum" and "average"
of the two branches behave the same.
New parameters per block (MaIR-S light: C = 60, D = 84, N = 16, R = 4): K x_proj (R+2N) x D, K dt_proj R -> D,
K A (D x N), K D skips, ShuffleAttn K*D -> K*D with D groups; separate mode adds Linear C -> D and the 3x3 conv.

Window scan (smw/window_scan.py): the map is cut into w x w windows (zero-padded to whole windows); windows are visited
in raster order, the cells inside each window in the chosen order. Odd blocks (the ones where MaIR shifts its stripes)
shift the window grid by w/2, by a Swin-style cyclic roll or by zero padding at the top/left.
  window_seq: independent  every window is its own sequence (state starts from zero in each window)
  window_seq: concat       one long sequence, window after window (the state flows from one window into the next)

yml (network_g):  type: MaIRWin, plus all MaIR keys, plus
  window_branch: true | false   false gives exactly MaIR (same parameters, same output); used as a check
  stripe_branch: true | false   false removes MaIR's four stripe scans: window branch only (y = y_W)
  window_size: 8
  window_scan: centre_out | z | s | random
  window_reverse: true          also scan each of the 4 orders backwards (8 directions); false: 4 directions
  window_shift: true            shift the window grid by w/2 in odd blocks
  window_shift_mode: roll | pad
  window_seq: independent | concat
  window_proj: shared | separate
  window_scan_seed: 0           only used by window_scan: random
  fusion: sum | router          how y_S and y_W are combined (router needs both branches)
  block_layout: parallel | alternate
      parallel   (default, E1/E-W/E2) every block has the branches chosen by stripe_branch / window_branch
      alternate  (improvements.md I15) the 24 blocks alternate between the two scans instead of running both in one
                 block: block 0 stripe-only (exactly MaIR's VMM), block 1 window-only, block 2 stripe-only, ...
                 (counted over all 24 blocks, so 12 of each). Within each type the shift alternates too:
                   global block  0  1  2  3  4  5  6  7 ...
                   type          S  W  S  W  S  W  S  W ...
                   shifted       -  -  y  y  -  -  y  y ...   (S: MaIR's shifted stripes, W: shifted window grid)
                 so 6 stripe blocks and 6 window blocks are shifted, as in MaIR, where every 2nd block is shifted.
                 With window_reverse: false a window-only block has exactly the parameters of a stripe block
                 (4 directions each), so the whole model has MaIR's parameter count. Needs fusion: sum.
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIR_ROOT = os.path.join(PROJECT_ROOT, "2025-CVPR-MaIR")
if MAIR_ROOT not in sys.path:
    sys.path.insert(0, MAIR_ROOT)                     # MaIR's bundled basicsr (not pip-installed)

from basicsr.archs.mair_arch import MaIR, ShuffleAttn, VMM   # noqa: E402
from basicsr.utils.registry import ARCH_REGISTRY             # noqa: E402

from smw.window_scan import SCANS, SHIFT_MODES, map_scan_indices, window_orders  # noqa: E402

class WindowVMM(VMM):
    """MaIR's stripe Mamba module (VMM) plus a K-direction window-scan path (see module docstring, step 4b)."""

    def __init__(self, d_model, window_branch=True, window_size=8, window_scan="centre_out", shifted=False,
                 window_shift_mode="roll", window_seq="independent", window_proj="shared", window_scan_seed=0,
                 stripe_branch=True, window_reverse=True, fusion="sum", **kwargs):
        super().__init__(d_model=d_model, **kwargs)  # builds the unchanged stripe branch (same parameter names)
        if fusion not in ("sum", "router"):
            raise ValueError(f"fusion must be 'sum' or 'router', got '{fusion}'")
        if fusion == "router" and not (stripe_branch and window_branch):
            raise ValueError("fusion: router needs both the stripe and the window branch")
        self.fusion = fusion
        self.block_name = ""                          # set by MaIRWin (e.g. 'g0b3'), used when logging router weights
        self._rstats = None                           # router weight statistics, collected in eval mode only
        self.window_reverse = window_reverse
        self.K = 8 if window_reverse else 4           # window directions: 4 mirror images (+ the 4 reversed)
        if not stripe_branch and not window_branch:
            raise ValueError("stripe_branch and window_branch cannot both be false")
        self.stripe_branch = stripe_branch
        if not stripe_branch:
            # Window-only model: remove the stripe SSM parameters (four x_proj, dt_proj, A, D and the stripe direction
            # weights), so they are not counted, not saved and not given to the optimizer. in_proj, conv, LayerNorm,
            # gate and out_proj stay: the window branch uses them.
            del self.x_proj_weight, self.dt_projs_weight, self.dt_projs_bias, self.A_logs, self.Ds, self.gating
        if window_scan not in SCANS:
            raise ValueError(f"window_scan must be one of {SCANS}, got '{window_scan}'")
        if window_shift_mode not in SHIFT_MODES:
            raise ValueError(f"window_shift_mode must be one of {SHIFT_MODES}, got '{window_shift_mode}'")
        if window_seq not in ("independent", "concat"):
            raise ValueError(f"window_seq must be 'independent' or 'concat', got '{window_seq}'")
        if window_proj not in ("shared", "separate"):
            raise ValueError(f"window_proj must be 'shared' or 'separate', got '{window_proj}'")
        self.window_branch = window_branch
        self.window_size = window_size
        self.window_scan = window_scan
        self.shifted = shifted
        self.window_shift_mode = window_shift_mode
        self.window_seq = window_seq
        self.window_proj = window_proj
        self.window_scan_seed = window_scan_seed
        self._idx_cache = {}                          # (H, W, device) -> scan indices, built on first use

        if window_branch:
            D, N, R, K = self.d_inner, self.d_state, self.dt_rank, self.K
            if window_proj == "separate":
                # Own input features for the window branch: Linear C -> D (x half only; the gate z stays shared)
                # and its own depth-wise 3x3 conv, same settings as VMM's in_proj / conv2d.
                self.win_in_proj = nn.Linear(d_model, D, bias=False)
                self.win_conv2d = nn.Conv2d(D, D, kernel_size=self.d_conv, padding=(self.d_conv - 1) // 2,
                                            groups=D, bias=True)
            # SSM parameters for the K window directions, initialised exactly like VMM's four stripe directions.
            # x_proj: default nn.Linear init, stacked into one K x (R + 2N) x D tensor
            self.win_x_proj_weight = nn.Parameter(
                torch.stack([nn.Linear(D, R + 2 * N, bias=False).weight.detach() for _ in range(K)], dim=0))
            # dt_proj: VMM's special init (weights uniform, bias so that softplus(bias) is in [0.001, 0.1])
            dts = [self.dt_init(R, D) for _ in range(K)]
            self.win_dt_projs_weight = nn.Parameter(torch.stack([t.weight.detach() for t in dts], dim=0))  # K x D x R
            self.win_dt_projs_bias = nn.Parameter(torch.stack([t.bias.detach() for t in dts], dim=0))      # K x D
            self.win_A_logs = self.A_log_init(N, D, copies=K, merge=True)                    # K*D x N
            self.win_Ds = self.D_init(D, copies=K, merge=True)                               # K*D
            # Direction weights for the K window scans: same module as the stripe branch's self.gating
            # (global average pool, grouped 1x1 conv over the K directions of each channel, sigmoid).
            self.win_gating = ShuffleAttn(in_features=K * D, out_features=K * D, group=D)
            if fusion == "router":
                # Router Linear D -> 2 as plain parameters (not nn.Linear: MaIRWin re-runs MaIR's _init_weights on every
                # nn.Linear, which would overwrite the zero start). Zero weight and bias -> logits 0 -> softmax 0.5 / 0.5.
                # Row 0 scores the stripe branch, row 1 the window branch. Named win_* so the checks count them with
                # the window branch.
                self.win_router_weight = nn.Parameter(torch.zeros(2, D))
                self.win_router_bias = nn.Parameter(torch.zeros(2))

    def _indices(self, H, W, device):
        """Scan / inverse indices (K x L each) for an H x W map, cached; built on the CPU once, moved to the device."""
        key = (H, W, str(device))
        if key not in self._idx_cache:
            scans, invs = [], []
            for cells in window_orders(self.window_size, self.window_scan, self.window_scan_seed,
                                       self.window_reverse):
                scan_idx, inv_idx, pads = map_scan_indices(H, W, self.window_size, cells, self.shifted,
                                                           self.window_shift_mode)
                scans.append(scan_idx)
                invs.append(inv_idx)
            self._idx_cache[key] = (torch.stack(scans).to(device), torch.stack(invs).to(device), pads)
        return self._idx_cache[key]

    def _router_map(self, H, W, device):
        """Which window every pixel of the padded map belongs to, on exactly the grid the window branch uses here.
        Returns (win_id: L long, counts: nW float = real (not padding) pixels per window, n_windows, pads); cached."""
        key = ("router", H, W, str(device))
        if key not in self._idx_cache:
            scan_idx, _, (top, bottom, left, right) = self._indices(H, W, device)
            first = scan_idx[0].cpu()                 # direction 0: window 0's w*w tokens, then window 1's, ...
            L, ww = first.numel(), self.window_size ** 2
            win_id = torch.empty(L, dtype=torch.long)
            win_id[first] = torch.arange(L) // ww     # the k-th token of the scan is in window k // (w*w)
            # 1 on real pixels, 0 on the zero padding: F.pad adds the padding around a map of ones
            valid = F.pad(torch.ones(1, 1, H, W), (left, right, top, bottom)).reshape(L)
            counts = torch.zeros(L // ww).index_add(0, win_id, valid)   # index_add: counts[win_id[p]] += valid[p]
            self._idx_cache[key] = (win_id.to(device), counts.clamp(min=1).to(device), L // ww,
                                    (top, bottom, left, right))
        return self._idx_cache[key]

    def forward_router(self, x):
        """Per-window branch weights from the features x: B x D x H x W -> B x 2 x H x W (w_s, w_w; sum 1)."""
        B, D, H, W = x.shape
        win_id, counts, nW, (top, bottom, left, right) = self._router_map(H, W, x.device)
        # 1. Average-pool every window (padding is zero and not counted).   B x D x Hp x Wp -> B x D x L -> B x D x nW
        xp = F.pad(x, (left, right, top, bottom)).reshape(B, D, -1)
        pooled = x.new_zeros(B, D, nW).index_add(2, win_id, xp) / counts   # sum over each window's pixels / count
        # 2. Linear D -> 2: one stripe score and one window score per window.   B x D x nW -> B x 2 x nW
        logits = torch.einsum("bdn,kd->bkn", pooled, self.win_router_weight) + self.win_router_bias.view(1, 2, 1)
        # 3. Softmax over the two scores.                                        B x 2 x nW
        wts = torch.softmax(logits, dim=1)
        if not self.training:                                              # keep statistics for the val log
            ws = wts[:, 0].detach().float()                                # stripe weight of every window
            st = torch.stack([ws.sum(), (ws * ws).sum(), ws.min(), ws.max()]).tolist()
            n = ws.numel()
            if self._rstats is None:
                self._rstats = [st[0], st[1], n, st[2], st[3]]
            else:
                r = self._rstats
                self._rstats = [r[0] + st[0], r[1] + st[1], r[2] + n, min(r[3], st[2]), max(r[4], st[3])]
        # 4. Each pixel takes its window's pair, then remove the padding.   B x 2 x nW -> B x 2 x L -> B x 2 x H x W
        pix = wts.index_select(2, win_id).view(B, 2, H + top + bottom, W + left + right)
        return pix[:, :, top:top + H, left:left + W]

    def pop_router_stats(self):
        """Mean / std / min / max of the stripe weight w_s over all windows seen in eval mode since the last call;
        None if the router did not run. Resets the statistics."""
        if self._rstats is None:
            return None
        sm, sq, n, lo, hi = self._rstats
        self._rstats = None
        mean = sm / n
        return {"mean": mean, "std": max(sq / n - mean * mean, 0.0) ** 0.5, "min": lo, "max": hi, "windows": n}

    def forward_window(self, x):
        """Window branch on the window features x: B x D x H x W -> K direction outputs B x K*D x H x W."""
        B, D, H, W = x.shape
        N, R, w, K = self.d_state, self.dt_rank, self.window_size, self.K
        scan_idx, inv_idx, (top, bottom, left, right) = self._indices(H, W, x.device)   # K x L, K x L

        # 1. Zero-pad to whole windows (bottom/right; plus w/2 at top/left for a shifted 'pad' block).  B x D x Hp x Wp
        xp = F.pad(x, (left, right, top, bottom))
        Hp, Wp = xp.shape[2], xp.shape[3]
        L = Hp * Wp
        # 2. Read the flat map in each of the K orders (index_select picks positions along the last dim).
        #    B x D x L -> B x D x K*L -> B x D x K x L -> B x K x D x L
        xs = xp.reshape(B, D, L).index_select(2, scan_idx.reshape(-1)).view(B, D, K, L).permute(0, 2, 1, 3)
        # 3. independent: every window its own sequence of w*w tokens.        (B * nW) x K x D x w*w
        if self.window_seq == "independent":
            nW = L // (w * w)
            xs = xs.reshape(B, K, D, nW, w * w).permute(0, 3, 1, 2, 4).reshape(B * nW, K, D, w * w)
        xs = xs.contiguous()
        Bb, l = xs.shape[0], xs.shape[3]
        # 4. Input-dependent SSM parameters per direction k, as in VMM: D -> (dt rank R, B: N, C: N), then dt: R -> D.
        x_dbl = torch.einsum("bkdl,kcd->bkcl", xs, self.win_x_proj_weight)            # Bb x K x (R+2N) x l
        dts, Bs, Cs = torch.split(x_dbl, [R, N, N], dim=2)                             # Bb x K x R|N|N x l
        dts = torch.einsum("bkrl,kdr->bkdl", dts, self.win_dt_projs_weight)             # Bb x K x D x l
        # 5. The selective scan (mamba_ssm CUDA kernel), K groups, like VMM.forward_core.
        out = self.selective_scan(
            xs.float().view(Bb, K * D, l), dts.float().contiguous().view(Bb, K * D, l),
            -torch.exp(self.win_A_logs.float()).view(-1, N),                            # A: K*D x N (negative)
            Bs.float().contiguous(), Cs.float().contiguous(),                           # Bb x K x N x l
            self.win_Ds.float().view(-1), z=None,
            delta_bias=self.win_dt_projs_bias.float().view(-1), delta_softplus=True, return_last_state=False,
        ).view(Bb, K, D, l)
        # 6. Undo step 3, put each direction's tokens back in map order, remove the padding.
        if self.window_seq == "independent":
            out = out.view(B, nW, K, D, w * w).permute(0, 2, 3, 1, 4).reshape(B, K, D, L)
        back = [out[:, k].index_select(2, inv_idx[k]) for k in range(K)]                # K tensors B x D x L
        y = torch.stack(back, dim=1).view(B, K * D, Hp, Wp)
        return y[:, :, top:top + H, left:left + W].contiguous()                         # B x K*D x H x W

    def forward(self, x, mair_ids, **kwargs):
        # Same as VMM.forward (MaIR), with step 4b added. x: B x H x W x C
        x_in = x
        xz = self.in_proj(x)                              # B x H x W x 2D
        x, z = xz.chunk(2, dim=-1)                        # x, z: B x H x W x D
        x = x.permute(0, 3, 1, 2).contiguous()            # B x D x H x W
        x = self.act(self.conv2d(x))                      # depth-wise 3x3 conv + SiLU
        y = 0.0                                           # stripe_branch false: nothing to add the window output to
        if self.stripe_branch:
            y = self.forward_core(x, mair_ids)            # four stripe scans: B x 4D x H x W
            assert y.dtype == torch.float32
            y = y * self.gating(y)                        # learned direction weights
            y1, y2, y3, y4 = torch.chunk(y, 4, dim=1)
            y = y1 + y2 + y3 + y4                         # y_S: B x D x H x W
        if self.window_branch:
            if self.window_proj == "separate":            # own features: Linear C -> D, 3x3 conv, SiLU
                xw = self.win_in_proj(x_in).permute(0, 3, 1, 2).contiguous()
                xw = self.act(self.win_conv2d(xw))
            else:
                xw = x                                    # shared: the stripe branch's features
            yw = self.forward_window(xw)                  # B x K*D x H x W
            yw = yw * self.win_gating(yw)                 # window direction weights
            yw = sum(torch.chunk(yw, self.K, dim=1))      # sum of the K directions: y_W, B x D x H x W
            if self.fusion == "router":
                r = self.forward_router(x)                # B x 2 x H x W: (w_s, w_w) of each pixel's window
                y = r[:, 0:1] * y + r[:, 1:2] * yw        # y = w_s * y_S + w_w * y_W (0:1 keeps the channel dim)
            else:
                y = y + yw                                # y = y_S + y_W   (window only: y = y_W)
        y = y.permute(0, 2, 3, 1).contiguous()            # B x H x W x D
        y = self.out_norm(y)
        y = y * F.silu(z)
        y = self.out_proj(y)                              # B x H x W x C
        if self.dropout is not None:
            y = self.dropout(y)
        return y


class MaIRWin(MaIR):
    """MaIR whose every block uses WindowVMM. All MaIR arguments work as before; window_* arguments are added."""

    def __init__(self, window_branch=True, window_size=8, window_scan="centre_out", window_shift=True,
                 window_shift_mode="roll", window_seq="independent", window_proj="shared", window_scan_seed=0,
                 stripe_branch=True, window_reverse=True, fusion="sum", block_layout="parallel", **kwargs):
        super().__init__(**kwargs)                        # builds MaIR exactly as the yml says
        if block_layout not in ("parallel", "alternate"):
            raise ValueError(f"block_layout must be 'parallel' or 'alternate', got '{block_layout}'")
        if block_layout == "alternate" and (fusion != "sum" or not stripe_branch or not window_branch):
            raise ValueError("block_layout: alternate needs fusion: sum and both stripe_branch and window_branch true "
                             "(each block then gets one of the two)")
        self.window_cfg = dict(window_branch=window_branch, window_size=window_size, window_scan=window_scan,
                               window_shift=window_shift, window_shift_mode=window_shift_mode,
                               window_seq=window_seq, window_proj=window_proj, window_scan_seed=window_scan_seed,
                               stripe_branch=stripe_branch, window_reverse=window_reverse, fusion=fusion,
                               block_layout=block_layout)
        self.block_types = []                             # per block: 'S' stripe, 'W' window, 'SW' both (+ "'" if shifted)
        i = 0                                             # global block index 0..23 over all groups
        # Replace the stripe module of every block (4 groups x 6 blocks) by a WindowVMM with the same sizes.
        for g, layer in enumerate(self.layers):
            for b, blk in enumerate(layer.residual_group.blocks):
                old = blk.self_attention
                if block_layout == "parallel":
                    use_s, use_w = stripe_branch, window_branch
                    shifted = blk.shift_size > 0          # odd blocks: MaIR shifts stripes, we shift windows
                else:
                    # alternate: even global index -> stripe-only, odd -> window-only. i // 2 counts the blocks of
                    # that type so far; every 2nd block of each type is shifted.
                    use_s, use_w = (i % 2 == 0), (i % 2 == 1)
                    shifted = (i // 2) % 2 == 1
                    # RMB.forward picks MaIR's shifted stripe indices when shift_size > 0 (mair_arch.py:382), so
                    # this one number sets the stripe shift of a stripe block (MaIR's value: scan_len // 2).
                    blk.shift_size = self.scan_len // 2 if (use_s and shifted) else 0
                blk.self_attention = WindowVMM(
                    d_model=old.d_model, d_state=old.d_state, expand=old.expand, dropout=0.,
                    input_resolution=old.input_resolution,
                    window_branch=use_w, window_size=window_size, window_scan=window_scan,
                    shifted=window_shift and shifted,
                    window_shift_mode=window_shift_mode, window_seq=window_seq, window_proj=window_proj,
                    window_scan_seed=window_scan_seed, stripe_branch=use_s,
                    window_reverse=window_reverse, fusion=fusion)
                blk.self_attention.block_name = f"g{g}b{b}"       # group g (0-3), block b (0-5)
                self.block_types.append(("S" if use_s else "") + ("W" if use_w else "") + ("'" if shifted else ""))
                i += 1
        self.apply(self._init_weights)                    # MaIR's init again, now covering the new modules


if "MaIRWin" not in ARCH_REGISTRY:                        # register once, even if this file is imported twice
    ARCH_REGISTRY.register(MaIRWin)
