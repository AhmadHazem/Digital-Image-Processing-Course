"""Train MaIR with its own training loop, but keep all outputs in this project, with optional early stopping.

MaIR's basicsr/trainF.py computes `root_path` from its own file location, so checkpoints and logs
would land inside the cloned 2025-CVPR-MaIR repo. This wrapper calls the same `train_pipeline`
with root_path = project root, so outputs go to ./experiments/<name>/ and ./tb_logger/<name>/.
Nothing in the MaIR code is changed.

Run from the project root (WSL, env smw):
  python scripts/train_mair.py -opt configs/smoke_MaIR_S_x4_AID.yml
Extra flags are MaIR's own: --auto_resume (continue from the latest .state), --force_yml key=value.

Early stopping (only if the yml has an `early_stopping:` block with `enabled: true`):
  1. After every validation, read the mean val metric (e.g. PSNR) that MaIR just computed.
  2. If it beats the best so far, save the weights as experiments/<name>/models/net_g_best.pth.
  3. If it beat the best by more than `min_delta`, reset the "no improvement" counter to 0; otherwise add 1.
  4. If the counter reaches `patience` and we are past `start_iter`, save net_g_latest.pth and stop.
  The counter and the best value are written to experiments/<name>/early_stopping.json after every
  validation, so a resumed run (--auto_resume, e.g. a new Kaggle session) continues counting.
"""
import json
import os
import sys

# Project root = parent of scripts/. Put MaIR's repo first on the import path so `import basicsr`
# loads MaIR's bundled copy of BasicSR (with the MaIR network registered), not any other basicsr.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "2025-CVPR-MaIR"))

import basicsr.trainF as trainF  # noqa: E402  (import after the path is set)
from basicsr.trainF import train_pipeline  # noqa: E402
from basicsr.utils import MessageLogger, get_root_logger  # noqa: E402
import mlflow_tracking  # noqa: E402  (scripts/mlflow_tracking.py, same folder as this file)
from basicsr.utils.registry import ARCH_REGISTRY  # noqa: E402
from basicsr.archs.mair_arch import MaIR  # noqa: E402
from basicsr.models.base_model import BaseModel  # noqa: E402

# Upstream bug (MaIR commit 07d58af): the `@ARCH_REGISTRY.register()` line above `class MaIR` in
# basicsr/archs/mair_arch.py is commented out, so build_network() cannot find 'MaIR' by name.
# ARCH_REGISTRY is a dict from name -> class; register(MaIR) adds the entry under the class name 'MaIR'.
# We register it here instead of editing the official repo. The check avoids a double-registration error.
if "MaIR" not in ARCH_REGISTRY:
    ARCH_REGISTRY.register(MaIR)

# Our own architectures (smw/, project root on the path). Importing the module registers `MaIRWin`
# (MaIR + window branch) in ARCH_REGISTRY, so a yml can say `network_g: type: MaIRWin`.
sys.path.append(PROJECT_ROOT)
import smw.mairwin_arch  # noqa: E402,F401


class EarlyStop(Exception):
    """Raised from inside validation to leave MaIR's training loop cleanly."""


class EarlyStopping:
    """Keeps the best val metric and counts validations without a real improvement."""

    def __init__(self, cfg, state_path):
        self.metric = cfg.get("metric", "psnr")          # key in the yml's val.metrics block
        self.mode = cfg.get("mode", "max")               # "max" for PSNR/SSIM (higher is better)
        self.patience = int(cfg.get("patience", 10))     # validations without improvement before stopping
        self.min_delta = float(cfg.get("min_delta", 0.0))  # smaller gains (e.g. dB) do not reset the counter
        self.start_iter = int(cfg.get("start_iter", 0))  # never stop before this iteration
        self.state_path = state_path
        self.best = None
        self.best_iter = None
        self.bad_count = 0
        # Resume: reload the counter and best value saved by an earlier session of the same run.
        if os.path.exists(state_path):
            with open(state_path) as fh:
                saved = json.load(fh)
            self.best, self.best_iter, self.bad_count = saved["best"], saved["best_iter"], saved["bad_count"]

    def is_better(self, value, margin):
        """True if `value` beats the best by more than `margin` (in the right direction)."""
        if self.best is None:
            return True
        if self.mode == "max":
            return value > self.best + margin
        return value < self.best - margin

    def update(self, value, current_iter):
        """Record one validation result. Returns (new_best, should_stop)."""
        new_best = self.is_better(value, 0.0)            # any gain -> save the best weights
        real_gain = self.is_better(value, self.min_delta)  # gain above min_delta -> reset the counter
        if real_gain:
            self.bad_count = 0
        else:
            self.bad_count += 1
        if new_best:
            self.best, self.best_iter = value, current_iter
        with open(self.state_path, "w") as fh:
            json.dump({"metric": self.metric, "best": self.best, "best_iter": self.best_iter,
                       "bad_count": self.bad_count, "patience": self.patience,
                       "last_value": value, "last_iter": current_iter}, fh, indent=2)
        should_stop = self.bad_count >= self.patience and current_iter >= self.start_iter
        return new_best, should_stop


# Keep a reference to MaIR's own validation method, then replace it with a version that runs it
# and afterwards applies early stopping. Assigning to BaseModel.validation changes the method for
# every model class (MambaIRModel inherits it), without editing MaIR's files.
_original_validation = BaseModel.validation


def log_router_weights(model, current_iter):
    """After a validation: stripe weight w_s of the router in every block (fusion: router only; w_w = 1 - w_s).
    Every WindowVMM with a router collected mean/std/min/max of w_s over all val windows during the validation
    (smw/mairwin_arch.py, pop_router_stats). Written to the console log, to MLflow (router/<block>_ws_mean, ...) and
    appended as one JSON line per validation to experiments/<name>/router_weights.jsonl (for the density test)."""
    net = model.get_bare_model(model.net_g)            # unwrap DataParallel / DDP if present
    blocks = {}
    for m in net.modules():                            # every sub-module of the network
        if hasattr(m, "pop_router_stats"):
            st = m.pop_router_stats()                  # None if this block has no router
            if st is not None:
                blocks[m.block_name] = st
    if not blocks:
        return
    means = [st["mean"] for st in blocks.values()]
    overall = sum(means) / len(means)
    get_root_logger().info(
        f"[router] iter {current_iter}: mean w_s over blocks {overall:.4f} (w_w {1 - overall:.4f}); per block "
        + " ".join(f"{k}:{st['mean']:.3f}+-{st['std']:.3f}" for k, st in blocks.items()))
    metrics = {"router/ws_mean": overall}
    for k, st in blocks.items():
        metrics[f"router/{k}_ws_mean"] = st["mean"]
        metrics[f"router/{k}_ws_std"] = st["std"]
    mlflow_tracking.log_metrics(metrics, current_iter)
    path = os.path.join(model.opt["path"]["experiments_root"], "router_weights.jsonl")
    with open(path, "a") as f:                         # "a": append one line per validation
        f.write(json.dumps({"iter": int(current_iter), "ws_mean": overall, "blocks": blocks}) + "\n")


def validation_with_early_stopping(self, dataloader, current_iter, tb_logger, save_img=False):
    _original_validation(self, dataloader, current_iter, tb_logger, save_img)  # MaIR computes the metrics
    # MaIR's own best-so-far PSNR for this val set (None if PSNR is not among the val metrics)
    best = getattr(self, "best_metric_results", {}).get(dataloader.dataset.opt["name"], {}).get("psnr", {}).get("val")
    mlflow_tracking.log_val(self.metric_results, current_iter, best)              # val/psnr, val/ssim -> MLflow
    log_router_weights(self, current_iter)             # only does something for fusion: router
    cfg = self.opt.get("early_stopping")
    if not cfg or not cfg.get("enabled", False) or not self.opt.get("is_train", False):
        return
    if not hasattr(self, "_early_stopping"):           # created once, on the first validation
        state_path = os.path.join(self.opt["path"]["experiments_root"], "early_stopping.json")
        self._early_stopping = EarlyStopping(cfg, state_path)
    es = self._early_stopping
    value = float(self.metric_results[es.metric])      # mean val metric MaIR just computed
    new_best, should_stop = es.update(value, current_iter)
    logger = get_root_logger()
    if new_best:
        self.save_network(self.net_g, "net_g", "best")  # -> models/net_g_best.pth
        logger.info(f"[early stopping] new best {es.metric} {value:.4f} @ {current_iter}, saved net_g_best.pth")
    logger.info(f"[early stopping] {es.metric} {value:.4f}, best {es.best:.4f} @ {es.best_iter}, "
                f"no-improvement count {es.bad_count}/{es.patience}")
    # `stop: false` in the yml keeps the best-on-val tracking and net_g_best.pth, but never ends the run early, so
    # every run trains the full schedule (fixed length for fair ablations; experiments.md ES-sim).
    if should_stop and cfg.get("stop", True):
        self.save_network(self.net_g, "net_g", -1)       # -1 -> models/net_g_latest.pth
        raise EarlyStop(f"no {es.metric} gain > {es.min_delta} for {es.patience} validations; "
                        f"best {es.best:.4f} @ iter {es.best_iter}, stopped @ iter {current_iter}")


BaseModel.validation = validation_with_early_stopping


# --- MLflow hooks -------------------------------------------------------------------------------
# (a) train_pipeline calls build_model(opt) once, after the experiment folders exist. trainF looks the
#     name up in its own module at call time, so replacing trainF.build_model lets us start the MLflow
#     run there with the full config, and keep `opt` for the end of the run.
_original_build_model = trainF.build_model
_run_opt = {}


def build_model_with_mlflow(opt):
    model = _original_build_model(opt)
    _run_opt["opt"] = opt
    mlflow_tracking.start(opt, model)
    return model


trainF.build_model = build_model_with_mlflow

# (b) MessageLogger.__call__ gets the loss / lr / timing dict every print_freq iterations. It pops keys
#     out of the dict, so we pass MLflow a copy first, then let MaIR print and write TensorBoard as usual.
_original_msg_call = MessageLogger.__call__


def msg_call_with_mlflow(self, log_vars):
    mlflow_tracking.log_train(dict(log_vars))
    _original_msg_call(self, log_vars)


MessageLogger.__call__ = msg_call_with_mlflow


if __name__ == "__main__":
    # Relative paths in the yml (dataroot_*) are resolved from the current folder, so run from the project root.
    os.chdir(PROJECT_ROOT)
    status, reason = "FINISHED", "completed total_iter"
    try:
        train_pipeline(PROJECT_ROOT)   # parses -opt / --auto_resume from sys.argv, exactly like trainF.py
    except EarlyStop as stop:
        reason = f"early stopping: {stop}"
        get_root_logger().info(f"[early stopping] stopped: {stop}")
    except KeyboardInterrupt:
        status, reason = "KILLED", "interrupted (Ctrl+C)"
        raise
    except Exception as err:
        status, reason = "FAILED", f"{type(err).__name__}: {err}"[:500]
        raise
    finally:
        # Upload the run's files and close the MLflow run, whatever happened above.
        if "opt" in _run_opt:
            mlflow_tracking.finish(_run_opt["opt"], status, reason)
