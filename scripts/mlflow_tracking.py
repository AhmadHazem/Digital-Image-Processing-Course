"""Log MaIR training to MLflow without editing MaIR's code.

What gets logged (one MLflow run per experiment name in the yml):
  - params:    the whole yml, flattened (e.g. train.optim_g.lr = 0.0002), plus model size
  - tags:      MaIR commit, GPU, torch / CUDA / mamba_ssm versions, split seed, stop reason
  - metrics:   every print_freq iterations: train/l_pix, train/lr, train/iter_time, train/data_time, epoch
               every validation: val/psnr, val/ssim, val/best_psnr (step = iteration)
  - artifacts: at the end: the yml, train log, early_stopping.json, net_g_best.pth, net_g_latest.pth,
               dataset manifest and split lists, requirements.txt

Where it is stored: by default a local folder ./mlruns in the project (MLflow's "file store"; one folder
per run, so a run done on Kaggle/Colab can be copied back by copying its folder). Override with
`mlflow.tracking_uri` in the yml or the MLFLOW_TRACKING_URI environment variable.
View it with:  mlflow ui --backend-store-uri ./mlruns   then open http://127.0.0.1:5000

Resuming (--auto_resume) continues the same MLflow run: its id is saved in experiments/<name>/mlflow_run_id.txt.
"""
import os
import subprocess

import mlflow   # MLflow client: start_run / log_param(s) / log_metric(s) / log_artifact / set_tag(s) / end_run
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_EXPERIMENT = "StripeMeetsWindow-AID-x4"

# Keys of the yml we do not log as params (machine-specific paths and multi-GPU plumbing).
SKIP_PREFIXES = ("path.", "dist_params.", "root_path", "rank", "world_size", "dist", "auto_resume")

_active = {"on": False}   # module-level switch, so the hooks do nothing when MLflow is disabled


def enabled():
    return _active["on"]


def flatten(d, prefix=""):
    """{'a': {'b': 1}} -> {'a.b': 1}. Plain recursive loop over nested dicts."""
    out = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, name + "."))
        else:
            out[name] = value
    return out


def _git_commit(folder):
    """Short commit hash of a git repo, or 'unknown'. subprocess.run executes the git command."""
    try:
        res = subprocess.run(["git", "-C", folder, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return res.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def start(opt, model):
    """Start (or resume) the MLflow run. Called once, right after MaIR builds the model."""
    cfg = opt.get("mlflow", {}) or {}
    if not cfg.get("enabled", True):
        return
    # 1. Where to store runs: yml > environment variable > ./mlruns in the project.
    if cfg.get("tracking_uri"):
        mlflow.set_tracking_uri(cfg["tracking_uri"])
    elif not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("file://" + os.path.join(PROJECT_ROOT, "mlruns"))
    mlflow.set_experiment(cfg.get("experiment", DEFAULT_EXPERIMENT))   # creates it if it does not exist

    # 2. New run, or continue the run of an interrupted training (its id was saved on the first start).
    id_file = os.path.join(opt["path"]["experiments_root"], "mlflow_run_id.txt")
    resuming = bool(opt["path"].get("resume_state")) and os.path.exists(id_file)
    if resuming:
        with open(id_file) as fh:
            mlflow.start_run(run_id=fh.read().strip())
    else:
        run = mlflow.start_run(run_name=opt["name"])
        with open(id_file, "w") as fh:
            fh.write(run.info.run_id)
    _active["on"] = True

    # 3. Params: the flattened yml (only on a new run; MLflow refuses to overwrite a param value).
    if not resuming:
        params = {}
        for k, v in flatten(opt).items():
            if k.startswith(SKIP_PREFIXES):
                continue
            params[k] = str(v)[:500]
        net = model.get_bare_model(model.net_g)
        params["model.n_params"] = sum(p.numel() for p in net.parameters())
        items = list(params.items())
        for i in range(0, len(items), 100):              # log_params accepts at most 100 params per call
            mlflow.log_params(dict(items[i:i + 100]))

    # 4. Tags: what code and machine produced this run.
    import mamba_ssm
    mlflow.set_tags({
        "mair_commit": _git_commit(os.path.join(PROJECT_ROOT, "2025-CVPR-MaIR")),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
        "mamba_ssm": mamba_ssm.__version__,
        "dataset": "AID_SR (dataset/AID_SR/manifest.json)",
        "split_seed": "0",
        "train_seed": str(opt.get("manual_seed")),
        "resumed": str(resuming),
    })


def log_train(log_vars):
    """Called with MaIR's log dict every print_freq iterations (before MaIR pops its keys)."""
    if not enabled():
        return
    step = int(log_vars["iter"])
    metrics = {"epoch": float(log_vars["epoch"]), "train/lr": float(log_vars["lrs"][0])}
    if "time" in log_vars:
        metrics["train/iter_time"] = float(log_vars["time"])
        metrics["train/data_time"] = float(log_vars["data_time"])
    for k, v in log_vars.items():                      # the losses, e.g. l_pix
        if k.startswith("l_"):
            metrics[f"train/{k}"] = float(v)
    mlflow.log_metrics(metrics, step=step)


def log_val(metric_results, current_iter, best=None):
    """Called after every validation with MaIR's mean val metrics."""
    if not enabled():
        return
    metrics = {f"val/{k}": float(v) for k, v in metric_results.items()}
    if best is not None:
        metrics["val/best_psnr"] = float(best)
    mlflow.log_metrics(metrics, step=int(current_iter))


def log_metrics(metrics, step):
    """Any dict name -> number at one step (e.g. the router weights after a validation)."""
    if not enabled():
        return
    mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=int(step))


def finish(opt, status, stop_reason):
    """Log the files of the run and close it. status: FINISHED, FAILED or KILLED."""
    if not enabled():
        return
    mlflow.set_tag("stop_reason", stop_reason)
    exp_root = opt["path"]["experiments_root"]
    files = []
    for name in sorted(os.listdir(exp_root)):          # yml copy, early_stopping.json, run id
        if name.endswith((".yml", ".json")):
            files.append((os.path.join(exp_root, name), "config"))
    for name in sorted(os.listdir(opt["path"]["log"])):  # train_*.log
        if name.endswith(".log"):
            files.append((os.path.join(opt["path"]["log"], name), "logs"))
    for name in ("net_g_best.pth", "net_g_latest.pth"):  # weights only (about 5.5 MB each)
        files.append((os.path.join(opt["path"]["models"], name), "models"))
    data_root = os.path.join(PROJECT_ROOT, "dataset", "AID_SR")
    files.append((os.path.join(data_root, "manifest.json"), "data"))
    for split in ("train", "val", "test"):
        files.append((os.path.join(data_root, "splits", f"{split}.txt"), "data/splits"))
    files.append((os.path.join(PROJECT_ROOT, "requirements.txt"), "env"))
    for path, folder in files:
        if os.path.exists(path):
            mlflow.log_artifact(path, artifact_path=folder)   # copies the file into the run's artifact store
    mlflow.end_run(status=status)
    _active["on"] = False
