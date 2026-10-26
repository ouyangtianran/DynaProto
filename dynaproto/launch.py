"""Run distributed training, then evaluate its final checkpoint on one GPU."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

COMPLETION_FILE = "training_complete.json"


def clean_process_environment(environment):
    """Start a new job without inheriting a distributed process identity."""
    distributed_keys = {
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "GROUP_RANK",
        "ROLE_RANK",
        "ROLE_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "NODE_RANK",
        "PL_IN_DDP_SUBPROCESS",
        "PL_TORCH_DISTRIBUTED_BACKEND",
        "DYNAPROTO_LOG_PATH",
    }
    return {
        key: value
        for key, value in environment.items()
        if key not in distributed_keys and not key.startswith("TORCHELASTIC_")
    }


def _read_completion(run_dir):
    marker = run_dir / COMPLETION_FILE
    if not marker.is_file():
        raise RuntimeError("Training exited without a completion record; final evaluation skipped.")
    completed = json.loads(marker.read_text())
    if completed["max_steps"] <= 0 or completed["global_step"] < completed["max_steps"]:
        raise RuntimeError("Training did not reach max_steps; final evaluation skipped.")
    checkpoint = Path(completed["checkpoint"]).resolve()
    expected_checkpoint = (run_dir / "checkpoints" / "final.ckpt").resolve()
    if checkpoint != expected_checkpoint or not checkpoint.is_file():
        raise RuntimeError("The completed training run has no valid final checkpoint.")
    config = Path(completed["config"]).resolve()
    if not config.is_file():
        raise RuntimeError("The completed training run has no saved final configuration.")
    return checkpoint, config


def main(args):
    if args.nproc_per_node < 1:
        raise ValueError("--nproc-per-node must be positive.")
    resume_from = Path(args.continue_from).expanduser().resolve() if args.continue_from else None
    run_dir = resume_from if resume_from and resume_from.is_dir() else Path(args.log_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / COMPLETION_FILE).unlink(missing_ok=True)
    environment = clean_process_environment(os.environ)
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--master_port",
        str(args.master_port),
        "--nnodes=1",
        f"--nproc_per_node={args.nproc_per_node}",
        "-m",
        "dynaproto.train",
        "--log-dir",
        str(run_dir),
        "--no-sub-logdirs",
    ]
    if resume_from:
        command.extend(["--continue", str(resume_from)])
    if args.data_dir:
        command.extend(["--data-dir", args.data_dir])
    if args.timeout:
        command.extend(["--timeout", args.timeout])
    command.extend(
        [
            args.config,
            "trainer.num_nodes=1",
            f"trainer.devices={args.nproc_per_node}",
            *args.config_overrides,
        ]
    )
    result = subprocess.run(command, env=environment, check=False)
    if result.returncode != 0:
        print("Training did not complete successfully; final evaluation skipped.", flush=True)
        return result.returncode

    checkpoint, config = _read_completion(run_dir)
    eval_environment = clean_process_environment(environment)
    visible_devices = eval_environment.get("CUDA_VISIBLE_DEVICES")
    if visible_devices:
        eval_environment["CUDA_VISIBLE_DEVICES"] = visible_devices.split(",")[0].strip()
    eval_dir = run_dir / "final_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_log = eval_dir / "output.log"
    eval_command = [
        sys.executable,
        "-m",
        "dynaproto.eval",
        "--log-dir",
        str(run_dir),
        "--config-file",
        str(config),
        "--checkpoint",
        str(checkpoint),
        "--output-dir",
        str(eval_dir),
        "--no-interactive",
    ]
    if args.data_dir:
        eval_command.extend(["--data-dir", args.data_dir])
    print(f"Training complete. Evaluating {checkpoint} on one GPU; log: {eval_log}", flush=True)
    with eval_log.open("w") as output:
        result = subprocess.run(
            eval_command,
            env=eval_environment,
            stdout=output,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode == 0:
        print(f"Final evaluation complete: {eval_dir}", flush=True)
    else:
        print(f"Final evaluation failed; see {eval_log}", flush=True)
    return result.returncode


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nproc-per-node", type=int, required=True)
    parser.add_argument("--master-port", type=int, default=29505)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--continue", dest="continue_from")
    parser.add_argument("--timeout")
    parser.add_argument("config")
    parser.add_argument("config_overrides", nargs="*")
    return parser


if __name__ == "__main__":
    sys.exit(main(make_parser().parse_args()))
