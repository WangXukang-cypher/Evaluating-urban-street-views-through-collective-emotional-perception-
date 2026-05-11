from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from emotion_vlm.config import load_config


def _normalize_overrides(overrides: list[str] | None) -> list[str]:
    return [] if overrides is None else [str(item) for item in overrides]


def _build_output_dir(root: str | None, name: str, explicit: str | None) -> str:
    if explicit:
        return explicit
    if root:
        return str(Path(root) / name)
    return str(Path("outputs") / name)


def _run(command: list[str]) -> None:
    print("[run]", " ".join(command))
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=str, required=True)
    parser.add_argument("--mode", type=str, default="all", choices=["train", "eval", "all"])
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--python", type=str, default=sys.executable)
    args = parser.parse_args()

    plan = load_config(args.plan)
    global_cfg = plan.get("global", {})
    eval_split = str(global_cfg.get("eval_split", "test"))
    output_root = global_cfg.get("output_root")
    checkpoint_name = str(global_cfg.get("checkpoint_name", "best.pt"))
    selected = None if not args.only else set(args.only)

    for experiment in plan.get("experiments", []):
        name = str(experiment["name"])
        if selected is not None and name not in selected:
            continue

        config_path = str(experiment["config"])
        output_dir = _build_output_dir(output_root, name, experiment.get("output_dir"))
        overrides = _normalize_overrides(experiment.get("overrides"))
        overrides = overrides + [f"output.dir={output_dir}"]
        checkpoint_path = str(Path(output_dir) / checkpoint_name)
        metrics_path = Path(output_dir) / f"{eval_split}_metrics.json"

        if args.mode in {"train", "all"}:
            if args.skip_existing and Path(checkpoint_path).exists():
                print(f"[skip] train {name}: {checkpoint_path} already exists.")
            else:
                command = [args.python, "train.py", "--config", config_path]
                if overrides:
                    command.extend(["--override", *overrides])
                _run(command)

        if args.mode in {"eval", "all"}:
            if args.skip_existing and metrics_path.exists():
                print(f"[skip] eval {name}: {metrics_path} already exists.")
            else:
                command = [
                    args.python,
                    "evaluate.py",
                    "--checkpoint",
                    checkpoint_path,
                    "--split",
                    eval_split,
                    "--output-dir",
                    output_dir,
                ]
                _run(command)


if __name__ == "__main__":
    main()
