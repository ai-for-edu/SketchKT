#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import fcntl
import importlib.machinery
import json
import os
import sys
import types
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:2")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import torch
from sklearn.exceptions import UndefinedMetricWarning
from torch.optim import Adam, SGD
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tkt.pykt_feature_settings import FEATURE_SETTING_MAP
from tkt.resource_fingerprints import fingerprint_path


DEFAULT_PYKT_ROOT = Path(os.environ.get("PYKT_ROOT", "./third_party/pykt-toolkit"))
DEFAULT_CLIP_MODEL = os.environ.get("CLIP_MODEL_PATH", "openai/clip-vit-base-patch32")
ATTENTION_BATCH64 = {
    "dkvmn",
    "deep_irt",
    "sakt",
    "saint",
    "saint++",
    "akt",
    "robustkt",
    "folibikt",
    "atkt",
    "atktfix",
    "lpkt",
    "skvmn",
    "dimkt",
    "simplekt",
    "stablekt",
    "datakt",
    "sparsekt",
    "mtkt",
}

MODEL_BATCH_SIZE_OVERRIDES: dict[str, int] = {
    # SKVMN is iteration-bound rather than memory-bound on A800 80GB;
    # a much larger batch dramatically reduces epoch wall-clock.
    "skvmn": 1024,
}

FALLBACK_MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "simplekt": {
        "d_model": 256,
        "d_ff": 256,
        "dropout": 0.1,
        "final_fc_dim": 256,
        "final_fc_dim2": 256,
        "num_attn_heads": 4,
        "n_blocks": 2,
        "learning_rate": 1e-4,
    },
    "stablekt": {
        "d_model": 256,
        "d_ff": 256,
        "dropout": 0.05,
        "final_fc_dim": 256,
        "final_fc_dim2": 256,
        "num_attn_heads": 8,
        "n_blocks": 4,
        "r": 0.5,
        "gamma": 0.7,
        "learning_rate": 1e-4,
    },
    "robustkt": {
        "d_model": 256,
        "d_ff": 512,
        "dropout": 0.2,
        "num_attn_heads": 8,
        "n_blocks": 4,
        "ks": 5,
        "learning_rate": 1e-4,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one feature-aware pyKT baseline on the selected subset export.")
    parser.add_argument("--manifest-path", type=Path)
    parser.add_argument("--manifest-index", type=int)
    parser.add_argument("--export-root", type=Path)
    parser.add_argument("--row-sidecar-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-alias", type=str)
    parser.add_argument("--model-name", type=str)
    parser.add_argument("--feature-setting", type=str)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--control-mode", type=str, default="strict_target_scratch_missing")
    parser.add_argument("--permute-seed", type=int, default=42)
    parser.add_argument("--question-embedding-cache", type=Path)
    parser.add_argument("--image-embedding-cache", type=Path)
    parser.add_argument("--state-source", type=str, default="none")
    parser.add_argument("--state-feature-dir", type=Path)
    parser.add_argument("--think-source", type=str, default="none")
    parser.add_argument("--think-text-jsonl", type=Path)
    parser.add_argument("--think-text-cache", type=Path)
    parser.add_argument("--clip-model-name-or-path", type=str, default=DEFAULT_CLIP_MODEL)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--num-epochs", type=int, default=50)
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--adapter-dropout", type=float, default=0.1)
    parser.add_argument("--feature-fusion", choices=("additive", "concat"), default="additive")
    parser.add_argument(
        "--fixed-scratch-feature-space",
        action="store_true",
        help="Always instantiate Image/State/Think slots; inactive modalities use learned missing vectors.",
    )
    parser.add_argument("--dataset-name", default="sketchkt_selected")
    parser.add_argument("--pykt-root", type=Path, default=DEFAULT_PYKT_ROOT)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--think-text-batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-refresh-cache", action="store_true")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--save-valid-predictions", action="store_true")
    parser.add_argument(
        "--evaluation-scope",
        choices=("valid_and_test", "valid_only"),
        default="valid_and_test",
        help="Use valid_only during subset discovery so the held-out test metrics remain unopened.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_manifest_row(path: Path, index: int) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i != index:
                continue
            return json.loads(line)
    raise IndexError(f"Manifest index out of range: {index}")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_resource_fingerprints(
    *,
    export_root: Path,
    question_cache_path: Path | None,
    image_cache_path: Path | None,
    state_cache_root: Path | None,
    think_text_jsonl: Path | None,
    think_cache_path: Path | None,
) -> dict[str, Any]:
    return {
        "export_metadata": fingerprint_path(export_root / "feature_sidecars" / "metadata.json"),
        "question_embedding_cache": fingerprint_path(question_cache_path),
        "image_embedding_cache": fingerprint_path(image_cache_path),
        "state_feature_dir": fingerprint_path(state_cache_root),
        "think_text_jsonl": fingerprint_path(think_text_jsonl),
        "think_text_cache": fingerprint_path(think_cache_path),
    }


def resolve_args(args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if args.manifest_path is not None:
        if args.manifest_index is None:
            raise ValueError("--manifest-index is required with --manifest-path")
        payload.update(load_manifest_row(args.manifest_path, args.manifest_index))

    export_root_raw = payload.get("export_root") or args.export_root
    row_sidecar_root_raw = payload.get("row_sidecar_root") or args.row_sidecar_root
    output_dir_raw = payload.get("output_dir") or args.output_dir
    model_name = str(payload.get("pykt_model_name") or args.model_name or "")
    model_alias = str(payload.get("model") or args.model_alias or model_name)
    feature_setting = str(payload.get("feature_setting") or args.feature_setting or "")
    if export_root_raw is None:
        raise ValueError("export_root is required")
    if row_sidecar_root_raw is None:
        row_sidecar_root_raw = Path(export_root_raw) / "feature_sidecars"
    if output_dir_raw is None:
        raise ValueError("output_dir is required")
    if not model_name:
        raise ValueError("model_name is required")
    if not feature_setting:
        raise ValueError("feature_setting is required")

    export_root = Path(export_root_raw)
    row_sidecar_root = Path(row_sidecar_root_raw)
    output_dir = Path(output_dir_raw)

    question_embedding_cache = payload.get("question_embedding_cache") or args.question_embedding_cache
    image_embedding_cache = payload.get("image_embedding_cache") or args.image_embedding_cache
    state_feature_dir = payload.get("state_feature_dir") or args.state_feature_dir
    think_text_jsonl = payload.get("think_text_jsonl") or args.think_text_jsonl
    think_text_cache = payload.get("think_text_embedding_cache") or args.think_text_cache
    feature_fusion = str(payload.get("feature_fusion") or args.feature_fusion)
    if feature_fusion not in {"additive", "concat"}:
        raise ValueError(f"Unsupported feature fusion: {feature_fusion}")
    fixed_scratch_feature_space = (
        bool(payload["fixed_scratch_feature_space"])
        if "fixed_scratch_feature_space" in payload
        else bool(args.fixed_scratch_feature_space)
    )

    return {
        "manifest_row": payload or None,
        "export_root": export_root,
        "row_sidecar_root": row_sidecar_root,
        "output_dir": output_dir,
        "model_alias": model_alias,
        "model_name": model_name,
        "feature_setting": feature_setting,
        "seed": int(payload.get("seed") or args.seed),
        "control_mode": str(payload.get("control_mode") or args.control_mode),
        "permute_seed": int(payload.get("permute_seed") or args.permute_seed),
        "question_embedding_cache": Path(question_embedding_cache) if question_embedding_cache else None,
        "image_embedding_cache": Path(image_embedding_cache) if image_embedding_cache else None,
        "state_source": str(payload.get("state_source") or args.state_source),
        "state_feature_dir": Path(state_feature_dir) if state_feature_dir else None,
        "think_source": str(payload.get("think_source") or args.think_source),
        "think_text_jsonl": Path(think_text_jsonl) if think_text_jsonl else None,
        "think_text_cache": Path(think_text_cache) if think_text_cache else None,
        "feature_fusion": feature_fusion,
        "fixed_scratch_feature_space": fixed_scratch_feature_space,
    }


def best_metric_key(metrics: dict[str, Any]) -> tuple[float, float, float, float]:
    bacc = float(metrics["balanced_acc"]) if metrics.get("balanced_acc") is not None else -1.0
    acc = float(metrics["acc"]) if metrics.get("acc") is not None else -1.0
    auc = float(metrics["auc"]) if metrics.get("auc") is not None else -1.0
    loss = -float(metrics["loss"]) if metrics.get("loss") is not None else float("-inf")
    return (bacc, acc, auc, loss)


def try_acquire_output_lock(output_dir: Path):
    lock_path = output_dir / ".runner.lock"
    lock_file = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock_file.close()
        return None
    return lock_file


def main() -> None:
    args = parse_args()
    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
    torch.set_num_threads(1)

    try:
        import matplotlib.pyplot  # noqa: F401
    except Exception:
        matplotlib_stub = types.ModuleType("matplotlib")
        pyplot_stub = types.ModuleType("matplotlib.pyplot")
        ticker_stub = types.ModuleType("matplotlib.ticker")
        matplotlib_stub.__path__ = []  # type: ignore[attr-defined]
        matplotlib_stub.__spec__ = importlib.machinery.ModuleSpec("matplotlib", loader=None, is_package=True)
        pyplot_stub.__spec__ = importlib.machinery.ModuleSpec("matplotlib.pyplot", loader=None)
        ticker_stub.__spec__ = importlib.machinery.ModuleSpec("matplotlib.ticker", loader=None)
        matplotlib_stub.pyplot = pyplot_stub
        matplotlib_stub.ticker = ticker_stub
        sys.modules.setdefault("matplotlib", matplotlib_stub)
        sys.modules.setdefault("matplotlib.pyplot", pyplot_stub)
        sys.modules.setdefault("matplotlib.ticker", ticker_stub)

    resolved = resolve_args(args)
    feature_spec = FEATURE_SETTING_MAP[resolved["feature_setting"]]
    output_dir = resolved["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_handle = try_acquire_output_lock(output_dir)
    if lock_handle is None:
        print(f"[skip-locked-python] output_dir locked at {output_dir}")
        return

    provisional_started_at = datetime.now().isoformat(timespec="seconds")
    provisional_config = {
        "model": resolved["model_alias"],
        "pykt_model_name": resolved["model_name"],
        "feature_setting": resolved["feature_setting"],
        "feature_setting_spec": {
            "use_question_text": feature_spec.use_question_text,
            "use_image": feature_spec.use_image,
            "state_source": feature_spec.state_source,
            "think_source": feature_spec.think_source,
        },
        "seed": resolved["seed"],
        "fold": args.fold,
        "control_mode": resolved["control_mode"],
        "permute_seed": resolved["permute_seed"],
        "fixed_scratch_feature_space": resolved["fixed_scratch_feature_space"],
        "export_root": resolved["export_root"].as_posix(),
        "row_sidecar_root": resolved["row_sidecar_root"].as_posix(),
        "output_dir": output_dir.as_posix(),
        "manifest_row": resolved["manifest_row"],
        "run_status": "starting",
        "started_at": provisional_started_at,
        "pid": os.getpid(),
    }

    try:
        if (output_dir / "final_report.json").exists():
            print(f"[skip-final-after-python-lock] final_report exists at {output_dir}")
            return
        write_json(output_dir / "config.json", provisional_config)

        pykt_root = args.pykt_root.resolve()
        if not pykt_root.exists():
            raise FileNotFoundError(pykt_root)
        if pykt_root.as_posix() not in sys.path:
            sys.path.insert(0, pykt_root.as_posix())

        from pykt.models import init_model
        from pykt.utils import set_seed

        from tkt.pykt_feature_adapter import (
            EmbeddingCache,
            FeatureAwarePyKTModel,
            FeatureResources,
            SPLITS,
            THINK_TEXT_CACHE_NAME,
            StateFeatureCache,
            build_clip_text_embedding_cache,
            build_feature_datasets,
            collect_selected_feature_predictions,
            evaluate_feature_model,
            load_json as adapter_load_json,
            train_one_epoch_feature_model,
        )

        export_root = resolved["export_root"]
        export_pykt_dir = export_root / "pykt"
        data_config_path = export_pykt_dir / "data_config_sketchkt_selected.json"
        kt_config_path = pykt_root / "configs" / "kt_config.json"
        if not data_config_path.exists():
            raise FileNotFoundError(data_config_path)
        if not kt_config_path.exists():
            raise FileNotFoundError(kt_config_path)

        data_config_all = adapter_load_json(data_config_path)
        data_config = copy.deepcopy(data_config_all[args.dataset_name])
        data_config.setdefault("emb_path", "")
        kt_config = adapter_load_json(kt_config_path)
        train_config = copy.deepcopy(kt_config["train_config"])
        model_config = copy.deepcopy(kt_config.get(resolved["model_name"]) or FALLBACK_MODEL_CONFIGS.get(resolved["model_name"]))
        if model_config is None:
            raise KeyError(f"{resolved['model_name']} not found in {kt_config_path}")
        train_config["num_epochs"] = int(args.num_epochs)
        learning_rate = float(args.learning_rate if args.learning_rate is not None else model_config.pop("learning_rate", 1e-3))
        if args.batch_size is not None:
            train_config["batch_size"] = int(args.batch_size)
        elif resolved["model_name"] in MODEL_BATCH_SIZE_OVERRIDES:
            train_config["batch_size"] = int(MODEL_BATCH_SIZE_OVERRIDES[resolved["model_name"]])
        elif resolved["model_name"] in ATTENTION_BATCH64:
            train_config["batch_size"] = min(int(train_config.get("batch_size", 256)), 64)
        if "maxlen" in data_config:
            train_config["seq_len"] = data_config["maxlen"]
        if resolved["model_name"] in {"saint", "sakt", "simplekt", "stablekt"}:
            model_config["seq_len"] = int(train_config.get("seq_len", 200))

        feature_root = export_root / "feature_sidecars"
        question_cache_path = resolved["question_embedding_cache"] if feature_spec.use_question_text else None
        image_cache_path = resolved["image_embedding_cache"] if feature_spec.use_image else None
        state_cache_root = resolved["state_feature_dir"] if feature_spec.uses_state else None
        think_cache_path = None
        if feature_spec.uses_think_text:
            if resolved["think_text_cache"] is not None:
                think_cache_path = resolved["think_text_cache"]
            else:
                think_cache_path = feature_root / THINK_TEXT_CACHE_NAME
            if not think_cache_path.exists():
                if resolved["think_text_jsonl"] is None:
                    raise ValueError("think_text_jsonl is required when think text is enabled and cache is missing")
                build_clip_text_embedding_cache(
                    input_jsonl=resolved["think_text_jsonl"],
                    output_cache=think_cache_path,
                    clip_model_name_or_path=args.clip_model_name_or_path,
                    batch_size=args.think_text_batch_size,
                    device=args.device,
                )

        if resolved["fixed_scratch_feature_space"]:
            # Keep architecture and parameter count identical across every
            # scratch ablation. The feature setting only controls which slots
            # expose real historical values; the rest use learned missing vectors.
            image_cache_path = resolved["image_embedding_cache"] or (
                feature_root / "masked_scratch_image_embeddings_selected.pt"
            )
            state_cache_root = resolved["state_feature_dir"] or (feature_root / "pvkt9_kc_state")
            think_cache_path = resolved["think_text_cache"] or (feature_root / THINK_TEXT_CACHE_NAME)
            missing_resources = [
                path
                for path in (image_cache_path, state_cache_root, think_cache_path)
                if not path.exists()
            ]
            if missing_resources:
                raise FileNotFoundError(
                    "--fixed-scratch-feature-space requires all Image/State/Think resources: "
                    + ", ".join(path.as_posix() for path in missing_resources)
                )

        resources = FeatureResources(
            question=EmbeddingCache(question_cache_path),
            image=EmbeddingCache(image_cache_path),
            state=StateFeatureCache(state_cache_root),
            think=EmbeddingCache(think_cache_path),
        )

        set_seed(resolved["seed"])
        datasets, dataset_meta = build_feature_datasets(
            pykt_root=pykt_root,
            export_root=export_root,
            row_sidecar_root=resolved["row_sidecar_root"],
            resources=resources,
            dataset_name=args.dataset_name,
            fold=args.fold,
            refresh_cache=not args.no_refresh_cache,
            splits=("train", "valid") if args.evaluation_scope == "valid_only" else SPLITS,
            control_mode=resolved["control_mode"],
            permute_seed=resolved["permute_seed"],
        )
        loaders = {
            "train": DataLoader(datasets["train"], batch_size=int(train_config["batch_size"]), shuffle=True, num_workers=args.num_workers),
            "valid": DataLoader(datasets["valid"], batch_size=int(train_config["batch_size"]), shuffle=False, num_workers=args.num_workers),
        }
        if args.evaluation_scope == "valid_and_test":
            loaders["test"] = DataLoader(
                datasets["test"],
                batch_size=int(train_config["batch_size"]),
                shuffle=False,
                num_workers=args.num_workers,
            )

        base_model = init_model(resolved["model_name"], model_config, data_config, "qid")
        if base_model is None:
            raise RuntimeError(f"pyKT init_model returned None for {resolved['model_name']}")
        model = FeatureAwarePyKTModel(
            base_model,
            resources.dims,
            adapter_dropout=args.adapter_dropout,
            feature_fusion=resolved["feature_fusion"],
            active_scratch_modalities=(
                {
                    name
                    for name, enabled in (
                        ("image", feature_spec.use_image),
                        ("state", feature_spec.uses_state),
                        ("think", feature_spec.uses_think_text),
                    )
                    if enabled
                }
                if resolved["fixed_scratch_feature_space"]
                else None
            ),
        )
        model = model.to(torch.device(args.device))

        if train_config.get("optimizer", "adam") == "sgd":
            optimizer = SGD(model.parameters(), learning_rate, momentum=0.9)
        else:
            optimizer = Adam(model.parameters(), learning_rate)

        config_payload = {
            "model": resolved["model_alias"],
            "pykt_model_name": resolved["model_name"],
            "feature_setting": resolved["feature_setting"],
            "feature_setting_spec": {
                "use_question_text": feature_spec.use_question_text,
                "use_image": feature_spec.use_image,
                "state_source": feature_spec.state_source,
                "think_source": feature_spec.think_source,
            },
            "seed": resolved["seed"],
            "fold": args.fold,
            "control_mode": resolved["control_mode"],
            "permute_seed": resolved["permute_seed"],
            "export_root": export_root.as_posix(),
            "row_sidecar_root": resolved["row_sidecar_root"].as_posix(),
            "question_embedding_cache": None if question_cache_path is None else question_cache_path.as_posix(),
            "image_embedding_cache": None if image_cache_path is None else image_cache_path.as_posix(),
            "state_feature_dir": None if state_cache_root is None else state_cache_root.as_posix(),
            "think_text_jsonl": None if resolved["think_text_jsonl"] is None else resolved["think_text_jsonl"].as_posix(),
            "think_text_cache": None if think_cache_path is None else think_cache_path.as_posix(),
            "clip_model_name_or_path": args.clip_model_name_or_path,
            "learning_rate": learning_rate,
            "batch_size": int(train_config["batch_size"]),
            "num_epochs": int(train_config["num_epochs"]),
            "early_stop_patience": int(args.early_stop_patience),
            "adapter_dropout": float(args.adapter_dropout),
            "feature_fusion": resolved["feature_fusion"],
            "fixed_scratch_feature_space": resolved["fixed_scratch_feature_space"],
            "active_scratch_modalities": None
            if model.active_scratch_modalities is None
            else sorted(model.active_scratch_modalities),
            "evaluation_scope": args.evaluation_scope,
            "fixed_scratch_feature_space": resolved["fixed_scratch_feature_space"],
            "active_scratch_modalities": None
            if model.active_scratch_modalities is None
            else sorted(model.active_scratch_modalities),
            "resource_dims": resources.dims,
            "resource_fingerprints": build_resource_fingerprints(
                export_root=export_root,
                question_cache_path=question_cache_path,
                image_cache_path=image_cache_path,
                state_cache_root=state_cache_root,
                think_text_jsonl=resolved["think_text_jsonl"],
                think_cache_path=think_cache_path,
            ),
            "data_config": data_config,
            "model_config": model_config,
            "train_config": train_config,
            "dataset_meta": dataset_meta,
            "manifest_row": resolved["manifest_row"],
            "run_status": "running",
            "started_at": provisional_started_at,
            "pid": os.getpid(),
        }
        write_json(output_dir / "config.json", config_payload)

        best_state: dict[str, torch.Tensor] | None = None
        best_valid: dict[str, Any] | None = None
        best_epoch = -1
        epochs_without_improve = 0
        history: list[dict[str, Any]] = []

        for epoch in range(1, int(train_config["num_epochs"]) + 1):
            train_loss = train_one_epoch_feature_model(model, loaders["train"], optimizer)
            valid_metrics = evaluate_feature_model(model, loaders["valid"])
            epoch_row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "valid": valid_metrics,
            }
            history.append(epoch_row)

            improved = best_valid is None or best_metric_key(valid_metrics) > best_metric_key(best_valid)
            if improved:
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                best_valid = valid_metrics
                best_epoch = epoch
                epochs_without_improve = 0
                epoch_row["is_best"] = True
            else:
                epochs_without_improve += 1

            print(
                json.dumps(
                    {
                        "epoch": epoch,
                        "model": resolved["model_alias"],
                        "feature_setting": resolved["feature_setting"],
                        "train_loss": train_loss,
                        "valid_bacc": valid_metrics.get("balanced_acc"),
                        "valid_acc": valid_metrics.get("acc"),
                        "best_epoch": best_epoch,
                    },
                    ensure_ascii=False,
                )
            )
            if epochs_without_improve >= int(args.early_stop_patience):
                break

        if best_state is None or best_valid is None:
            raise RuntimeError("Training finished without a valid checkpoint")
        model.load_state_dict(best_state)
        valid_metrics = evaluate_feature_model(model, loaders["valid"])

        if args.save_model:
            torch.save(best_state, output_dir / "feature_model.ckpt")

        valid_prediction_path = None
        if args.save_valid_predictions:
            valid_prediction_path = output_dir / "valid_predictions.jsonl"
            valid_predictions = collect_selected_feature_predictions(model, loaders["valid"])
            with valid_prediction_path.open("w", encoding="utf-8") as handle:
                for prediction in valid_predictions:
                    handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            if len(valid_predictions) != int(valid_metrics["n"]):
                raise AssertionError(
                    f"Valid prediction count {len(valid_predictions)} does not match valid metric count {valid_metrics['n']}"
                )

        prediction_path = None
        test_metrics = None
        if args.evaluation_scope == "valid_and_test":
            test_metrics = evaluate_feature_model(model, loaders["test"])
            if args.save_predictions:
                prediction_path = output_dir / "test_predictions.jsonl"
                predictions = collect_selected_feature_predictions(model, loaders["test"])
                with prediction_path.open("w", encoding="utf-8") as handle:
                    for prediction in predictions:
                        handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                if len(predictions) != int(test_metrics["n"]):
                    raise AssertionError(
                        f"Prediction count {len(predictions)} does not match test metric count {test_metrics['n']}"
                    )
        elif args.save_predictions:
            raise ValueError("--save-predictions requires --evaluation-scope valid_and_test")

        metrics_payload = {
            "history": history,
            "best_epoch": best_epoch,
            "best_valid": best_valid,
            "final_valid": valid_metrics,
            "final_test": test_metrics,
        }
        write_json(output_dir / "metrics_by_epoch.json", metrics_payload)

        final_report = {
            "model": resolved["model_alias"],
            "model_name": resolved["model_alias"],
            "pykt_model_name": resolved["model_name"],
            "feature_setting": resolved["feature_setting"],
            "seed": resolved["seed"],
            "fold": args.fold,
            "control_mode": resolved["control_mode"],
            "permute_seed": resolved["permute_seed"],
            "export_root": export_root.as_posix(),
            "row_sidecar_root": resolved["row_sidecar_root"].as_posix(),
            "output_dir": output_dir.as_posix(),
            "best_epoch": best_epoch,
            "best_valid": best_valid,
            "valid": valid_metrics,
            "test": test_metrics,
            "learning_rate": learning_rate,
            "batch_size": int(train_config["batch_size"]),
            "num_epochs_ran": len(history),
            "resource_dims": resources.dims,
            "resource_fingerprints": config_payload["resource_fingerprints"],
            "coverage": dataset_meta["coverage"],
            "evaluation_scope": args.evaluation_scope,
            "feature_fusion": resolved["feature_fusion"],
            "fixed_scratch_feature_space": resolved["fixed_scratch_feature_space"],
            "active_scratch_modalities": None
            if model.active_scratch_modalities is None
            else sorted(model.active_scratch_modalities),
            "valid_prediction_path": None if valid_prediction_path is None else valid_prediction_path.as_posix(),
            "think_text_cache": None if think_cache_path is None else think_cache_path.as_posix(),
            "prediction_path": None if prediction_path is None else prediction_path.as_posix(),
            "feature_setting_spec": config_payload["feature_setting_spec"],
        }
        write_json(output_dir / "final_report.json", final_report)
        print(json.dumps(final_report, ensure_ascii=False))
    finally:
        lock_handle.close()


if __name__ == "__main__":
    main()
