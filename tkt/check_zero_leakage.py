#!/usr/bin/env python3
"""Counterfactual gate for the strict no-target-scratch pyKT protocol."""

from __future__ import annotations

import argparse
import copy
import importlib.machinery
import json
import sys
import types
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

import os
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_EXPORT_ROOT = Path("data/temporal_export")
DEFAULT_PYKT_ROOT = Path(os.environ.get("PYKT_ROOT", "./third_party/pykt-toolkit"))
FULL_SETTING = "image_pvkt9_kc_state_think_text"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify pyKT target scratch is counterfactually invisible.")
    parser.add_argument("--export-root", type=Path, default=DEFAULT_EXPORT_ROOT)
    parser.add_argument(
        "--state-feature-dir",
        type=Path,
        default=None,
        help="Override the default pvkt9_kc_state directory, e.g. for exact-window current-history state.",
    )
    parser.add_argument("--pykt-root", type=Path, default=DEFAULT_PYKT_ROOT)
    parser.add_argument(
        "--row-sidecar-root",
        type=Path,
        default=None,
        help="Defaults to strict_target_scratch_missing/seed42 beneath export-root.",
    )
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument(
        "--feature-setting",
        default=FULL_SETTING,
        help="Feature setting to audit; defaults to the all-modality historical setting.",
    )
    parser.add_argument("--feature-fusion", choices=("additive", "concat"), default="additive")
    parser.add_argument("--fixed-scratch-feature-space", action="store_true")
    parser.add_argument(
        "--split",
        choices=("train", "valid", "test"),
        default="valid",
        help="Use validation during discovery; do not open test before the subset is selected.",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def install_matplotlib_stub() -> None:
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


def clone_batch(batch: dict[str, Any]) -> dict[str, Any]:
    return {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def max_abs_delta(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left.detach().float() - right.detach().float()).abs().max().cpu())


def model_config_for(
    *,
    model_name: str,
    data_config: dict[str, Any],
    kt_config: dict[str, Any],
    fallback_configs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    config = copy.deepcopy(kt_config.get(model_name) or fallback_configs.get(model_name))
    if config is None:
        raise KeyError(f"No pyKT config for {model_name}")
    config.pop("learning_rate", None)
    if model_name in {"saint", "sakt", "simplekt", "stablekt"}:
        config["seq_len"] = int(data_config.get("maxlen", 200))
    return config


def main() -> None:
    args = parse_args()
    if not args.pykt_root.exists():
        raise FileNotFoundError(args.pykt_root)
    if args.pykt_root.as_posix() not in sys.path:
        sys.path.insert(0, args.pykt_root.as_posix())
    install_matplotlib_stub()

    from pykt.models import init_model

    from tkt.pykt_feature_adapter import (
        EmbeddingCache,
        FeatureAwarePyKTModel,
        FeatureResources,
        StateFeatureCache,
        build_feature_datasets,
        load_json,
    )
    from tkt.pykt_feature_settings import get_feature_setting, parse_model_names
    from tkt.run_pykt_baseline import FALLBACK_MODEL_CONFIGS

    setting = get_feature_setting(args.feature_setting)
    scratch_modalities = tuple(
        name
        for name, enabled in (
            ("image", setting.use_image),
            ("state", setting.uses_state),
            ("think", setting.uses_think_text),
        )
        if enabled
    )
    if not scratch_modalities:
        raise ValueError("Counterfactual audit requires at least one scratch modality")
    feature_root = args.export_root / "feature_sidecars"
    row_sidecar_root = args.row_sidecar_root or (
        feature_root / "permuted" / "strict_target_scratch_missing" / "seed42"
    )
    if not row_sidecar_root.exists():
        raise FileNotFoundError(row_sidecar_root)

    resources = FeatureResources(
        question=EmbeddingCache(None),
        image=EmbeddingCache(
            feature_root / "masked_scratch_image_embeddings_selected.pt" if setting.use_image else None
        ),
        state=StateFeatureCache(
            (args.state_feature_dir or feature_root / "pvkt9_kc_state") if setting.uses_state else None
        ),
        think=EmbeddingCache(
            feature_root / "pvkt9_think_text_clip_embeddings_selected.pt"
            if setting.uses_think_text
            else None
        ),
    )
    if not all(resources.dims[name] > 0 for name in scratch_modalities):
        raise AssertionError(f"Incomplete strict protocol resources: {resources.dims}")

    datasets, _ = build_feature_datasets(
        pykt_root=args.pykt_root,
        export_root=args.export_root,
        row_sidecar_root=row_sidecar_root,
        resources=resources,
        dataset_name="sketchkt_selected",
        fold=0,
        refresh_cache=False,
        splits=(args.split,),
    )
    batch = next(iter(DataLoader(datasets[args.split], batch_size=1, shuffle=False, num_workers=0)))
    batch_index = 0
    selected_prediction_index = int(batch["feature_selected_prediction_index"][batch_index].item())
    target_step = selected_prediction_index + 1
    if not bool(batch["feature_target_scratch_missing_mask"][batch_index, target_step]):
        raise AssertionError(
            f"Target slot {target_step} is not masked in feature_target_scratch_missing_mask"
        )
    valid_len = int(batch["feature_full_valid_mask"][batch_index].sum().item())
    if target_step != valid_len - 1:
        raise AssertionError(
            "Selected pyKT prediction/query alignment is broken: "
            f"target_step={target_step}, valid_len={valid_len}"
        )
    for name in scratch_modalities:
        if bool(batch[f"{name}_feature_mask"][batch_index, target_step]):
            raise AssertionError(f"Strict sidecar exposed target {name} before adapter masking")

    export_pykt_dir = args.export_root / "pykt"
    data_config = copy.deepcopy(load_json(export_pykt_dir / "data_config_sketchkt_selected.json")["sketchkt_selected"])
    data_config.setdefault("emb_path", "")
    kt_config = load_json(args.pykt_root / "configs" / "kt_config.json")
    device = torch.device(args.device)
    results: dict[str, Any] = {}

    supported_aliases = {
        "dkt": "dkt",
        "dkt_plus": "dkt+",
        "dkvmn": "dkvmn",
        "skvmn": "skvmn",
        "sakt": "sakt",
        "saint": "saint",
        "akt": "akt",
        "simplekt": "simplekt",
        "stablekt": "stablekt",
        "robustkt": "robustkt",
    }
    requested_models = [alias for alias in parse_model_names(args.models) if alias in supported_aliases]
    for alias in requested_models:
        pykt_name = supported_aliases[alias]
        torch.manual_seed(20260712)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(20260712)
        base_model = init_model(
            pykt_name,
            model_config_for(
                model_name=pykt_name,
                data_config=data_config,
                kt_config=kt_config,
                fallback_configs=FALLBACK_MODEL_CONFIGS,
            ),
            data_config,
            "qid",
        )
        if base_model is None:
            raise RuntimeError(f"pyKT init_model returned None for {pykt_name}")
        model = FeatureAwarePyKTModel(
            base_model,
            resources.dims,
            adapter_dropout=0.0,
            feature_fusion=args.feature_fusion,
            active_scratch_modalities=(
                set(scratch_modalities) if args.fixed_scratch_feature_space else None
            ),
        ).to(device).eval()

        target_counterfactual = clone_batch(batch)
        for offset, name in enumerate(scratch_modalities, start=1):
            target_counterfactual[f"{name}_features"][batch_index, target_step].fill_(10000.0 * offset)
            target_counterfactual[f"{name}_feature_mask"][batch_index, target_step] = True
        history_counterfactual = clone_batch(batch)
        history_step = target_step - 1
        for offset, name in enumerate(scratch_modalities, start=1):
            history_counterfactual[f"{name}_features"][batch_index, history_step].fill_(10000.0 * offset)
            history_counterfactual[f"{name}_feature_mask"][batch_index, history_step] = True

        with torch.no_grad():
            base_delta = model.adapters(batch, device)
            target_delta = model.adapters(target_counterfactual, device)
            history_delta = model.adapters(history_counterfactual, device)
            base_probs = model.forward_batch(batch)["metric_probs"]
            target_probs = model.forward_batch(target_counterfactual)["metric_probs"]
            history_probs = model.forward_batch(history_counterfactual)["metric_probs"]

        target_adapter_delta = max_abs_delta(base_delta, target_delta)
        target_probability_delta = max_abs_delta(base_probs, target_probs)
        history_adapter_delta = max_abs_delta(base_delta, history_delta)
        history_probability_delta = float(
            (base_probs[batch_index, selected_prediction_index] - history_probs[batch_index, selected_prediction_index])
            .abs()
            .detach()
            .cpu()
        )
        if target_adapter_delta != 0.0 or target_probability_delta != 0.0:
            raise AssertionError(
                f"{alias}: target scratch changed the adapter/prediction "
                f"(adapter={target_adapter_delta}, probability={target_probability_delta})"
            )
        if history_adapter_delta == 0.0:
            raise AssertionError(f"{alias}: historical scratch perturbation did not reach the adapter")

        results[alias] = {
            "pykt_model_name": pykt_name,
            "target_step_index": target_step,
            "selected_prediction_index": selected_prediction_index,
            "target_adapter_max_abs_delta": target_adapter_delta,
            "target_probability_max_abs_delta": target_probability_delta,
            "historical_adapter_max_abs_delta": history_adapter_delta,
            "historical_selected_probability_abs_delta": history_probability_delta,
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "status": "passed",
        "protocol": "strict_target_scratch_missing",
        "feature_fusion": args.feature_fusion,
        "fixed_scratch_feature_space": args.fixed_scratch_feature_space,
        "audited_split": args.split,
        "feature_setting": args.feature_setting,
        "audited_scratch_modalities": list(scratch_modalities),
        "export_root": args.export_root.as_posix(),
        "row_sidecar_root": row_sidecar_root.as_posix(),
        "device": str(device),
        "resource_dims": resources.dims,
        "models": results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
