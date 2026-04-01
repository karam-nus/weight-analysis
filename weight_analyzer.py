"""
Weight analysis script: per-channel distributions and histograms for model weights.

Usage:
    python check_per_channel.py --model resnet18 --source torchvision
    python check_per_channel.py --model mobileone_s0 --source timm
    python check_per_channel.py --model microsoft/resnet-18 --source huggingface
    python check_per_channel.py --model resnet18 --tasks 1        # per-channel only
    python check_per_channel.py --model resnet18 --tasks 2        # histogram only
    python check_per_channel.py --model resnet18 --tasks 1 2      # both (default)
"""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tabulate import tabulate
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration — edit these to control behaviour
# ---------------------------------------------------------------------------

# Layer types to include in analysis (must be subclasses of torch.nn.Module)
LAYER_TYPES = [nn.Conv2d, nn.Linear]

# Output directory for saved plots
OUTPUT_DIR = "weight_plots"

# Maximum number of layers to plot per task (None = no limit)
MAX_LAYERS = None

# Number of bins for histogram plots
HIST_BINS = 100

# Size (width, height) in inches of each individual subplot
SUBPLOT_SIZE = (5, 3)

# Number of subplot columns in the big overview figure
SUBPLOT_COLS = 4

# DPI for saved figures
FIGURE_DPI = 120

# Exclude layers whose weight spatial shape (shape[2:]) matches any entry here.
# Keys are layer types; values are lists of shape tuples to skip.
# Example: exclude pointwise Conv2d (kernel 1×1) and all Linear layers:
#   EXCLUDE_WEIGHT_SHAPES = {nn.Conv2d: [(1, 1)], nn.Linear: [()]}
EXCLUDE_WEIGHT_SHAPES: dict = {}
    # nn.Conv2d: [(1, 1)],   # skip pointwise (1×1) convolutions
# }

# Color palette used across subplots (cycles if more layers than colors)
COLOR_PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52",
    "#8172B3", "#937860", "#DA8BC3", "#8C8C8C",
    "#CCB974", "#64B5CD",
]

# Available tasks: map task id -> (function_name, description)
TASK_REGISTRY = {
    1: "per_channel_distributions",
    2: "weight_histograms",
}

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model_torchvision(model_name: str) -> nn.Module:
    import torchvision.models as tvm
    if not hasattr(tvm, model_name):
        raise ValueError(f"torchvision.models has no model '{model_name}'")
    weights_enum = None
    try:
        # torchvision >= 0.13 uses Weights API
        weights_api = getattr(tvm, f"{model_name.capitalize()}_Weights", None)
        if weights_api is not None:
            weights_enum = weights_api.DEFAULT
    except Exception:
        pass
    model = getattr(tvm, model_name)(weights=weights_enum) if weights_enum else getattr(tvm, model_name)(pretrained=True)
    return model


def load_model_huggingface(model_name: str) -> nn.Module:
    from transformers import AutoModel
    model = AutoModel.from_pretrained(model_name)
    return model


def load_model_timm(model_name: str) -> nn.Module:
    import timm
    if model_name not in timm.list_models(model_name):
        raise ValueError(f"timm has no model '{model_name}'. "
                         f"Run: python -c \"import timm; print(timm.list_models('*{model_name}*'))\"")
    model = timm.create_model(model_name, pretrained=True)
    return model


def load_model_apple(model_name: str) -> nn.Module:
    """Load pretrained Apple MobileOne weights, fuse (reparameterize) and return."""
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location(
        "mobileone_apple",
        str(Path(__file__).parent / "mobileone_apple.py")
    )
    mo = importlib.util.module_from_spec(spec)
    sys.modules["mobileone_apple"] = mo
    spec.loader.exec_module(mo)

    factory = getattr(mo, model_name, None)
    if factory is None:
        available = [k for k in mo.MOBILEONE_CONFIGS]
        raise ValueError(f"Apple source has no model '{model_name}'. Available: {available}")

    print(f"  Downloading Apple pretrained fused weights for '{model_name}'...")
    model = factory(pretrained=True, inference_mode=True)
    model.eval()
    return model


def load_model(model_name: str, source: str) -> nn.Module:
    if source == "torchvision":
        model = load_model_torchvision(model_name)
    elif source == "huggingface":
        model = load_model_huggingface(model_name)
    elif source == "timm":
        model = load_model_timm(model_name)
    elif source == "apple":
        model = load_model_apple(model_name)
    else:
        raise ValueError(f"Unknown source '{source}'. Choose 'torchvision', 'timm', 'huggingface', or 'apple'.")
    model.eval()
    return model

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def collect_layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Return (name, module) pairs for all layers whose type is in LAYER_TYPES,
    excluding any whose weight spatial shape is listed in EXCLUDE_WEIGHT_SHAPES."""
    layer_type_tuple = tuple(LAYER_TYPES)
    layers = []
    for name, mod in model.named_modules():
        if not isinstance(mod, layer_type_tuple):
            continue
        excluded_shapes = EXCLUDE_WEIGHT_SHAPES.get(type(mod), [])
        if excluded_shapes and hasattr(mod, 'weight') and mod.weight is not None:
            spatial = tuple(mod.weight.shape[2:])
            if spatial in excluded_shapes:
                continue
        layers.append((name, mod))
    if MAX_LAYERS is not None:
        layers = layers[:MAX_LAYERS]
    return layers


def _ensure_output_dir(subdir: str) -> Path:
    path = Path(OUTPUT_DIR) / subdir
    path.mkdir(parents=True, exist_ok=True)
    return path

# ---------------------------------------------------------------------------
# Task 1 — Per-channel distribution plots
# ---------------------------------------------------------------------------

def per_channel_distributions(model: nn.Module) -> None:
    """
    Single figure with one subplot per layer showing a box-and-whisker
    per output channel — enables easy cross-layer comparison.
    """
    print("\n[Task 1] Generating per-channel distribution overview...")
    out_dir = _ensure_output_dir("per_channel")
    layers = collect_layers(model)
    n = len(layers)

    ncols = min(SUBPLOT_COLS, n)
    nrows = (n + ncols - 1) // ncols
    fig_w = SUBPLOT_SIZE[0] * ncols
    fig_h = SUBPLOT_SIZE[1] * nrows

    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), squeeze=False)
    fig.suptitle("Per-channel weight distributions", fontsize=14, fontweight="bold", y=1.002)

    for idx, (layer_name, module) in enumerate(tqdm(layers, desc="[Task 1] subplots", unit="layer")):
        ax = axes[idx // ncols][idx % ncols]
        color = COLOR_PALETTE[idx % len(COLOR_PALETTE)]

        weight: torch.Tensor = module.weight.detach().cpu()
        n_channels = weight.shape[0]
        flat = weight.view(n_channels, -1).numpy()  # (C_out, N)

        ax.boxplot(flat.T, vert=True, patch_artist=True,
                   boxprops=dict(facecolor=color, alpha=0.55),
                   medianprops=dict(color="#222222", linewidth=1.2),
                   whiskerprops=dict(color=color, linewidth=0.8),
                   capprops=dict(color=color, linewidth=0.8),
                   showfliers=False)
        parts = layer_name.split(".")
        short_name = ".".join(parts[-3:]) if len(parts) >= 3 else layer_name
        w_min, w_max = float(weight.min()), float(weight.max())
        ax.set_title(f"{short_name}\n{list(weight.shape)}", fontsize=7)
        ax.set_xlabel("", fontsize=6)
        ax.set_ylabel("Weight", fontsize=6)
        # Show exact min/max as the outermost y-axis ticks
        current_ticks = list(ax.get_yticks())
        current_ticks = [t for t in current_ticks if w_min < t < w_max]
        ax.set_yticks(sorted(set([w_min] + current_ticks + [w_max])))
        ax.set_yticklabels(
            [f"{t:.3g}" for t in sorted(set([w_min] + current_ticks + [w_max]))],
            fontsize=5
        )
        ax.tick_params(axis="x", labelbottom=False, bottom=False)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.tight_layout()
    out_path = out_dir / "per_channel_overview.png"
    fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[Task 1] Done. Saved overview ({n} layers) -> '{out_path}'.")

# ---------------------------------------------------------------------------
# Task 2 — Weight histogram plots
# ---------------------------------------------------------------------------

def weight_histograms(model: nn.Module) -> None:
    """
    Single figure with one histogram subplot per layer — enables easy
    cross-layer weight distribution comparison.
    """
    print("\n[Task 2] Generating weight histogram overview...")
    out_dir = _ensure_output_dir("histograms")
    layers = collect_layers(model)
    n = len(layers)

    ncols = min(SUBPLOT_COLS, n)
    nrows = (n + ncols - 1) // ncols
    fig_w = SUBPLOT_SIZE[0] * ncols
    fig_h = SUBPLOT_SIZE[1] * nrows

    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), squeeze=False)
    fig.suptitle("Weight histograms", fontsize=14, fontweight="bold", y=1.002)

    for idx, (layer_name, module) in enumerate(tqdm(layers, desc="[Task 2] subplots", unit="layer")):
        ax = axes[idx // ncols][idx % ncols]
        color = COLOR_PALETTE[idx % len(COLOR_PALETTE)]

        weight: torch.Tensor = module.weight.detach().cpu()
        flat = weight.numpy().ravel()
        mean_val, median_val = flat.mean(), np.median(flat)

        w_min, w_max = float(weight.min()), float(weight.max())
        ax.hist(flat, bins=HIST_BINS, color=color, edgecolor="none", alpha=0.75)
        ax.axvline(mean_val,   color="#e03030", linestyle="--", linewidth=1.0,
                   label=f"mu={mean_val:.3f}")
        ax.axvline(median_val, color="#222222", linestyle=":",  linewidth=1.0,
                   label=f"med={median_val:.3f}")
        parts = layer_name.split(".")
        short_name = ".".join(parts[-3:]) if len(parts) >= 3 else layer_name
        ax.set_title(f"{short_name}\n{list(weight.shape)}", fontsize=7)
        ax.set_xlabel("Weight", fontsize=6)
        ax.set_ylabel("Count", fontsize=6)
        # Show exact min/max as the outermost x-axis ticks
        current_ticks = list(ax.get_xticks())
        current_ticks = [t for t in current_ticks if w_min < t < w_max]
        ax.set_xticks(sorted(set([w_min] + current_ticks + [w_max])))
        ax.set_xticklabels(
            [f"{t:.3g}" for t in sorted(set([w_min] + current_ticks + [w_max]))],
            fontsize=5, rotation=45, ha="right"
        )
        ax.legend(fontsize=5, loc="upper right")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.tight_layout()
    out_path = out_dir / "histograms_overview.png"
    fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[Task 2] Done. Saved overview ({n} layers) -> '{out_path}'.")

# ---------------------------------------------------------------------------
# Master dispatcher
# ---------------------------------------------------------------------------

TASK_FUNCTIONS = {
    1: per_channel_distributions,
    2: weight_histograms,
}


def write_info_log(model: nn.Module) -> None:
    """Write a tabulated layer-info log (info.log) to the output directory."""
    layers = collect_layers(model)
    rows = []
    for sno, (layer_name, module) in enumerate(layers, start=1):
        w = module.weight.detach().cpu()
        rows.append([
            sno,
            layer_name,
            list(w.shape),
            f"{w.min().item():.6f}",
            f"{w.max().item():.6f}",
        ])
    headers = ["S.No.", "Layer Name", "Weight Shape", "min_value", "max_value"]
    table = tabulate(rows, headers=headers, tablefmt="grid")

    out_path = Path(OUTPUT_DIR) / "info.log"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(table + "\n")
    print(f"\n[Info] Layer info written ({len(layers)} layers) -> '{out_path}'.")


def run_tasks(model: nn.Module, tasks: list[int]) -> None:
    for task_id in tasks:
        fn = TASK_FUNCTIONS.get(task_id)
        if fn is None:
            print(f"[Warning] Unknown task id {task_id}, skipping.")
            continue
        fn(model)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse model weight distributions.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(
            f"  Task {tid}: {TASK_REGISTRY[tid]}" for tid in sorted(TASK_REGISTRY)
        ),
    )
    parser.add_argument("--model", required=True,
                        help="Model name (e.g. 'resnet18' or 'microsoft/resnet-18')")
    parser.add_argument("--source", choices=["torchvision", "timm", "huggingface", "apple"],
                        default="torchvision",
                        help="Where to fetch the model from (default: torchvision)")
    parser.add_argument("--tasks", nargs="*", type=int,
                        choices=list(TASK_REGISTRY.keys()),
                        default=list(TASK_REGISTRY.keys()),
                        help="Tasks to run (default: all). E.g. --tasks 1 2")
    parser.add_argument("--output-dir", default=None,
                        help=f"Override output directory (default: {OUTPUT_DIR})")
    return parser.parse_args()


def main() -> None:
    global OUTPUT_DIR
    args = parse_args()

    # Sanitise model name for use as a directory (e.g. "microsoft/resnet-18" -> "microsoft_resnet-18")
    model_dir_name = args.model.replace("/", "_")
    OUTPUT_DIR = args.output_dir if args.output_dir else str(Path(OUTPUT_DIR) / model_dir_name)

    print(f"Loading model '{args.model}' from {args.source}...")
    model = load_model(args.model, args.source)
    print(f"Model loaded. Running tasks: {args.tasks}")
    print(f"Output directory: {OUTPUT_DIR}")

    write_info_log(model)
    run_tasks(model, args.tasks)
    print("\nAll done.")


if __name__ == "__main__":
    main()
