# MobileOne Weight Analysis

Tools for inspecting the per-channel weight distributions and histograms of fused MobileOne models, using pretrained checkpoints from Apple's official release.

## Files

| File | Purpose |
|---|---|
| `weight_analyzer.py` | Main analysis script — generates plots and a layer info log |
| `mobileone_apple.py` | MobileOne model definition (from [yakhyo/mobileone-inference](https://github.com/yakhyo/mobileone-inference)), patched for CPU loading |
| `weight_plots/` | Output directory — one subfolder per model |

## Usage

```bash
# Per-channel distributions + weight histograms (default: both tasks)
python weight_analyzer.py --model mobileone_s0 --source apple

# Run a specific task only
python weight_analyzer.py --model mobileone_s1 --source apple --tasks 1   # per-channel only
python weight_analyzer.py --model mobileone_s1 --source apple --tasks 2   # histograms only

# Other model sources
python weight_analyzer.py --model resnet18 --source torchvision
python weight_analyzer.py --model mobileone_s0 --source timm
python weight_analyzer.py --model microsoft/resnet-18 --source huggingface
```

## Output

For each run, outputs are saved under `weight_plots/<model_name>/`:

```
weight_plots/mobileone_s0/
  info.log                            # tabulated layer info (shape, min, max)
  per_channel/
    per_channel_overview.png          # box-plot grid, one subplot per layer
  histograms/
    histograms_overview.png           # histogram grid, one subplot per layer
```

### Task 1 — Per-channel distributions
Box-and-whisker plots per output channel for each layer. The y-axis includes the exact global min and max weight values. Channel ID labels are hidden to avoid clutter.

### Task 2 — Weight histograms
Full weight histograms per layer with mean and median markers. The x-axis includes the exact global min and max weight values.

### info.log
A `tabulate`-formatted table with one row per layer:

```
S.No. | Layer Name | Weight Shape | min_value | max_value
```

## Configuration

Edit the config block at the top of `weight_analyzer.py`:

| Variable | Default | Description |
|---|---|---|
| `LAYER_TYPES` | `[Conv2d, Linear]` | Layer types to include |
| `EXCLUDE_WEIGHT_SHAPES` | `{}` | Skip layers by spatial kernel shape (e.g. `{Conv2d: [(1,1)]}` to skip pointwise convs) |
| `MAX_LAYERS` | `None` | Cap number of layers analysed |
| `SUBPLOT_COLS` | `4` | Columns in the overview figure |
| `SUBPLOT_SIZE` | `(5, 3)` | Size in inches of each subplot panel |
| `FIGURE_DPI` | `120` | Output image DPI |
| `HIST_BINS` | `100` | Histogram bin count |

## Supported Sources

| `--source` | Requires |
|---|---|
| `apple` | Downloads fused `.pth.tar` from Apple's CDN automatically |
| `timm` | `pip install timm` |
| `torchvision` | `pip install torchvision` |
| `huggingface` | `pip install transformers` |

## Models Analysed

| Model | Source | Checkpoint | Layers |
|---|---|---|---|
| MobileOne-S0 | Apple (fused) | `mobileone_s0.pth.tar` | 44 |
| MobileOne-S1 | Apple (fused) | `mobileone_s1.pth.tar` | 44 |
