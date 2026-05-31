"""
Parse training log files and generate loss curve figures.

Usage:
    python plot_training_curves.py \
        --moses_log moses_training.log \
        --qm9_log   qm9_training.log \
        --output    training_curves.png

    # MOSES only (before QM9 log is available):
    python plot_training_curves.py --moses_log moses_training.log

Paste raw Colab output into a .txt/.log file and point the script at it.
Lines not matching the expected format are silently ignored.
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# ---- Parser ----------------------------------------------------------------

def parse_log(path: Path) -> tuple[list, list, list, list]:
    """Extract (step, train_loss) and (step, val_loss) from a training log.

    Handles both log line formats:
        Train: "   100      32.1234                  3.00e-04"
        Val:   "   500                   30.5678      3.00e-04  <-- val"

    Returns:
        train_steps, train_losses, val_steps, val_losses
    """
    train_steps, train_losses = [], []
    val_steps,   val_losses   = [], []

    # Train line: step  loss  blank  lr
    train_re = re.compile(
        r'^\s*(\d+)\s+([\d.]+)\s+(?!.*<-- val)([\d.e+-]+)\s*$'
    )
    # Val line: step  blank  loss  lr  <-- val
    val_re = re.compile(
        r'^\s*(\d+)\s+([\d.]+)\s+([\d.e+-]+)\s+<-- val'
    )

    with open(path) as f:
        for line in f:
            m = val_re.search(line)
            if m:
                val_steps.append(int(m.group(1)))
                val_losses.append(float(m.group(2)))
                continue
            m = train_re.match(line)
            if m:
                train_steps.append(int(m.group(1)))
                train_losses.append(float(m.group(2)))

    return train_steps, train_losses, val_steps, val_losses


# ---- Plot ------------------------------------------------------------------

def plot_curves(
    moses_log: Path | None,
    qm9_log:   Path | None,
    output:    Path,
) -> None:
    logs = []
    if moses_log:
        logs.append(('MOSES', moses_log, '#2196F3', '#0D47A1'))
    if qm9_log:
        logs.append(('QM9',   qm9_log,   '#FF9800', '#E65100'))

    if not logs:
        raise ValueError("Provide at least one log file.")

    n_plots = len(logs)
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4),
                             squeeze=False)

    for ax, (label, path, train_col, val_col) in zip(axes[0], logs):
        tr_s, tr_l, va_s, va_l = parse_log(path)

        if not tr_s:
            print(f"Warning: no train lines parsed from {path}")
        if not va_s:
            print(f"Warning: no val lines parsed from {path}")

        # Clip to completed schedule (ignore any post-schedule wrap-around)
        total = max(tr_s) if tr_s else 0
        tr_s = [s for s in tr_s if s <= total]
        tr_l = tr_l[:len(tr_s)]

        ax.plot(tr_s, tr_l, color=train_col, alpha=0.6, linewidth=0.8,
                label='Train')
        ax.plot(va_s, va_l, color=val_col,   linewidth=1.8,
                label='Validation', zorder=3)

        # Mark best val loss
        if va_l:
            best_idx = int(np.argmin(va_l))
            ax.scatter(va_s[best_idx], va_l[best_idx],
                       color=val_col, s=60, zorder=5,
                       label=f'Best val = {va_l[best_idx]:.2f}')

        ax.set_title(f'{label} Training Curve', fontsize=12, fontweight='bold')
        ax.set_xlabel('Step')
        ax.set_ylabel('Loss')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(
            lambda x, _: f'{int(x):,}'
        ))
        ax.set_xlim(left=0)

    plt.tight_layout()
    plt.savefig(output, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved to {output}")


# ---- CLI -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--moses_log', type=Path, default=None)
    parser.add_argument('--qm9_log',   type=Path, default=None)
    parser.add_argument('--output',    type=Path,
                        default=Path('training_curves.png'))
    args = parser.parse_args()

    if not args.moses_log and not args.qm9_log:
        parser.error('Provide at least one of --moses_log or --qm9_log')

    plot_curves(args.moses_log, args.qm9_log, args.output)


if __name__ == '__main__':
    main()