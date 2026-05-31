"""
Combine QM9 and MOSES evaluation results into side-by-side figures.

Requires the .npz data files saved by eval.py for each dataset.

Usage:
    python combine_plots.py --qm9_data results/qm9_eval_data.npz --moses_data results/moses_eval_data.npz --output_dir results/
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_npz(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    return {
        'dataset':           str(d['dataset']),
        'gen_qed':           d['gen_qed'],
        'train_qed':         d['train_qed'],
        'gen_atom_symbols':  d['gen_atom_symbols'].tolist(),
        'gen_atom_fracs':    d['gen_atom_fracs'],
        'train_atom_symbols':d['train_atom_symbols'].tolist(),
        'train_atom_fracs':  d['train_atom_fracs'],
    }


def plot_combined_qed(qm9: dict, moses: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, d in zip(axes, [qm9, moses]):
        label = d['dataset'].upper()
        ax.hist(d['train_qed'], bins=50, alpha=0.5, label='Train',
                density=True, color='#FF9800')
        ax.hist(d['gen_qed'],   bins=50, alpha=0.5, label='Generated',
                density=True, color='#2196F3')
        ax.set_title(f'QED Distribution ({label})', fontsize=12,
                     fontweight='bold')
        ax.set_xlabel('QED')
        ax.set_ylabel('Density')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--')

    plt.suptitle('QED Distribution: Generated vs Training', fontsize=13,
                 fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved {output}")


def plot_combined_atoms(qm9: dict, moses: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, d in zip(axes, [qm9, moses]):
        label = d['dataset'].upper()

        train_fracs = dict(zip(d['train_atom_symbols'], d['train_atom_fracs']))
        gen_fracs   = dict(zip(d['gen_atom_symbols'],   d['gen_atom_fracs']))

        all_atoms = sorted(
            set(train_fracs) | set(gen_fracs),
            key=lambda a: -train_fracs.get(a, 0)
        )

        x = np.arange(len(all_atoms))
        width = 0.35

        ax.bar(x - width / 2, [train_fracs.get(a, 0) for a in all_atoms],
               width, label='Train',     alpha=0.8, color='#FF9800')
        ax.bar(x + width / 2, [gen_fracs.get(a, 0)   for a in all_atoms],
               width, label='Generated', alpha=0.8, color='#2196F3')

        ax.set_xticks(x)
        ax.set_xticklabels(all_atoms)
        ax.set_title(f'Atom Distribution ({label})', fontsize=12,
                     fontweight='bold')
        ax.set_xlabel('Atom Type')
        ax.set_ylabel('Fraction')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')

    plt.suptitle('Atom Distribution: Generated vs Training', fontsize=13,
                 fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--qm9_data',   type=Path, required=True,
                        help='Path to qm9_eval_data.npz')
    parser.add_argument('--moses_data', type=Path, required=True,
                        help='Path to moses_eval_data.npz')
    parser.add_argument('--output_dir', type=Path, default=Path('./results'))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    qm9   = load_npz(args.qm9_data)
    moses = load_npz(args.moses_data)

    plot_combined_qed(qm9, moses,
                      args.output_dir / 'combined_qed_histogram.png')
    plot_combined_atoms(qm9, moses,
                        args.output_dir / 'combined_atom_distribution.png')


if __name__ == '__main__':
    main()