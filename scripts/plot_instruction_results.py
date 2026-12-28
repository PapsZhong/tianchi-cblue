"""Plot the actual full-dev checkpoints and zero-shot controls for this iteration."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    zero = json.loads((args.artifacts / 'qwen_zero_shot/metrics.json').read_text())['results']
    specs = [('text2dt', 'Text2DT: tree level score', 'tree_level_score'),
             ('cdee', 'CHIP-CDEE: complete-event Micro-F1', 'micro_f1'),
             ('causal', 'CMedCausal: local relation Macro-F1', 'macro_f1')]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for ax, (task, title, key) in zip(axes, specs):
        folder = args.artifacts / (task + '_qwen')
        history = json.loads((folder / 'history.json').read_text())
        selected = json.loads((folder / 'metadata.json').read_text())
        points = [(r['epoch'], 100 * r['metric'][key]) for r in history if 'metric' in r]
        x, y = zip(*points)
        ax.plot(x, y, 'o-', color='#1768AC', label='LoRA full-dev checkpoints')
        ax.scatter([selected['selected_epoch']], [selected['selected'][key] * 100], marker='*', s=200,
                   zorder=4, color='#008B74', edgecolor='white', label='Selected checkpoint')
        ax.axhline(100 * selected['baseline'][key], ls='--', color='#555555', label='Evaluated v11 method on dev')
        ax.axhline(100 * zero[task]['metrics'][key], ls=':', color='#B35C16', label='Zero-shot + v11 parse fallback')
        if task == 'causal' and (args.artifacts / 'causal_hybrid/metadata.json').exists():
            hybrid = json.loads((args.artifacts / 'causal_hybrid/metadata.json').read_text())
            ax.scatter([hybrid['selected_epoch']], [100 * hybrid['selected'][key]], marker='D', s=75,
                       color='#81449B', zorder=5, label='GPLinker / LoRA relation ensemble')
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Training epoch')
        ax.set_xticks(x)
        ax.set_ylim(0, 100)
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Dev score (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    for handle, label in zip(*axes[2].get_legend_handles_labels()):
        if label not in labels:
            handles.append(handle)
            labels.append(label)
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=9, bbox_to_anchor=(.5, -.015))
    fig.suptitle('Official development splits; one seed; online scores reported separately', fontsize=12)
    fig.tight_layout(rect=(0, .18, 1, .95))
    args.output.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'svg'):
        fig.savefig(args.output / ('instruction_dev_comparison.' + extension), dpi=170, bbox_inches='tight')
        if extension == 'svg':
            path = args.output / ('instruction_dev_comparison.' + extension)
            path.write_text('\n'.join(row.rstrip() for row in path.read_text().splitlines()) + '\n')
