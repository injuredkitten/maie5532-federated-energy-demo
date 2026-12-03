"""Plot the first public test day with both shipping precisions."""
import argparse
from pathlib import Path

import numpy as np

from engine import load_clients
from .forecast import ROOT, forecast, public_example


def plot(path):
    import matplotlib.pyplot as plt

    example = public_example(1, 0)
    registry = ROOT / 'deployment_release/registry.json'
    def hourly(tier):
        return np.array([row['kwh'] for row in forecast(registry, tier, example)['forecast']])

    fp32, int8 = hourly('high'), hourly('low')
    client = load_clients(ROOT / 'data30', [1])[0][0]
    observed = client.splits['test']['y'][0] * client.scale + client.mean
    hours = np.arange(24)
    fig, (load, delta) = plt.subplots(2, 1, sharex=True, figsize=(8.4, 4.8),
                                      height_ratios=[2.6, 1], layout='constrained')
    load.plot(hours, observed, color='#2d3c4a', marker='.', label='Meter reading')
    load.plot(hours, fp32, color='#036d79', linewidth=2.5, label='FP32')
    load.plot(hours, int8, color='#b44c22', linestyle='--', label='INT8')
    load.set(ylabel='Hourly energy (kWh)', ylim=(0, None),
             title=f'Household 1  |  {example[0]:%d %b %Y}  |  First held-out day')
    load.legend(frameon=False, ncol=3, loc='upper left')
    delta.axhline(0, color='gray', linewidth=.8)
    delta.bar(hours, 1000 * (int8 - fp32), color='#b44c22', width=.65)
    delta.set(xlabel='Hour of day (local meter time)', ylabel='INT8 − FP32 (Wh)',
              xticks=[0, 3, 6, 9, 12, 15, 18, 21, 23], xlim=(-.6, 23.6))
    for ax in (load, delta):
        ax.spines[['top', 'right']].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'repeat_evidence/forecast.png')
    plot(parser.parse_args().output)
