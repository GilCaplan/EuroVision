"""
Plot training loss curve from a train_log*.txt file.

Usage:
    python3 plot_training.py                        # uses train_log_v2.txt
    python3 plot_training.py train_log_v2.txt
    python3 plot_training.py --live train_log_v2.txt   # auto-refreshes every 30s
"""
import re
import sys
import time
import os
import argparse

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

DEFAULT_LOG = "train_log_v2.txt"


def parse_log(path):
    epochs, losses, approx = [], [], []
    with open(path) as f:
        for line in f:
            m = re.search(r'Epoch\s+(\d+)/\d+\s+loss=([\d.]+)', line)
            if m:
                epochs.append(int(m.group(1)))
                losses.append(float(m.group(2)))
                approx.append('[APPROX]' in line)
    return epochs, losses, approx


def plot(path, ax, live=False):
    epochs, losses, approx = parse_log(path)
    if not epochs:
        print("No epoch data found yet.")
        return

    ax.clear()

    # Split real vs approximated points
    real_e  = [e for e, a in zip(epochs, approx) if not a]
    real_l  = [l for l, a in zip(losses, approx) if not a]
    apx_e   = [e for e, a in zip(epochs, approx) if a]
    apx_l   = [l for l, a in zip(losses, approx) if a]

    if apx_e:
        ax.plot(apx_e, apx_l, 'o--', color='#aaaaaa', linewidth=1,
                markersize=4, label='approx (reconstructed)')
        ax.plot([apx_e[-1], real_e[0]] if real_e else [],
                [apx_l[-1], real_l[0]] if real_e else [],
                '--', color='#aaaaaa', linewidth=1)

    if real_e:
        ax.plot(real_e, real_l, 'o-', color='#2196F3', linewidth=2,
                markersize=5, label='training loss')
        # Highlight best
        best_i = real_l.index(min(real_l))
        ax.scatter([real_e[best_i]], [real_l[best_i]], color='#F44336',
                   zorder=5, s=80, label=f'best: {real_l[best_i]:.4f} (ep {real_e[best_i]})')

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('HardNet Loss', fontsize=12)
    ax.set_title(f'{os.path.basename(path)}  —  epoch {epochs[-1]}  loss {losses[-1]:.4f}',
                 fontsize=12)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

    # Reference line at 0.52 (approx loss of old model that scored 0.68)
    ax.axhline(0.52, color='#FF9800', linestyle='--', linewidth=1, alpha=0.7,
               label='target (~0.52, old best)')
    ax.legend(fontsize=10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('log', nargs='?', default=DEFAULT_LOG)
    parser.add_argument('--live', action='store_true',
                        help='Auto-refresh every 30s while training runs')
    args = parser.parse_args()

    path = args.log
    if not os.path.isabs(path):
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(here, path)

    if not os.path.exists(path):
        print(f"File not found: {path}")
        sys.exit(1)

    fig, ax = plt.subplots(figsize=(10, 5))
    plt.tight_layout(pad=2)

    if args.live:
        plt.ion()
        print(f"Live mode — refreshing every 30s. Close window to stop.")
        while True:
            plot(path, ax, live=True)
            fig.canvas.draw()
            fig.canvas.flush_events()
            plt.pause(0.1)
            time.sleep(30)
    else:
        plot(path, ax)
        plt.show()


if __name__ == '__main__':
    main()
