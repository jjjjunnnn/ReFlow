import re
from pathlib import Path
from typing import List
import matplotlib.pyplot as plt

# Pattern strictly for lines like: "Validation loss: 3.000e-03" (case-insensitive)
_VALID_LOSS_PATTERN = re.compile(r"^\s*Validation\s+loss\s*[:=]\s*([+-]?(?:\d*\.\d+|\d+)(?:[eE][+-]?\d+)?)\s*$", re.IGNORECASE)

def extract_validation_losses(log_path: str) -> List[float]:
    """Extract validation losses (numbers following 'Validation loss:') in order.

    Args:
        log_path: path to log file
    Returns:
        List of validation loss values (float). Empty if none found.
    """
    path = Path(log_path)
    if not path.is_file():
        raise FileNotFoundError(f"Log file not found: {log_path}")

    vals: List[float] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = _VALID_LOSS_PATTERN.match(line)
            if m:
                try:
                    vals.append(float(m.group(1)))
                except ValueError:
                    continue
    return vals

def plot_validation_loss_from_log(log_path: str, start_epoch: int = 1) -> List[float]:
    """Plot validation loss per validation event (typically per epoch).

    Args:
        log_path: path to log
        start_epoch: 1-based epoch index to start plotting (default 1)
    Returns:
        List of plotted validation losses after slicing
    """
    vals = extract_validation_losses(log_path)
    if not vals:
        print("No validation loss values found.")
        return vals

    start_idx = max(0, start_epoch - 1)
    if start_idx >= len(vals):
        print(f"Start epoch {start_epoch} exceeds recorded validation points {len(vals)}.")
        return []

    sliced = vals[start_idx:]
    epochs = list(range(start_idx + 1, start_idx + 1 + len(sliced)))

    plt.figure(figsize=(7,4))
    plt.plot(epochs, sliced, marker='o', color='#d62728', linewidth=1, markersize=4, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Loss')
    plt.title(f'Validation Loss (from epoch {start_idx + 1})')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()
    return sliced

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print('Usage: python visualize/validation_loss_graph.py <path/to/log.txt> [start_epoch]')
        raise SystemExit(1)
    log = sys.argv[1]
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    plot_validation_loss_from_log(log, start_epoch=start)
