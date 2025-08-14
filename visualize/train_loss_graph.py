import re
from pathlib import Path
from typing import List
import numpy as np
import matplotlib.pyplot as plt


_LOSS_PATTERN = re.compile(r"\bloss\b\s*[:=]\s*([+-]?(?:\d*\.\d+|\d+)(?:[eE][+-]?\d+)?)")


def extract_losses_from_log(log_path: str) -> List[float]:
    """Read log.txt and extract loss values in order.

    Matches tokens like "loss: 1.23e-03" or "loss = 0.001" (case-insensitive for 'loss').
    Returns a list of floats (possibly empty if nothing found).
    """
    path = Path(log_path)
    if not path.is_file():
        raise FileNotFoundError(f"Log file not found: {log_path}")

    losses: List[float] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = _LOSS_PATTERN.search(line)
            if m:
                try:
                    losses.append(float(m.group(1)))
                except ValueError:
                    # Skip unparsable numbers
                    continue
    return losses


def plot_loss_from_log(log_path: str, start: int = 1, interval: int = 1) -> List[float]:
    """Extract 'loss' values from a log file and plot them from a specific step.

    Args:
        log_path: Path to log.txt
        start: 1-based step index to start plotting from (default: 1)

    Returns:
        The extracted list of loss values actually plotted (after slicing)
    """
    all_losses = extract_losses_from_log(log_path)
    if not all_losses:
        print("No loss values found in the log.")
        return all_losses

    # Convert to 0-based index and clamp
    start_idx = max(0, int(start) - 1)
    if start_idx >= len(all_losses):
        print(f"Start step {start} exceeds number of points {len(all_losses)}.")
        return []
    mean_losses = []
    for i in range(len(all_losses) - interval + 1):
        mean_losses.append(np.mean(all_losses[i:i+interval]))
    losses = mean_losses[start_idx:]
    
    x = list(range(start_idx + 1, start_idx + 1 + len(losses)))
    plt.figure(figsize=(8, 4.5))
    # Plot with markers for each point and a connecting line
    plt.plot(x, losses, label="loss", color="#1f77b4", marker="o", markersize=3, linewidth=1)
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title(f"Training Loss from Log (from step {start_idx + 1})")
    plt.grid(True, alpha=0.3)
    plt.legend()

    # Always show for Jupyter usage
    plt.show()

    return losses


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python visualize/train_loss_graph.py <path/to/log.txt> [start_step]")
        sys.exit(1)
    log = sys.argv[1]
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    plot_loss_from_log(log, start=start)
