import numpy as np
import torch

class MetricController:
    def __init__(
        self
    )->None:
        # Store a list of 1D numpy arrays for each metric (per-sample values)
        self.state_dic: dict[str, list[np.ndarray]] = {}
    
    def reset(self) -> None:
        self.state_dic = {}
    
    def add(
            self,
            metric_name: str,
            value: torch.Tensor
    )-> None:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Value must be a torch.Tensor, got {type(value)}")
        if not isinstance(metric_name, str):
            raise TypeError(f"Metric name must be a string, got {type(metric_name)}")
        if metric_name not in self.state_dic:
            self.state_dic[metric_name] = []
        # Expect shape (B, 1, 1, 1)
        expected_shape = (None, 1, 1, 1)
        if value.dim() != len(expected_shape) or not all(
            (dim is None or value.shape[i] == dim) for i, dim in enumerate(expected_shape)
        ):
            raise ValueError(f"Value shape {tuple(value.shape)} does not match expected shape {expected_shape}")
        value_np = value.detach().cpu().numpy().reshape(-1)  # (B,)
        self.state_dic[metric_name].append(value_np)

    def _concat(self, key: str) -> np.ndarray:
        if key not in self.state_dic or len(self.state_dic[key]) == 0:
            raise KeyError(f"Metric '{key}' not found in state dictionary.")
        return np.concatenate(self.state_dic[key], axis=0)

    def _concat_recent(self, key: str, batches: int) -> np.ndarray:
        if key not in self.state_dic or len(self.state_dic[key]) == 0:
            raise KeyError(f"Metric '{key}' not found in state dictionary.")
        if batches <= 0:
            return self._concat(key)
        recent_list = self.state_dic[key][-batches:]
        return np.concatenate(recent_list, axis=0)

    def mean(self, key: str) -> float:
        concatenated = self._concat(key)
        return float(np.mean(concatenated))
    
    def std(self, key: str) -> float:
        concatenated = self._concat(key)
        return float(np.std(concatenated))

    def mean_recent(self, key: str, batches: int) -> float:
        concatenated = self._concat_recent(key, batches)
        return float(np.mean(concatenated))

    def std_recent(self, key: str, batches: int) -> float:
        concatenated = self._concat_recent(key, batches)
        return float(np.std(concatenated))