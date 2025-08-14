import os
# Use GPU index 1; set before importing torch so CUDA_VISIBLE_DEVICES remaps it to cuda:0 internally
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
import torch
import torch.nn as nn
from common.wrapper import timer,safe_run
from components.metriccontroller import MetricController
import time
from pathlib import Path
from components.datawrapper import DataWrapper, get_data_wrapper_loader
from model.rectified_flow import RectifiedFlow
from torch.utils.data import DataLoader
from common.utils import calculate_psnr,calculate_ssim
import numpy as np
def visualize_triplet_batch(
        mask: torch.Tensor | None,
        output: torch.Tensor,
        source: torch.Tensor,
        target: torch.Tensor | None = None,
        max_samples: int = 6,
        save_path: str | None = None,
        cmap: str = 'gray',
        diff_scale_factor: float = 5.0,
) -> None:
    """
    Source, Output, Target과 그 차이를 시각화합니다.
    이미지는 왼쪽으로 90도 회전됩니다.
    """
    # Local imports
    import matplotlib.pyplot as plt
    import numpy as np

    def _to_2d_img(t: torch.Tensor, i: int) -> torch.Tensor:
        if t.dim() != 4:
            raise ValueError(f"Expected 4D tensor (B,C,H,W), got shape {tuple(t.shape)}")
        c = t.shape[1]
        if c == 1:
            return t[i, 0].detach().cpu()
        elif c == 2:
            a = t[i, 0]
            b = t[i, 1]
            return torch.sqrt(a * a + b * b).detach().cpu()
        else:
            return t[i, 0].detach().cpu()

    has_target = target is not None and isinstance(target, torch.Tensor) and target.numel() > 0
    bsz = output.shape[0]
    n = min(max_samples, bsz)
    
    cols = 4 if has_target else 2
    
    plt.style.use('dark_background')
    plt.figure(figsize=(4 * cols, 4 * n))

    for i in range(n):
        # 텐서 추출 및 회전
        src_img_tensor = _to_2d_img(source, i)
        out_img_tensor = _to_2d_img(output, i)
        mask_tensor = _to_2d_img(mask, i) if mask is not None else None

        src_img_rotated = np.rot90((src_img_tensor * mask_tensor).numpy(), k=1)
        out_img_rotated = np.rot90((out_img_tensor * mask_tensor).numpy(), k=1)

        # Source subplot
        plt.subplot(n, cols, i * cols + 1)
        plt.imshow(src_img_rotated, cmap=cmap,vmin=0, vmax=1)
        plt.axis('off')
        plt.title('Source (Rotated)')
        
        # Output subplot
        plt.subplot(n, cols, i * cols + 2)
        plt.imshow(out_img_rotated, cmap=cmap,vmin=0, vmax=1)
        plt.axis('off')
        plt.title('Output (Rotated)')
        
        # Target 및 Difference subplot
        if has_target:
            tgt_img_tensor = _to_2d_img(target, i)
            tgt_img_rotated = np.rot90((tgt_img_tensor * mask_tensor).numpy(), k=1)

            # Target subplot
            plt.subplot(n, cols, i * cols + 3)
            plt.imshow(tgt_img_rotated, cmap=cmap,vmin=0, vmax=1 )
            plt.axis('off')
            plt.title('Target (Rotated)')
            
            # --- 핵심 수정: Difference 이미지 계산 및 시각화 ---
            # 1. Output과 Target의 '절대' 차이 계산
            diff_tensor = torch.abs((out_img_tensor - tgt_img_tensor) * mask_tensor) if mask_tensor is not None else torch.abs(out_img_tensor - tgt_img_tensor)
            
            # 2. 배율(scale_factor) 적용 및 회전
            scaled_diff_rotated = np.rot90((diff_tensor * diff_scale_factor).numpy(), k=1)
            
            # 3. Difference subplot 생성 (컬러맵을 'gray'로 변경)
            plt.subplot(n, cols, i * cols + 4)
            plt.imshow(scaled_diff_rotated, cmap=cmap, vmin=0, vmax=1) # cmap='gray'
            plt.axis('off')
            plt.title(f'Difference (x{diff_scale_factor})')
            # ----------------------------------------------------

    plt.subplots_adjust(wspace=0.1, hspace=0.1)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
        plt.close()
    else:
        plt.show()
def select_device(prefer_index: int = 1) -> torch.device:
    """Return a torch.device preferring given CUDA index; fallback to available GPU or CPU."""
    if torch.cuda.is_available():
        if torch.cuda.device_count() > prefer_index:
            return torch.device(f'cuda:{prefer_index}')
        return torch.device('cuda:0')
    return torch.device('cpu')
def load_checkpoint(
        path:str,
        device:str = 'cpu')-> dict: 
    
    """Load a checkpoint from the given path."""

    checkpoint = torch.load(path, map_location=device)
    model = RectifiedFlow(
        device=device,
        config=checkpoint['config']
    )
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters())
    optimizer.load_state_dict(checkpoint['optimizer'])
    # Move optimizer state tensors to chosen device
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)
    epoch = checkpoint['epoch']
    return{
        'model': model,
        'optimizer': optimizer,
        'epoch': epoch,
        'config': checkpoint['config']
    }
def inference(
        network,
        config,
        optimizer = None,
        device: str = 'cpu',
        batch:int = 1,
        sampling_steps = 5,
        batch_index: int = 0,
        use_single_sample_index: int | None = None,
        seed: int | None = None,
        df: float = 1.0
) -> float:
    """Run inference on a fixed, reproducible sample or batch.

    Args:
        network: loaded RectifiedFlow model
        config: config dict
        device: 'cpu' or 'cuda' (already prepared outside)
        batch: batch size for DataLoader when using batch mode
        sampling_steps: (unused if model.construct handles internally)
        batch_index: which batch to pick (0-based) when iterating the DataLoader
        use_single_sample_index: if not None, bypass DataLoader and fetch exactly this dataset index
        seed: optional manual seed to enforce deterministic ordering when shuffle would be used
    """
    # Optional manual seed
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    network.to(device)
    network.eval()

    # Build test dataset/loader with shuffle disabled for reproducibility
    dataloader, dataset, data_len = get_data_wrapper_loader(
        file_path=config['data']['path'],
        config=config,
        mode='test',
        batch = batch,
        num_workers=config['training']['num_workers'],
        shuffle=False,
    )

    with torch.no_grad():
        if use_single_sample_index is not None:
            if use_single_sample_index < 0 or use_single_sample_index >= len(dataset):
                raise ValueError(f"use_single_sample_index {use_single_sample_index} out of range (0..{len(dataset)-1})")
            sample = dataset[use_single_sample_index]
            t1 = sample['t1'].unsqueeze(0).to(device)  # make batch dim
            flair = sample['flair'].unsqueeze(0).to(device)
            mask = sample['mask'].unsqueeze(0).to(device) if 'mask' in sample else None
        else:
            # Iterate to desired batch_index
            picked = None
            for i, batch_data in enumerate(dataloader):
                if i == batch_index:
                    picked = batch_data
                    break
            if picked is None:
                raise ValueError(f"batch_index {batch_index} exceeds number of batches.")
            t1 = picked['t1'].to(device)
            flair = picked['flair'].to(device)
            mask = picked['mask'].to(device) if 'mask' in picked else None
        # NOTE: RectifiedFlow.construct currently ignores sampling_steps param; adjust if signature updated.
        output = network.construct(t1,sampling_steps=sampling_steps)
        visualize_triplet_batch(
            mask = mask,
            output=output,
            source=t1,
            target=flair,
            diff_scale_factor=df,
        )
        # --- Metrics (PSNR / SSIM) 계산 ---
        # 빈(mask 없는) 텐서 처리
        if mask is not None and (not isinstance(mask, torch.Tensor) or mask.numel() == 0):
            mask_for_metric = None
        else:
            mask_for_metric = mask
        psnr = calculate_psnr(output, flair, mask_for_metric)  # (B,1,1,1)
        ssim = calculate_ssim(output, flair, mask_for_metric)  # (B,1,1,1)
        mse = torch.mean((output - flair) ** 2, dim=(1,2,3), keepdim=True)  # (B,1,1,1)
        psnr_mean = psnr.mean().item()
        ssim_mean = ssim.mean().item()
        mse_mean = mse.mean().item()
        print(f"Inference metrics -> MSE: {mse_mean:0.4e}, PSNR: {psnr_mean:0.4f}, SSIM: {ssim_mean:0.4f}")
    return psnr_mean  # 혹은 필요한 값으로 변경 가능

