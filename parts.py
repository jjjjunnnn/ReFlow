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

def log_summary(
        init_time: float,
        stat: MetricController,
        log_std: bool = False,
        recent_batches: int | None = None,
)-> None:
    spend_time = time.time() - init_time
    parts = []
    for key in stat.state_dic:
        if recent_batches is not None:
            if log_std:
                parts.append(f"{key}: {stat.mean_recent(key, recent_batches):0.3e} ± {stat.std_recent(key, recent_batches):0.3e}")
            else:
                parts.append(f"{key}: {stat.mean_recent(key, recent_batches):0.3e}")
        else:
            if log_std:
                parts.append(f"{key}: {stat.mean(key):0.3e} ± {stat.std(key):0.3e}")
            else:
                parts.append(f"{key}: {stat.mean(key):0.3e}")
    print(", ".join(parts))
def save_checkpoint(
        network,
        optimizer,
        config,
        epoch:int | None = None
        
)->None:
    if epoch is None:
        epoch = 'best'
    save_folder =  Path(config["experiment"]["save_dir"]) / Path(config["experiment"]["name"])
    save_folder.mkdir(parents=True, exist_ok=True)
    checkpoint_file_path = save_folder / f"checkpoint_epoch_{epoch}.pth"
    checkpoint = {
        "epoch": epoch,
        "state_dict": network.state_dict(),
        "config": config,
        "optimizer": optimizer.state_dict()
    }
    torch.save(checkpoint, checkpoint_file_path)

@safe_run
@timer
def train_epoch(
        train_state: MetricController,
        train_loader: DataLoader,
        network : RectifiedFlow,
        optimizer,
        device,
        config
)->None:
    loss_func = nn.MSELoss(reduction='none')
    network.train()
    img_cnt = 0
    logging_cnt = 0
    # Determine recent window (in batches) for logging; default to 10
    recent_window_batches = int(config.get('training', {}).get('log_window_batches', 10))
    for data in train_loader:
        optimizer.zero_grad()
        t1 = data["t1"].to(device)
        flair = data["flair"].to(device)
        # t1_mask = data["t1_mask"].to(device)
        # flair_mask = data["flair_mask"].to(device)
        out = network(t1, flair)
        output, target = out['output'], out['target']
        loss_map = loss_func(output, target)
        loss = torch.mean(loss_map, dim=(1, 2, 3), keepdim=True)
        torch.mean(loss).backward()
        optimizer.step()
        train_state.add("loss", loss)

        img_cnt += t1.shape[0]
        if img_cnt >= (config['training']['training_log_step'] * logging_cnt):
            logging_cnt += 1
            # Log recent window instead of epoch-wide moving average
            log_summary(
                config['training']['init_time'],
                train_state,
                recent_batches=recent_window_batches
            )
    # End of epoch summary (epoch-wide)
    log_summary(
        config['training']['init_time'],
        train_state
    )
@safe_run

def validation_part(
        train_state: MetricController,
        train_loader: DataLoader,
        network : RectifiedFlow,
        optimizer,
        device,
        config,
        epoch:int
)->None:
    loss_func = nn.MSELoss(reduction='none')
    network.eval()

    for data in train_loader:
        optimizer.zero_grad()
        t1 = data["t1"].to(device)
        flair = data["flair"].to(device)
        # t1_mask = data["t1_mask"].to(device)
        # flair_mask = data["flair_mask"].to(device)
        out = network(t1, flair)
        output, target = out['output'], out['target']
        loss_map = loss_func(output, target)
        loss = torch.mean(loss_map, dim=(1, 2, 3), keepdim=True)
        train_state.add("loss", loss)
    log_summary(
        config['training']['init_time'],
        train_state
    )
    avg_loss = train_state.mean("loss")
    # Visualize one validation batch (first batch by default) using the unified inference helper
    try:
        if config.get('training', {}).get('visualize_validation', True):
            # Use batch_index=0 and mode='validation'; small batch=1 for clarity
            img_path = f"/home/intern6/T1FlAIR/image/{config['experiment']['name']}/epoch_{epoch}" 
            inference(
                network=network,
                config=config,
                device=device,
                mode='validation',
                batch=3,
                batch_index=0,
                save_path = img_path
            )
    except Exception as e:
        print(f"[validation_part] visualization failed: {e}")
    return avg_loss


@safe_run
@timer
def test_part(
        epoch:int,
        train_state: MetricController,
        train_loader : DataLoader,
        network : RectifiedFlow,
        device,
        config,
        sampling_step:int,
        save_dir:str | None,
        do_save:bool = False
)-> float:
    
    loss_func = nn.MSELoss(reduction='none')
    network.eval()
    total_loss = 0.0
    i=0
    with torch.no_grad():
        for data in train_loader:
            t1 = data["t1"].to(device)
            flair = data["flair"].to(device)
            mask = data["mask"].to(device)
            print(f"Processing batch {i+1}/{len(train_loader)}")
            i+=1
            # flair_mask = data["flair_mask"].to(device)
            output  = network.construct(t1,sampling_steps = sampling_step)
            valid_pixels = mask.sum(dim=(1, 2, 3), keepdim=True)       # mask=1인 개수
            total_pixels = mask.shape[1] * mask.shape[2] * mask.shape[3]  # 배치별 전체 개수
            total_pixels = torch.tensor(total_pixels, device=mask.device).view(1, 1, 1, 1)

            scale_factor = total_pixels / (valid_pixels + 1e-8)
            loss = loss_func(output * mask,flair * mask)
            loss = torch.mean(loss,dim = (1, 2, 3),keepdim=True) * scale_factor
            train_state.add("loss", loss)
            train_state.add("psnr", calculate_psnr(output ,flair,mask))
            train_state.add("ssim", calculate_ssim(output,flair,mask))
            total_loss += loss.mean().item() * t1.shape[0]

        if do_save and save_dir is not None:
            save_test_result(
                epoch,
                train_state,
                save_dir
            )
        log_summary(
            config['training']['init_time'],
            train_state
        )
        avg_loss = total_loss / len(train_loader.dataset)
    return avg_loss


def save_test_result(
        epoch:int,
        train_state: MetricController,
        save_dir:str
)->None:
    """
    save the files
    first: metrics(l2loss and ssim and psnr)
    second: output & target images
    """
    save_folder = Path(save_dir) / f"test_epoch_{epoch}/"
    save_folder.mkdir(parents=True, exist_ok=True)
    metrics_file_path = save_folder / "metrics.txt"
    with open(metrics_file_path, "w") as f:
        for key in train_state.state_dic:
            f.write(f"{key}: {train_state.mean(key):0.3e}\n")
    
    # Save output and target images if needed
    # This part is left as a placeholder for actual image saving logic
    # e.g., using torchvision.utils.save_image or similar methods

def _strip_module_prefix(state_dict: dict) -> dict:
    """Remove 'module.' prefix added by DataParallel/DDP if present."""
    return { (k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items() }



@safe_run
@timer
def inference_from_checkpoint(
        checkpoint_path: str,
        test_state: MetricController,
        test_loader: DataLoader,
        device,
        config,
        save_dir: str | None = None,
        do_save: bool = False,
        use_ckpt_config: bool = False,
        strict_load: bool = False,
) -> float:
    """Load a checkpoint (.pth) and run inference on the given DataLoader.

    - Respects the saved structure: {'epoch','state_dict','config','optimizer'}
    - Handles 'module.' prefixes in keys
    - Optionally use config from checkpoint
    - Optionally relax strict_load when architectures slightly differ
    """
    ckpt = _load_checkpoint(checkpoint_path, device)
    epoch = ckpt.get("epoch", 0)
    ckpt_cfg = ckpt.get("config")

    # Choose config to instantiate the model
    net_cfg = ckpt_cfg if use_ckpt_config and ckpt_cfg is not None else config
    network = RectifiedFlow(device=device, config=net_cfg)

    # Prepare and load weights
    state_dict = _strip_module_prefix(ckpt["state_dict"]) 
    load_res = network.load_state_dict(state_dict, strict=strict_load)
    try:
        missing, unexpected = load_res.missing_keys, load_res.unexpected_keys  # type: ignore[attr-defined]
        if (missing or unexpected):
            print(f"Warning: missing_keys={missing}, unexpected_keys={unexpected}")
    except Exception:
        pass

    # Inference
    loss_func = nn.MSELoss(reduction='none')
    network.eval()

    total_loss = 0.0
    total_count = 0

    with torch.no_grad():
        for data in test_loader:
            t1 = data["t1"].to(device)
            flair = data["flair"].to(device)
            output = network.construct(t1)

            loss = loss_func(output, flair)
            loss = torch.mean(loss, dim=(1, 2, 3), keepdim=True)  # (B,1,1,1)

            test_state.add("loss", loss)
            test_state.add("psnr", calculate_psnr(output, flair))
            test_state.add("ssim", calculate_ssim(output, flair))

            total_loss += loss.sum().item()
            total_count += t1.shape[0]

    if do_save and save_dir is not None:
        save_test_result(int(epoch) if isinstance(epoch, int) else 0, test_state, save_dir)

    # Robust logging init_time fallback
    init_time = (config.get('training', {}).get('init_time')
                 if isinstance(config, dict) else None)
    if not init_time:
        init_time = time.time()
    log_summary(init_time, test_state)

    avg_loss = total_loss / max(total_count, 1)
    return avg_loss


def inference(
        network,
        config,
        save_path,
        device:str = 'cpu',
        mode: str = 'test',
        batch: int = 1,
        batch_index: int = 0,
       
) -> None:
    """Visualize a single batch (or sample) from the specified dataset split.

    Args:
        network: RectifiedFlow model (already loaded)
        config: global config
        device: device string
        mode: one of 'test' | 'validation' | 'train'
        batch: batch size for visualization loader
        batch_index: which batch (0-based) to visualize
    """
    # Safety: only allow known modes
    if mode not in { 'test', 'validation', 'train' }:
        raise ValueError(f"Unsupported mode for inference visualization: {mode}")

    network.to(device)
    network.eval()
    # Disable shuffling for deterministic selection
    dataloader, dataset, data_len = get_data_wrapper_loader(
        file_path=config['data']['path'],
        config=config,
        mode=mode,
        batch=batch,
        num_workers=config['training']['num_workers'],
        shuffle=False,
    )
    if batch_index < 0:
        raise ValueError("batch_index must be >= 0")
    picked = None
    with torch.no_grad():
        for i, data in enumerate(dataloader):
            if i == batch_index:
                picked = data
                break
        if picked is None:
            raise ValueError(f"batch_index {batch_index} exceeds total batches for mode '{mode}'")
        t1 = picked['t1'].to(device)
        flair = picked['flair'].to(device)
        output = network.construct(t1)
        visualize_triplet_batch(
            output=output,
            source=t1,
            target=flair,
            img_path = save_path
        )
    return None


def load_checkpoint(
        path:str,
        device:str = 'cpu')-> dict: 
    
    """Load a checkpoint from the given path."""
    
    checkpoint = torch.load(path , map_location = device)
    model = RectifiedFlow(
        device=device,
        config=checkpoint['config']
    )
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters())
    optimizer.load_state_dict(checkpoint['optimizer'])

    epoch = checkpoint['epoch']
    return{
        'model': model,
        'optimizer': optimizer,
        'epoch': epoch,
        'config': checkpoint['config']
    }

def visualize_triplet_batch(
        output: torch.Tensor,
        source: torch.Tensor,
        target: torch.Tensor | None = None,
        max_samples: int = 6,
        img_path: str | None = None,
        cmap: str = 'gray',
) -> None:
    save_path = img_path
    """Visualize batch triplets: source (input), output (prediction), target (optional).

    Expects tensors shaped (B, C, H, W). If C==2, displays magnitude; if C>1, shows the first channel.
    """
    # Local import to avoid adding global deps
    import matplotlib.pyplot as plt  # type: ignore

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
    cols = 3 if has_target else 2
    plt.figure(figsize=(4 * cols, 3 * n))

    for i in range(n):
        src_img = _to_2d_img(source, i)
        out_img = _to_2d_img(output, i)
        # Source
        plt.subplot(n, cols, i * cols + 1)
        plt.imshow(src_img, cmap=cmap,vmin=0,vmax=1 )
        plt.axis('off')
        plt.title('Source')
        # Output
        plt.subplot(n, cols, i * cols + 2)
        plt.imshow(out_img, cmap=cmap,vmin=0,vmax=1)
        plt.axis('off')
        plt.title('Output')
        # Target (optional)
        if has_target:
            tgt_img = _to_2d_img(target, i)
            plt.subplot(n, cols, i * cols + 3)
            plt.imshow(tgt_img, cmap=cmap,vmin=0,vmax=1)
            plt.axis('off')
            plt.title('Target')

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
