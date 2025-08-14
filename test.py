from common.utils import *
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

from skimage.metrics import structural_similarity

def masked_ssim(output, target, mask, data_range=1.0, multichannel=False):
    """
    불리언 인덱싱을 사용하여 마스크된 영역에서만 직접 SSIM을 계산합니다.
    계산 과정에서 불필요한 중간 배열 생성을 피합니다.

    Args:
        output (np.ndarray): 비교할 첫 번째 이미지.
        target (np.ndarray): 비교할 두 번째 이미지 (참조 이미지).
        mask (np.ndarray): 계산할 영역을 지정하는 마스크 (1인 영역만 계산).
        data_range (float, optional): 입력 이미지의 데이터 범위. 기본값은 1.0.
        multichannel (bool, optional): 이미지가 다중 채널(예: RGB)인지 여부. 
                                     True일 경우 마지막 축이 채널로 간주됩니다. 기본값은 False.

    Returns:
        float: 마스크된 영역의 평균 SSIM 값.
    """
    # SSIM 전체 맵 계산
    # multichannel=True여도 ssim_map은 2D로 반환됩니다.
    _, ssim_map = structural_similarity(
        output,
        target,
        win_size=7,
        data_range=data_range,
        multichannel=multichannel,
        full=True
    )

    # mask가 1인 위치를 True로 하는 불리언 마스크를 생성
    boolean_mask = (mask == 1)

    # 마스크된 영역에 픽셀이 하나라도 있는지 확인
    if np.any(boolean_mask):
        # 불리언 마스크를 사용해 ssim_map에서 원하는 값들만 직접 추출하여 1D 배열 생성
        masked_values = ssim_map[boolean_mask]
        # 추출된 값들의 평균을 바로 계산
        return np.mean(masked_values)
    else:
        # 마스크된 영역이 없는 경우 0.0 반환
        return 0.0
def test(path: Path, range:int = 100):
    cnt = 0
    ssims = []
    losses = []
    psnrs = []
    for subject in path.iterdir():
        input_data_path = ''
        target_data_path = ''
        output_data_path = ''
        for folder in subject.iterdir():
            if folder.name =="RF":
                input_data_path = subject / 'normalized_t1'
                target_data_path = subject / 'normalized_flair'
                output_data_path = subject / 'RF'
                mask_path = subject / 'T1_mask'
                loss,ssim,psnr = calculate_metrics(input_data_path, target_data_path, output_data_path, mask_path)
                cnt +=1
                losses.append(loss)
                ssims.append(ssim)
                psnrs.append(psnr)
        if cnt > range:
            break
    return np.array(losses), np.array(ssims), np.array(psnrs)


def calculate_metrics(input_data_path, target_data_path, output_data_path, mask_path):
    ssims = []
    psnrs = []
    losses = []
    c = torch.nn.MSELoss()
    for z in range(15):
        input_data = get_slice_to_torch(input_data_path,z)
        output_data = get_slice_to_torch(output_data_path,z)
        target_data = get_slice_to_torch(target_data_path,z)
        mask_data = get_slice_to_torch(mask_path,z + 13)
        if z == 3:
            plt.subplot(1,4,1)
            plt.imshow(input_data.squeeze().cpu().numpy(), cmap='gray')
            plt.title('Input')
            plt.subplot(1,4,2)
            plt.imshow((output_data * mask_data).squeeze().cpu().numpy(), cmap='gray')
            plt.title('Output')
            plt.subplot(1,4,3)
            plt.imshow((target_data*mask_data).squeeze().cpu().numpy(),cmap = 'gray')
            plt.title('Target')
            plt.subplot(1,4,4)
            plt.imshow(mask_data.squeeze().cpu().numpy(), cmap='gray')
            plt.title('Mask')
            plt.savefig('/home/intern6/T1FlAIR/image/sample.png')
            plt.close()
        diff = ((output_data*mask_data - target_data * mask_data)**2).sum() / mask_data.sum()
        losses.append(diff.item())
        ssims.append(calculate_ssim(output_data, target_data, mask_data).item())
        psnrs.append(calculate_psnr(output_data, target_data, mask_data).item())


    return sum(losses) /len(losses),sum(ssims) / len(ssims) , sum(psnrs) / len(psnrs)

def get_slice_to_torch(path,z):
    img =torch.from_numpy(np.load(path / f'slice_{z}.npy')).to(torch.float32).squeeze().unsqueeze(0)

    return img.unsqueeze(0)


if __name__ == "__main__":
    path = Path("/fast_storage/intern6/slices")
    losses, ssims, psnrs = test(path , 30)
    print("Losses:", losses.mean(), "std:" , losses.std())
    print("SSIM:", ssims.mean(), "std:" , ssims.std())
    print("PSNR:", psnrs.mean(), "std:" , psnrs.std())