from pathlib import Path
from model.rectified_flow import RectifiedFlow
from components.datawrapper import DataWrapper
import os
import torch
import numpy as np
import yaml
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"] = '1'

def get_sampled_data(checkpoint_path, device):
    # --- 미니 배치 크기 설정 ---
    # 이 값을 조절하여 메모리 사용량을 제어할 수 있습니다.
    mini_batch_size = 15
    
    # ... (설정 파일 및 모델 로드 부분은 동일) ...
    data_path = Path("/fast_storage/intern6/slices/")
    with open("/home/intern6/T1FlAIR/config.yaml", 'r') as file:
        config = yaml.safe_load(file)
    print("Config loaded.")
    
    print("Loading checkpoint to CPU...")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    model = RectifiedFlow(device=device, config=config)
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device)
    print("Model setup complete and moved to GPU.")

    model.eval()
    datawrapper = DataWrapper(
        file_path=config['data']['path'],
        mode='test',
        config=config
    )

    with torch.no_grad():
        for subject_index in tqdm(range(0, 920), desc="Processing Subjects"):
            subject_path = data_path / f"subject_{subject_index}" / "RF/"
            if subject_path.is_dir():
                print(f"pass subject_path")
                continue
            subject_path.mkdir(parents=True, exist_ok=True)
            
            # 1. 한 subject의 모든 슬라이스와 경로를 리스트에 우선 모읍니다.
            t1_slice_list = []
            slice_path_list = []
            
            for z_index in range(0, 15):
                data = datawrapper.get_data(subject_index, z_index)
                t1_slice_list.append(data['t1'])
                slice_path_list.append(subject_path / f"slice_{z_index}.npy")

            if not t1_slice_list:
                continue
            
            # --- 미니 배치 처리 루프 추가 ---
            print(f"  - Subject {subject_index}: Processing {len(t1_slice_list)} slices in mini-batches of {mini_batch_size}...")
            
            # 2. 전체 슬라이스 리스트를 mini_batch_size 크기로 잘라서 처리합니다.
            for i in range(0, len(t1_slice_list), mini_batch_size):
                # 현재 처리할 미니 배치만큼 슬라이스와 경로를 잘라냅니다.
                mini_batch_slices = t1_slice_list[i : i + mini_batch_size]
                mini_batch_paths = slice_path_list[i : i + mini_batch_size]

                # 3. 미니 배치를 하나의 텐서로 합치고 GPU로 보냅니다.
                batch_t1_tensor = torch.stack(mini_batch_slices).to(device)
                
                # 4. 미니 배치에 대해 construct를 실행합니다.
                sampling_steps = config['training']['sampling_steps_for_reflow']
                batch_output_tensor = model.construct(batch_t1_tensor, sampling_steps)

                # 5. 결과로 나온 미니 배치를 하나씩 저장합니다.
                for j in range(len(batch_output_tensor)):
                    slice_path = mini_batch_paths[j]
                    output_numpy = batch_output_tensor[j].cpu().numpy()
                    np.save(slice_path, output_numpy)
            
            print(f"  - Subject {subject_index} saved.")
    
    print("All data generation complete.")


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    checkpoint_path_str = "experiments/exp002_augmentation/checkpoint_epoch_best.pth"
    get_sampled_data(checkpoint_path=checkpoint_path_str, device=device)