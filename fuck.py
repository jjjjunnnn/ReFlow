from pathlib import Path


from components.datawrapper import DataWrapper
import os
import torch
import numpy as np
import yaml
import shutil

# 1. 환경 변수는 반드시 torch 임포트 전에 설정해야 합니다.
# 2. 'DEVICE'가 아닌 'DEVICES'가 올바른 키입니다.
os.environ["CUDA_VISIBLE_DEVICES"] = '1'

def get_sampled_data(checkpoint_path, device):
    data_path = Path("/fast_storage/intern6/slices/")
    
    # 설정 파일 로드
    with open("/home/intern6/T1FlAIR/config.yaml", 'r') as file:
        config = yaml.safe_load(file)
    print("Config loaded.")
    
    # 3. 체크포인트를 CPU로 먼저 안전하게 불러옵니다.
    print("Loading checkpoint to CPU...")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # 4. 모델 구조를 만들고 CPU에서 가중치를 로드합니다.

    datawrapper = DataWrapper(
        file_path=config['data']['path'],
        mode='test',
        config=config
    )
    index = []
    # 8. torch.no_grad()로 감싸서 메모리 효율을 높입니다.
    with torch.no_grad():
        for subject_index in range(0,920):
            index.append((subject_index,datawrapper.get_data(subject_index,0)))
    i = 0
    print(index)
    # for pair in index:

    #     prior_path = data_path / f"subject_{pair[0]}" / "RF_z1_samples"
    #     target_path = data_path / f"subject_{pair[1]}" / "RF"
    #     if target_path.is_dir():
    #         continue
    #     if prior_path.exists() :
    #         print(f"Processing Subject: {pair[0]} -> {pair[1]}")
    #         prior_path.mkdir(parents=True, exist_ok=True)

       
    #         shutil.copytree(prior_path,target_path)
    #         i+=1
    # print(i)
def clear_mask():
    brain_path = Path("/fast_storage/intern6/brain_slices/")
    target_path = Path("/fast_storage/intern6/slices")
    index_pair = []
    i = 0
    for subject in sorted(os.listdir(brain_path)):
     
        subject = Path(os.path.join(brain_path,subject))
        index_pair.append((i,int(str(subject.name).split("_")[-1])))
        i+=1
    j=0
    for pair in index_pair:

        prior_path = brain_path / f"subject_{pair[1]}" / 'T1_mask'
        out_path = target_path / f'subject_{pair[0]}' / 'T1_mask'
        if out_path.is_dir():
            print(f"already exits{out_path}")
            continue
      
            
        print(f"process {prior_path} -> {out_path}")            
        shutil.copytree(prior_path,out_path)

            


if __name__ == "__main__":
    # 사용 가능한 GPU가 있으면 cuda:0을 사용하고, 없으면 cpu를 사용합니다.
    # os.environ 설정으로 인해 실제로는 GPU 1번이 cuda:0으로 매핑됩니다.
    # device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # print(f"Using device: {device}")
    
    # checkpoint_path_str = "experiments/exp002_augmentation/checkpoint_epoch_best.pth"
    # get_sampled_data(checkpoint_path=checkpoint_path_str, device=device)
    # clear_mask()
    pass