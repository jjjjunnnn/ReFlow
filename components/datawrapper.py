import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import os
import re  # added for numeric sorting of slice filenames
from typing import Dict, Tuple
from pathlib import Path
from components.augmentation import data_augmentation
import re
class DataWrapper(Dataset):
    def __init__(
        self,
        file_path: str,
        mode: str,
        config,

    ):
        super().__init__()
        self.mode = mode
        self.config = config
        # Only include directories
        sub_path = [os.path.join(file_path,f) for f in os.listdir(file_path)]
        self.subject_folders_path = sorted(sub_path , key=self.get_subject_index)
        if self.mode !='ReFlow':
            self.data_list = self.get_data_list()
        else:
            self.data_list = self.get_rf_data_list()
    def get_subject_index(self, path):
        return int(str(Path(path).name).split('_')[-1])
    def get_rf_data_list(self):
        data_list = []
        i = 0
        for subject_index in range(len(self.subject_folders_path)):
            for folder in os.listdir(self.subject_folders_path[subject_index]):
                if folder =='RF':
                   
                    for z in range(15):
                        data_list.append((subject_index, z))
        return data_list


    def get_data_list(self):
        data_list: list[Tuple[int, int]] = []  # (subject_index, z_index)
        if self.mode == 'train':
            start_index = 0
            end_index = self.config['data']['split']['train'] - 1
        elif self.mode == 'validation':
            start_index = self.config['data']['split']['train']
            end_index = start_index + self.config['data']['split']['validation'] - 1
        elif self.mode == 'test':
            start_index = self.config['data']['split']['train'] + self.config['data']['split']['validation']
            end_index = start_index + self.config['data']['split']['test'] - 1
            end_index  = start_index + 5
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        # print("start_index:", start_index, "end_index:", end_index)
        end_index = min(end_index, len(self.subject_folders_path) - 1)
        for subject_index in range(start_index, end_index + 1):
            subject_folder = self.subject_folders_path[subject_index]
            # Find an example T1 file to infer number of slices
            t1_file = None
            for fname in os.listdir(subject_folder):
                if fname.startswith(self.config['data']['T1_start_word']):
                    t1_file = os.path.join(subject_folder, fname)
                    break
            if t1_file is None:
                print("no T1 file found for subject:", subject_index)
                continue
            # Collect slice filenames and sort numerically by the index in the filename (e.g., slice_12.npy)
            slice_dir = os.path.join(subject_folder, t1_file)
            try:
                raw_names = os.listdir(slice_dir)
            except FileNotFoundError:
                print("no slices in T1 file for subject:", subject_index)
                continue
            # Filter to .npy (if needed) and extract numeric index
            def _extract_idx(name: str) -> int:
                m = re.search(r'(\d+)', name)
                return int(m.group(1)) if m else -1
            slice_names = [n for n in raw_names if n.endswith('.npy')]
            slice_names.sort(key=_extract_idx)
            # After sorting, z becomes the positional index in sorted order
            for z, _fname in enumerate(slice_names):
                  # keep original range condition
                data_list.append((subject_index, z))
        return data_list

    def __getitem__(
        self,
        idx: int
    ) -> Dict[str, torch.Tensor]:
        subject_index, z_index = self.data_list[idx]
        subject_folder = Path(self.subject_folders_path[subject_index])

        mask = None
        t1 = None
        flair = None
        for folder in subject_folder.iterdir():
      
            if folder.name.startswith(self.config['data']['T1_start_word']):
                files = list(folder.glob('*.npy'))
                files.sort(key=lambda p: int(re.search(r'(\d+)', p.name).group(1)) if re.search(r'(\d+)', p.name) else -1)
                file = files[z_index]
                t1 = torch.tensor(np.load(file),dtype = torch.float32)
            elif folder.name.startswith(self.config['data']['FLAIR_start_word']) and self.mode !='ReFlow':
                files = list(folder.glob('*.npy'))
                files.sort(key=lambda p: int(re.search(r'(\d+)', p.name).group(1)) if re.search(r'(\d+)', p.name) else -1)
                file = files[z_index]
                flair = torch.tensor(np.load(file),dtype = torch.float32)
            elif folder.name =='RF' and self.mode == 'ReFlow':
             
                files = list(folder.glob('*.npy'))
                files.sort(key=lambda p: int(re.search(r'(\d+)', p.name).group(1)) if re.search(r'(\d+)', p.name) else -1)
                file = files[z_index]
                flair = torch.tensor(np.load(file),dtype = torch.float32)
              
                

            elif folder.name.startswith('T1_mask') and self.mode != "train" and self.mode !='ReFlow':
                files = list(folder.glob('*.npy'))
             
                files.sort(key=lambda p: int(re.search(r'(\d+)', p.name).group(1)) if re.search(r'(\d+)', p.name) else -1)
                
                file = files[z_index + 13]
                mask = torch.tensor(np.load(file),dtype = torch.float32)

        if t1 is None or flair is None:
            raise ValueError(f"Data not found for subject {subject_index} at z index {z_index}")
        if mask is None:
            pass
            # print(f"{self.mode} , no mask")
        # Ensure channel dimension [1, H, W]
        if t1.dim() != 3:
            t1 = t1.squeeze().unsqueeze(0)
        if flair.dim() != 3:
            flair = flair.squeeze().squeeze().unsqueeze(0)
        if mask is not None and mask.dim() == 2:
            mask = mask.unsqueeze(0)
    
        # if self.mode == "train" or self.mode =='ReFlow':
        #     t1,flair = data_augmentation(t1,flair)
        return {
            "t1": t1,
            "flair": flair,
            "mask": mask if mask is not None else torch.tensor([]),
         
        }
    
    def __len__(self) -> int:
        return len(self.data_list)
    
    def get_data(self,subject,z,rf:int = 0)-> dict:
        subject_index, z_index = subject,z
        subject_folder = Path(self.subject_folders_path[subject_index])
      
        mask = None
        t1 = None
        flair = None
        
        for folder in subject_folder.iterdir():
            
            if folder.name.startswith(self.config['data']['T1_start_word']):
                files = list(folder.glob('*.npy'))
                files.sort(key=lambda p: int(re.search(r'(\d+)', p.name).group(1)) if re.search(r'(\d+)', p.name) else -1)
                file = files[z_index]
                t1 = torch.tensor(np.load(file),dtype = torch.float32)
            elif folder.name.startswith(self.config['data']['FLAIR_start_word']):
                files = list(folder.glob('*.npy'))
                files.sort(key=lambda p: int(re.search(r'(\d+)', p.name).group(1)) if re.search(r'(\d+)', p.name) else -1)
                file = files[z_index]
                flair = torch.tensor(np.load(file),dtype = torch.float32)
            elif folder.name.startswith(self.config['data']['T1_mask_start_word']) and self.mode != "train":
                files = list(folder.glob('*.npy'))
                files.sort(key=lambda p: int(re.search(r'(\d+)', p.name).group(1)) if re.search(r'(\d+)', p.name) else -1)
                file = files[z_index]
                mask = torch.tensor(np.load(file),dtype = torch.float32)

        if t1 is None or flair is None:
            raise ValueError(f"Data not found for subject {subject_index} at z index {z_index}")
        if mask is None:
            pass
        # Ensure channel dimension [1, H, W]
        if t1.dim() == 2:
            t1 = t1.unsqueeze(0)
        if flair.dim() == 2:
            flair = flair.unsqueeze(0)
        if mask is not None and mask.dim() == 2:
            mask = mask.unsqueeze(0)

   
        return {
            "t1": t1,
            "flair": flair,
            "mask": mask if mask is not None else torch.tensor([]),
         
        }




def get_data_wrapper_loader(
            file_path: str,
            config,
            mode: str,
            batch: int,
            num_workers: int,
            shuffle: bool = True
            
    ) -> tuple[
        DataLoader,
        DataWrapper,
        int
    ]:
    dataset = DataWrapper(file_path, mode, config)
    dataloader = DataLoader(
        dataset,
        batch_size=batch,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
    return (
        dataloader,
        dataset,
        len(dataset)
    )