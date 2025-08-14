from pathlib import Path
import nibabel as nib
import numpy as np
import shutil
def normalize_and_slice(data_path,type:str):
    data = nib.load(str(data_path)).get_fdata()
    min_val, max_val = np.min(data), np.max(data)
    data = (data - min_val) / (max_val - min_val) if max_val > min_val else data
    output_path = Path("D:/slices/") / f"{data_path.parent.name}" / f"normalized_{type}/"
    save_as_slices(data, output_path)

def save_as_slices(data,output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for i in range(data.shape[2]):
        slice_data = data[:, :, i]
        np.save(output_dir / f"slice_{i}.npy", slice_data)
def reindexing(path):
    input_path = Path(path)
    output_path = Path("D:/clear_slices/")
    output_path.mkdir(parents=True, exist_ok=True)
    i = 0
    for subject in input_path.iterdir():
        new_path = output_path / f"subject_{i}"
        
        subject.rename(new_path)
        i += 1
if __name__ == "__main__":
    input_path = Path("/fast_storage/intern6/slices/")
    output_path = Path("/fast_storage/intern6//")
    # reindexing(input_path)
    lost_index = [926,927,929,931,933,935,945,957,976]

    i=0
    for subject in input_path.iterdir():
       

        
        for folders in subject.iterdir():
            
            if str(folders.name) == "RF":
                d = Path(output_path / subject.name / "mask")
                i+=1
                # shutil.copytree(folders,d)
                # print(index)
        

    print(i)