import ants
import os
import numpy as np
import nibabel as nib

def register(subject_path):
    files = os.listdir(subject_path)
    t1_file =  next((f for f in files if 'T1' in f), None)
    flair_file = next((f for f in files if 'FLAIR' in f), None)
    t1 = ants.image_read(os.path.join(subject_path,t1_file))
    flair = ants.image_read(os.path.join(subject_path,flair_file))
    reg = ants.registration(
        fixed = flair,
        moving = t1,
        type_of_transform = 'SyN'
    )
    save_path = os.path.join(subject_path,('registered_' + str(t1_file)))
    ants.image_write(reg['warpedmovout'], save_path)

if __name__ == "__main__":
    dataset_path = "/fast_storage/intern6/t1_flair/ideal_shape"
    i = 0
    for subject in sorted(os.listdir(dataset_path)):
        subject_path = os.path.join(dataset_path, subject)

        if next((f for f in os.listdir(subject_path) if 'registered' in f), None) is not None:
            print(f"Skipping {subject_path} as it is already registered.")
            i+= 1
            continue
        print(f"start {subject_path}")
        register(subject_path)
        print(f"Registered {subject_path}-------------- {i}")
        i += 1
   