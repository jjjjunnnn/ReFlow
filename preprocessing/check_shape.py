import nibabel as nib
path = 'test' 
import os
import numpy as np
folders = [os.path.join(path, folder) for folder in os.listdir(path) ]
for folder in folders:
    files = [os.path.join(folder, f) for f in os.listdir(folder)]
    for f in files:

        if f.split('\\')[-1].startswith('T1'):
               
                img = nib.load(f)


                header = img.header

                voxel_spacing = header.get_zooms()  # (x, y, z)
                shape = img.shape  # (x, y, z)

                z_range_mm = voxel_spacing[2] * shape[2]
                x_range_mm = voxel_spacing[0] * shape[0]
                y_range_mm = voxel_spacing[1] * shape[1]
                print('T1:', shape, z_range_mm, x_range_mm, y_range_mm)
        if f.split('\\')[-1].startswith('FLAIR'):
            img = nib.load(f)



            header = img.header

            voxel_spacing = header.get_zooms()  # (x, y, z)
            shape = img.shape  # (x, y, z)

            z_range_mm = voxel_spacing[2] * shape[2]
            x_range_mm = voxel_spacing[0] * shape[0]
            y_range_mm = voxel_spacing[1] * shape[1]
            print('FLAIR:', shape, z_range_mm, x_range_mm, y_range_mm)
        if f.split('\\')[-1].startswith('registered'):
            img = nib.load(f)



            header = img.header

            voxel_spacing = header.get_zooms()  # (x, y, z)
            shape = img.shape  # (x, y, z)

            z_range_mm = voxel_spacing[2] * shape[2]
            x_range_mm = voxel_spacing[0] * shape[0]
            y_range_mm = voxel_spacing[1] * shape[1]
            print('FLAIR:', shape, z_range_mm, x_range_mm, y_range_mm)