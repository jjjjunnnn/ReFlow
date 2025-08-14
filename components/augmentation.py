import numpy as np
import torch
import random
import nibabel as nib
import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF
import os

def horizontal_flip(image1,image2,p=0.3):
    if random.random() < p:
        return torch.flip(image1, dims=[-2]), torch.flip(image2, dims=[-2])
    return image1, image2
def zero_pad(image, target_shape):
    return image

def intensity_variation(image, subject_index,z,r= 0.3):
    # scale = 1 + random.uniform(-r, r)
    seg_path = '/fast_storage/intern6/deepharmony_data/p1/p1_train_seg'
    segs = [f for f in os.listdir(seg_path) if f.endswith('.gz')]
    segs = sorted(segs)  # Ensure consistent order
    seg = nib.load(os.path.join(seg_path, segs[subject_index])).get_fdata()
    seg = seg[:,:,z]
    shape = image.shape



    seg = zero_pad(seg, target_shape=shape)
    seg = torch.tensor(seg, dtype=torch.float32)
    mask = (seg !=0).bool()
    fmin = torch.min(image[mask]).item()
    shift = random.uniform(-abs(fmin),abs(fmin))
    a = torch.ones_like(image, dtype=torch.float32) * shift

    offset = random.uniform(-r, r)  # Random offset in the range [-r, r]
    scale = 1 + offset
    if random.random() < 0.5:
       image[mask] = image[mask] * scale  # Apply scaling only to the masked region
    if random.random() < 0.5:
        image[mask] = image[mask] + a[mask]  # Apply offset only to the masked region
   
    return image
def rotate(image1,image2, r = 5):
    """
    Rotate the image by a given angle.
    
    """
    image1 = image1.unsqueeze(0)  # Add batch dimension
    image2 = image2.unsqueeze(0)  # Add batch dimension
    # Sample a scalar from N(0, (r/2)^2) and clamp to [-r, r]
    offset = torch.clamp(torch.normal(0.0, r / 2, size=(1,)), -r, r).item()
    angle = 1 + offset
    interpolation = TF.InterpolationMode.BILINEAR
    fill = 0
    return TF.rotate(image1, angle, interpolation=interpolation, fill=fill), TF.rotate(image2, angle, interpolation=interpolation, fill=fill)
def gaussian_noise(image,subject_index,z,sig = 0.05):
    seg_path = '/fast_storage/intern6/deepharmony_data/p1/p1_train_seg'
    segs = [f for f in os.listdir(seg_path) if f.endswith('.gz')]
    segs = sorted(segs)  # Ensure consistent order
    seg = nib.load(os.path.join(seg_path, segs[subject_index])).get_fdata()
    seg = seg[:,:,z]
    shape = image.shape
    seg = zero_pad(seg, target_shape=shape)
    
    seg = torch.tensor(seg, dtype=torch.float32)


    noise = torch.randn_like(image) * sig
    if random.random() < 0.4:
        return image + noise * seg
    else:
        return image 
    # return seg

def random_shift(image1,image2,range = 4):
    if random.random() < 0.5:
        mean = torch.tensor(0.0)
        std = torch.tensor(range / 2)
        shift_x = torch.clamp(torch.normal(mean, std), -range, range).item()
        shift_y = torch.clamp(torch.normal(mean, std), -range, range).item()
        shift_x = int(round(shift_x))
        shift_y = int(round(shift_y))
        image1 = TF.affine(image1.unsqueeze(0), angle=0, translate=(shift_x, shift_y), scale=1.0, shear=0).squeeze(0)
        image2 = TF.affine(image2.unsqueeze(0), angle=0, translate=(shift_x, shift_y), scale=1.0, shear=0).squeeze(0)
    
        return image1, image2
    else:
        return image1, image2

def random_zoom(image1, image2, zoom_range=(0.85, 1.15)):
    """
    두 이미지를 동일한 비율로 랜덤 확대/축소
    """

    scale = random.uniform(*zoom_range)   # 0.85~1.15 사이 랜덤
    #scale = 1 + torch.clamp(torch.normal(0.0, r/2, size=(1,)), -r, r).item()
    if random.random() < 0.5:
        image1 = TF.affine(image1.unsqueeze(0), angle=0, translate=[0,0], scale=scale, shear=[0.0,0.0]).squeeze(0)
        image2 = TF.affine(image2.unsqueeze(0), angle=0, translate=[0,0], scale=scale, shear=[0.0,0.0]).squeeze(0)
    return image1, image2
def data_augmentation(img1,img2):
    if random.random() < 0.5:
        img1, img2 = horizontal_flip(img1, img2,p=1)
    if random.random() < 0.5:
        img1, img2 = rotate(img1, img2,r = 5)
    # if random.random() < 0.3:
    #     img1, img2 = random_shift(img1, img2, range = 10)
    

    return img1,img2

















if __name__ == "__main__":
    # Example usage
    image = np.load('/fast_storage/intern6/test/subject_0/normalized_t1/slice_0.npy')
   
    image = torch.tensor(image, dtype=torch.float32)

    flip_data,_ = random_shift(image, image, range = 30)
    rotate_data,_ = rotate(image,image,r = 5)
    plt.subplot(1, 3, 1)
    plt.imshow(flip_data.squeeze(), cmap='gray')
    plt.title('Flipped Image')
    plt.subplot(1, 3, 2)
    plt.imshow(rotate_data.squeeze(), cmap='gray')
    plt.title('Rotated Image')
    plt.subplot(1, 3, 3)
    plt.imshow(image.squeeze(), cmap='gray')
    plt.title('original')
    plt.savefig('augmentation_example.png')
