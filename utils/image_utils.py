import torch
import cv2
# from skimage.metrics import structural_similarity as ssim
from pytorch_msssim import ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from torchvision.transforms.functional import pad

def torchPSNR(tar_img, prd_img):
    imdff = torch.clamp(prd_img, 0, 1) - torch.clamp(tar_img, 0, 1)
    rmse = (imdff**2).mean().sqrt()
    ps = 20*torch.log10(1/rmse)
    # ps = psnr(tar_img, prd_img)
    return ps

def torchSSIM(tar_img, prd_img):
    return ssim(tar_img, prd_img, data_range=1.0, size_average=True)
    #print(tar_img.shape)
    # return torchvision.metrics.SSIM(data_range: Union[int, float] = 1, win_size: int = 11, win_sigma: float = 1.5, k1: float = 0.01, k2: float = 0.03, nonnegative_ssim: bool = False, eps: float = 1e-8, reduction: str = 'mean')
    # return ssim(tar_img, prd_img, data_range=1.0, size_average=True)
def save_img(filepath, img):
    cv2.imwrite(filepath, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

def pad_img(img, padded_size):
    C, H, W = img.shape
    pad_size = [(padded_size[0]-H) // 2, (padded_size[1]-W) // 2]
    return pad(img, pad_size)