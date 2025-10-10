import torchvision
import yaml
import argparse
from dataset import *
from torch.utils.data import DataLoader
from utils.dir_utils import mkdir, get_last_path
from utils.model_utils import load_checkpoint
from model.TH-Netmodel import THNet
from tqdm import tqdm
from utils.image_utils import torchPSNR, torchSSIM
import torchvision.transforms.functional as TF

def get_dataloader(opt_test):  
        loader = DataLoader(dataset=get_infer_data(opt_test['TEST_DIR'], {'patch_size': opt_test['TEST_PS']}),
                   batch_size=1, shuffle=False, num_workers=opt_test['NUM_WORKS'])
    return loader

def main(test_loader, opt_test):
    for i, (data, original_name) in enumerate(tqdm(test_loader)):
        input = data.to(device)
        with torch.no_grad():
            restored_SR,inter = model(input)
        # Use the first element of the original_name tuple for saving
        save_path = os.path.join(result_dir, str(original_name[0]) + '.png')
        torchvision.utils.save_image(restored_SR[0], save_path)
        torchvision.utils.save_image(inter[0], inter_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    with open('./configs/thnet.yaml', 'r') as config:
        opt = yaml.safe_load(config)
        opt_test = opt['TEST']
    device = opt_test['DEVICE']
    model_detail_opt = opt['MODEL_DETAIL']
    result_dir = os.path.join(opt_test['SAVE_DIR'], opt['TRAINING']['MODEL_NAME'], 'test_results')
    mkdir(result_dir)

    model = THNet(model_detail_opt).to(device)
    path_chk_rest = get_last_path(os.path.join(opt_test['SAVE_DIR'], opt['TRAINING']['MODEL_NAME'], 'models'), '_epoch900.pth')
    load_checkpoint(model, path_chk_rest)
    model.eval()

    test_loader = get_dataloader(opt_test)
    main(test_loader, opt_test)