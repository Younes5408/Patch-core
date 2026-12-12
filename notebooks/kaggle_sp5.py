"""Confirmation SP5 sur Kaggle. SP5_SOURCE contient le code et la configuration de cette session."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import yaml


def main():
    root = Path(os.environ['SP5_SOURCE'])
    config = root/'configs/sp5.yaml'
    settings = yaml.safe_load(config.read_text())
    inputs = Path('/kaggle/input')
    train, = inputs.rglob('bottle/train/good')
    if not torch.cuda.is_available():
        raise RuntimeError('GPU Kaggle requis')
    if settings['backbone'] == 'wrn50':
        weights, = inputs.rglob('wide_resnet50_2-95faca4d.pth')
        checkpoints = Path(torch.hub.get_dir())/'checkpoints'
        checkpoints.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(weights, checkpoints/weights.name)
    else:
        weights, = inputs.rglob('dinov2_vits14_pretrain.pth')
        code, = inputs.rglob('dinov2/hub/backbones.py')
        package = Path('/tmp/lightshift-dinov2')
        package.mkdir(exist_ok=True)
        (package/'dinov2').symlink_to(code.parents[1],target_is_directory=True)
        (package/weights.name).symlink_to(weights)
        os.environ['LIGHTSHIFT_DINOV2'] = str(package)
    subprocess.run([sys.executable,'-m','lightshift.run','--config',str(config),'--data-root',
                    str(train.parents[2]),'--run-dir','/kaggle/working/results/'+settings['run_name']],
                   cwd=root,check=True)


if __name__ == '__main__':
    main()
