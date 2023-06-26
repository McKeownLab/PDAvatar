import sys
from pathlib import Path

import numpy as np
import random

from cg import COSCIGAN
import report

def run_with_random(nruns, offset = 0):
    """Run with random parameters within the given interval"""
    print(f'Will run {nruns} experiments')
    summary_dir = Path('../Results/summaries')
    summary_dir.mkdir(parents=True, exist_ok=True)
    n_samples = 150
    criterion = 'BCE'
    n_joints = 15
    noise_len = 66
    for irun in range(offset, nruns + offset):
        num_epochs = random.randint(30, 150)
        batch_size = random.choice((32, 64, 128, 256))
        print(f'batch_size : {batch_size}')
        generator_lr = random.uniform(1e-5, 0.0002)
        print(f'generator_lr : {generator_lr}')
        discriminator_lr = random.uniform(1e-5, 0.0002)
        print(f'discriminator_lr : {discriminator_lr}')
        central_discriminator_lr = random.uniform(2e-6, 0.002)
        print(f'central_discriminator_lr : {central_discriminator_lr}')
        gamma = random.uniform(0.5, 10)
        print(f'gamma : {gamma}')
        save_dir = f'../Results/Models/run_{irun}/'
        full_name = COSCIGAN(n_joints,
            num_epochs,
            batch_size,
            n_samples,
            criterion=criterion,
            generator_lr=generator_lr,
            discriminator_lr=discriminator_lr,
            central_discriminator_lr=central_discriminator_lr,
            gamma_value=gamma,
            noise_len=noise_len,
            save_dir=save_dir)
        print(full_name)

        model_basename = f'{full_name}_Generator'
        summary_path = summary_dir/f'run_{irun}.pdf'
        config = {}
        config['noise_len'] = noise_len
        config['n_time_steps'] = n_samples
        config['n_joints'] = n_joints
        report.experiment_summary(save_dir, model_basename, config, save_dir, summary_path)

def run_with_range(nruns, param_min, step = 15):
    """Run with parameters within the given interval"""
    print(f'Will run {nruns} experiments')
    summary_dir = Path('../Results/summaries')
    summary_dir.mkdir(parents=True, exist_ok=True)
    n_samples = 150
    criterion = 'BCE'
    n_joints = 15
    noise_len = 66
    for irun in range(nruns):
        num_epochs=2
        batch_size=512
        generator_lr=0.00005
        discriminator_lr=0.00005
        central_discriminator_lr=0.000001
        gamma_value=0.5
        noise_len=32
        save_dir = f'../Results/Models/run_{irun}/'
        full_name = COSCIGAN(n_joints,
            num_epochs,
            batch_size,
            n_samples,
            criterion=criterion,
            generator_lr=generator_lr,
            discriminator_lr=discriminator_lr,
            central_discriminator_lr=central_discriminator_lr,
            gamma_value=gamma_value,
            noise_len=noise_len,
            window_stride = param_min+ step*irun,
            save_dir=save_dir)
        print(full_name)

        model_basename = f'{full_name}_Generator'
        summary_path = summary_dir/f'run_{irun}.pdf'
        config = {}
        config['noise_len'] = noise_len
        config['n_time_steps'] = n_samples
        config['n_joints'] = n_joints
        report.experiment_summary(save_dir, model_basename, config, save_dir, summary_path)

if __name__ == "__main__":
    nruns = 9
    if len(sys.argv) > 1:
        nruns = int(sys.argv[1])
    run_with_range(nruns,1)
