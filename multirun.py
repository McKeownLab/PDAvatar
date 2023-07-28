import sys
from pathlib import Path

import numpy as np
import random

from cg import COSCIGAN
import report

def run_with_random(config, nruns, offset = 0):
    """Run with random parameters within the given interval"""
    print(f'Will run {nruns} experiments')
    summary_dir = Path('../Results/random_variable_summaries')
    summary_dir.mkdir(parents=True, exist_ok=True)
    n_samples = config['nsamples']
    n_axes = config['naxes']
    criterion = 'BCE'
    n_joints = config['njoints']
    for irun in range(offset, nruns + offset):
        num_epochs = random.randint(50, 150)
        config['nepochs'] = num_epochs
        batch_size = random.choice((32, 64, 128, 256))
        config['batch_size'] = batch_size
        print(f'batch_size : {batch_size}')
        noise_len = random.choice(32, 64, 128)
        config['noise_len'] = noise_len
        generator_lr = random.uniform(1e-5, 0.0002)
        config['glr'] = generator_lr
        print(f'generator_lr : {generator_lr}')
        discriminator_lr = random.uniform(1e-5, 0.0002)
        config['dlr'] = discriminator_lr
        print(f'discriminator_lr : {discriminator_lr}')
        central_discriminator_lr = random.uniform(2e-6, 0.002)
        config['cdlr'] = central_discriminator_lr
        print(f'central_discriminator_lr : {central_discriminator_lr}')
        gamma = random.uniform(0.0, 10)
        config['gamma'] = 0
        print(f'gamma : {gamma}')
        save_dir = f'../Results/Models/run_{irun}/'
        full_name = COSCIGAN(n_joints,
            num_epochs,
            batch_size,
            n_samples,
            n_axes,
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
        # config = {}
        # config['noise_len'] = noise_len
        # config['n_time_steps'] = n_samples
        # config['n_joints'] = n_joints
        report.experiment_summary(save_dir, model_basename, config, save_dir, summary_path)

def run_with_range(config, nruns, param_min, step = 15):
    """Run with parameters within the given interval"""
    print(f'Will run {nruns} experiments')
    summary_dir = Path('../Results/single_variable_summaries')
    summary_dir.mkdir(parents=True, exist_ok=True)
    n_samples = config['nsamples']
    criterion = 'BCE'
    n_joints = config['njoints']
    noise_len = config['noise_len']
    for irun in range(nruns):
        num_epochs=config['nepochs']
        batch_size=config['batch_size']
        generator_lr=config['glr']
        discriminator_lr=config['dlr']
        central_discriminator_lr=config['cdlr']
        gamma_value=config['gamma']
        noise_len=config['noise_len']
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
        # config = {}
        # config['noise_len'] = noise_len
        # config['n_time_steps'] = n_samples
        # config['n_joints'] = n_joints
        report.experiment_summary(save_dir, model_basename, config, save_dir, summary_path)

if __name__ == "__main__":
    nruns = 9
    if len(sys.argv) > 1:
        nruns = int(sys.argv[1])
    run_with_range(nruns,1)
