# python run.py --dataset right_hand_15fps --batch_size 32 --nsamples 150 --Ngroups 3 --nepochs 10000 --glr 0.0001 --dlr 0.0001 --cdlr 0.00001
from pathlib import Path

import numpy as np
import random

from cg import COSCIGAN
import report

def run_with_random(nruns, offset = 0):
    """Run with random parameters within the given interval"""
    id = 0
    expId = 0
    dataset = 'right_hand_15fps'
    num_epochs = 500#1000
    n_samples = 150
    with_CD = True
    criterion = 'BCE'
    n_groups = 3
    real_data_fraction = 1.
    noise_len = 32
    for irun in range(offset, nruns + offset):
        batch_size = random.choice((8, 16, 32, 64, 128))
        print(f'batch_size : {batch_size}')
        #LSTM_G = random.choice((True, False))
        LSTM_G = True # Need to change report to set False
        LSTM_D = LSTM_G # Do not want a mix 
        generator_lr = random.choice([1/x  for x in np.array((10, 50, 100, 500, 1000, 5000, 10000, 50000))*100])
        print(f'generator_lr : {generator_lr}')
        discriminator_lr = random.choice([1/x  for x in np.array((10, 50, 100, 500, 1000, 5000, 10000, 50000))*100])
        print(f'discriminator_lr : {discriminator_lr}')
        central_discriminator_lr = random.choice([1/x  for x in np.array((10, 50, 100, 500, 1000, 5000, 10000, 50000))*100])
        print(f'central_discriminator_lr : {central_discriminator_lr}')
        CD_type = 'MLP'
        #CD_type = random.choice(('MLP', 'LSTM'))
        #print(f'CD_type : {CD_type}')
        gamma = random.choice((0.5, 1, 2, 5, 10, 20))
        print(f'gamma : {gamma}')
        lstm_hidden_dim=random.choice((128, 256, 512))
        print(f'lstm_hidden_dim : {lstm_hidden_dim}')
        lstm_nlayer=random.choice((1,2))
        print(f'lstm_nlayer : {lstm_nlayer}')
        save_dir = f'../Results/Models/run_{irun}/'
        full_name = COSCIGAN(n_groups,
            id,
            expId,
            dataset,
            num_epochs,
            batch_size,
            n_samples,
            real_data_fraction,
            criterion=criterion,
            with_CD=with_CD,
            LSTM_G=LSTM_G,
            LSTM_D=LSTM_D,
            CD_type=CD_type,
            generator_lr=generator_lr,
            discriminator_lr=discriminator_lr,
            central_discriminator_lr=central_discriminator_lr,
            gamma_value=gamma,
            noise_len=noise_len,
            lstm_hidden_dim=lstm_hidden_dim,
            lstm_nlayer=lstm_nlayer,
            save_dir=save_dir)
        print(full_name)

        dataset_path = '/home/dmi/Dataset/right_hand_15fps.csv'
        model_basename = f'{full_name}_Generator'
        summary_path = f'../Results/summaries/run_{irun}.pdf'
        config = {}
        config['noise_len'] = noise_len
        config['n_time_steps'] = n_samples
        config['lstm_hidden_dim'] = lstm_hidden_dim
        config['lstm_nlayer'] = lstm_nlayer
        report.experiment_summary(dataset_path, save_dir, model_basename, config, save_dir, summary_path)

if __name__ == "__main__":
    run_with_random(1000)