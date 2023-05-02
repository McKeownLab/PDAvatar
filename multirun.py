import sys
from pathlib import Path

import numpy as np
import random

from cg import COSCIGAN
import report

def run_with_random(nruns, offset = 0):
    """Run with random parameters within the given interval"""
    print(f'Will run {nruns} experiments')
    #id = 0
    #expId = 0
    #dataset = 'right_hand_15fps'
    n_samples = 150
    #with_CD = True
    criterion = 'BCE'
    n_joints = 15
    #real_data_fraction = 1.
    noise_len = 66
    for irun in range(offset, nruns + offset):
        num_epochs = 2
        #num_epochs = random.randint(30, 150)
        batch_size = random.choice((32, 64, 128, 256))
        print(f'batch_size : {batch_size}')
        #LSTM_G = random.choice((True, False))
        #LSTM_G = True # Need to change report to set False
        #LSTM_D = LSTM_G # Do not want a mix 
        generator_lr = random.uniform(1e-5, 0.0002)
        print(f'generator_lr : {generator_lr}')
        discriminator_lr = random.uniform(1e-5, 0.0002)
        print(f'discriminator_lr : {discriminator_lr}')
        central_discriminator_lr = random.uniform(2e-6, 0.002)
        print(f'central_discriminator_lr : {central_discriminator_lr}')
        #CD_type = 'MLP'
        #CD_type = random.choice(('MLP', 'LSTM'))
        #print(f'CD_type : {CD_type}')
        gamma = random.uniform(0.5, 10)
        print(f'gamma : {gamma}')
        #lstm_hidden_dim=random.choice((256, 512, 1024))
        #print(f'lstm_hidden_dim : {lstm_hidden_dim}')
        #lstm_nlayer=1
        #print(f'lstm_nlayer : {lstm_nlayer}')
        save_dir = f'../Results/Models/run_{irun}/'
        full_name = COSCIGAN(n_joints,
            #id,
            #expId,
            #dataset,
            num_epochs,
            batch_size,
            n_samples,
            #real_data_fraction,
            criterion=criterion,
            #with_CD=with_CD,
            #LSTM_G=LSTM_G,
            #LSTM_D=LSTM_D,
            #CD_type=CD_type,
            generator_lr=generator_lr,
            discriminator_lr=discriminator_lr,
            central_discriminator_lr=central_discriminator_lr,
            gamma_value=gamma,
            noise_len=noise_len,
            #lstm_hidden_dim=lstm_hidden_dim,
            #lstm_nlayer=lstm_nlayer,
            save_dir=save_dir)
        print(full_name)

        #dataset_path = '../Dataset/right_hand_15fps.csv'
        model_basename = f'{full_name}_Generator'
        summary_path = f'../Results/summaries/run_{irun}.pdf'
        config = {}
        config['noise_len'] = noise_len
        config['n_time_steps'] = n_samples
        config['n_joints'] = n_joints
        #config['lstm_hidden_dim'] = lstm_hidden_dim
        #config['lstm_nlayer'] = lstm_nlayer
        report.experiment_summary(save_dir, model_basename, config, save_dir, summary_path)

if __name__ == "__main__":
    nruns = 2
    if len(sys.argv) > 1:
        nruns = int(sys.argv[1])
    run_with_random(nruns)
