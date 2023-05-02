import sys
from glob import glob

from pathlib import Path
import torch
from torch import nn
import os
from tqdm import tqdm

import numpy as np
import pandas as pd
import pickle as pickle
import pathlib

from process_keypoints import get_array4CS

from models.gan3D.gan_conv import Generator as Generator_conv
from models.gan3D.gan_conv import Discriminator as Discriminator_conv
from models.gan3D.gan_conv import Central_Discriminator as Central_Discriminator_conv


def COSCIGAN(n_joints,
             #dataset,
             num_epochs,
             batch_size,
             n_samples,
             criterion='BCE',
             generator_lr = 0.001,
             discriminator_lr = 0.001,
             central_discriminator_lr = 0.0001,
             gamma_value=5.0,
             noise_len=66,
             save_dir='test/'):

    full_name = f'test'

    save_dir = pathlib.Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(0)

    ##
    """
    try:
        with open('../Dataset/'+dataset+'.csv', 'rb') as fh:
            df = pd.read_csv(fh)
    except:
        with open('../Dataset/'+dataset+'.pkl', 'rb') as fh:
            df = pickle.load(fh)

    ##
    data = df.sample(frac=1).reset_index(drop=True)

    if 'ID' not in data.columns:
        data['ID'] = np.zeros(len(data))

    ##

    train_id = torch.tensor(data['ID'].values.astype(np.float32))
    train = torch.tensor(data.drop('ID', axis = 1).values.astype(np.float32)) 
    train_tensor = torch.utils.data.TensorDataset(train, train_id) 
    """

    files = [f for f in glob("../Dataset/parkinson/outputs_finetuned/Predictions_S*.npy")]
    # TODO : fill fps15 list
    data = get_array4CS(files, n_time_steps=150, fps15=[], window_stride=1, shuffle=True)
    tensor_data = torch.tensor(data)
    train_id = torch.tensor(np.zeros(data.shape[0]))
    train_tensor = torch.utils.data.TensorDataset(tensor_data, train_id) 

    ##

    kwargs = {'pin_memory': True}
    train_loader = torch.utils.data.DataLoader(
        train_tensor, batch_size=batch_size, shuffle=True, **kwargs
    )


    ##
    alpha = 0.1

    ##

    def initialize_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight.data, 0.0, 0.02)
            nn.init.constant_(m.bias.data, 0)

    ##


    discriminators = {}
    if True:
        for i in range(n_joints):
            discriminators[i] = Discriminator_conv(ts_chan=3)#.apply(initialize_weights)

    for i in range(n_joints):
    #    discriminators[i] = nn.DataParallel(discriminators[i]).to(device)
        discriminators[i].to(device)  
    ##

    generators = {}

    if True:
        for i in range(n_joints):
            generators[i] = Generator_conv(input_dim=noise_len, output_dim=3)#.apply(initialize_weights)

    for i in range(n_joints):
        #generators[i] = nn.DataParallel(generators[i])
        generators[i].to(device)

    ##

    gamma = [gamma_value]*num_epochs

    #loss_function = nn.BCEWithLogitsLoss() # Discriminators should output logits
    loss_function = nn.BCELoss() # Discriminators should output logits

    #if criterion == 'BCE':
    #    loss_function = nn.BCELoss()
    #elif :
    #    loss_function = nn.MSELoss()

    ##

    optimizers_D = {}
    for i in range(n_joints):
        optimizers_D[i] = torch.optim.Adam(discriminators[i].parameters(), lr=discriminator_lr, betas=[0.5, 0.9])

    optimizers_G = {}
    for i in range(n_joints):
        optimizers_G[i] = torch.optim.Adam(generators[i].parameters(), lr=generator_lr, betas=[0.5, 0.9])
    ##

    if True:
        central_discriminator = Central_Discriminator_conv(n_samples = n_joints*n_samples*3, alpha = alpha)
        #central_discriminator = central_discriminator.apply(initialize_weights)
    
        #central_discriminator = nn.DataParallel(central_discriminator)
        central_discriminator.to(device)
        optimizer_central_discriminator = torch.optim.Adam(central_discriminator.parameters(), lr=central_discriminator_lr, betas=[0.5, 0.9])


    for epoch in tqdm(range(num_epochs)):
        for n, (signals, ID) in enumerate(train_loader):
            signals = signals.to(device)
            n_signals = len(signals)


            signal_group = {}
            for i in range(n_joints):
                #signal_group[i] = signals[:, i*n_samples:(i+1)*n_samples]
                signal_group[i] = signals[:,i,:,:]

            #shared_noise = torch.randn((n_signals, noise_len)).float()
            shared_noise = torch.randn(n_signals, noise_len, 1).to(device)

            # Generating samples
            generated_samples = {}
            for i in range(n_joints):
                generated_samples[i] = generators[i](shared_noise)#.float()


            #generated_samples_labels = torch.zeros((n_signals, 1)).to(device)#.float()
            #real_samples_labels = torch.ones((n_signals, 1)).to(device)#.float()
            #all_samples_labels = torch.cat(
            #    (real_samples_labels, generated_samples_labels)
            #)

            # Data for training the discriminators
            all_samples_group = {}
            for i in range(n_joints):
                all_samples_group[i] = torch.cat(
                    # WARNING THIS IS FOR TESTING
                    (signal_group[i], generated_samples[i])
                    #(generated_samples[i], generated_samples[i])
                )


            # Training the discriminators
            #outputs_D = {}
            loss_D = {}
            for i in range(n_joints):
                optimizers_D[i].zero_grad()
                #outputs_D[i] = discriminators[i](all_samples_group[i].float())

                # Discriminator loss on Fake data
                disc_fake_pred = discriminators[i](generated_samples[i])
                disc_fake_loss = loss_function(disc_fake_pred, torch.zeros_like(disc_fake_pred))

                # Discriminator loss on real data
                disc_real_pred = discriminators[i](signal_group[i])
                disc_real_loss = loss_function(disc_real_pred, 0.99*torch.ones_like(disc_real_pred))
                #outputs_D[i] = discriminators[i](all_samples_group[i])

                #generated_samples_labels = torch.zeros_like(outputs_D[i]).to(device)#.float()
                #real_samples_labels = torch.ones_like(outputs_D[i]).to(device)#.float()
                #all_samples_labels = torch.cat(
                #    (real_samples_labels, generated_samples_labels)
                #)

                loss_D[i] = (disc_fake_loss+disc_real_loss)/2
                loss_D[i].backward(retain_graph=True)
                optimizers_D[i].step()


            if True:
                # Data for central discriminator
                if True:

                    temp_generated = [generated_samples[i] for i in range(n_joints)]
                    group_generated = torch.cat(temp_generated, dim=2)
                    group_generated = torch.flatten(group_generated, start_dim=-2)

                    temp_real = [signal_group[i] for i in range(n_joints)]
                    group_real = torch.cat(temp_real, dim=2)
                    group_real = torch.flatten(group_real, start_dim=-2)


                    ## WARNING For this 1st test, I use the generated data as real
                    #temp_real = signal_group[0]
                    #for i in range(1,n_groups):
                    #    temp_real = torch.hstack((temp_real, signal_group[i]))
                    #group_real = temp_real
                    #group_real = group_generated


                # Training the central discriminator
                optimizer_central_discriminator.zero_grad()

                cdisc_fake_pred = central_discriminator(group_generated)
                cdisc_fake_loss = loss_function(cdisc_fake_pred, torch.zeros_like(cdisc_fake_pred))

                cdisc_real_pred = central_discriminator(group_real)
                cdisc_real_loss = loss_function(cdisc_real_pred, 0.99*torch.ones_like(cdisc_real_pred))
                
                loss_central_discriminator = (cdisc_fake_loss+cdisc_real_loss)/2

                loss_central_discriminator.backward(retain_graph=True)
                optimizer_central_discriminator.step()

            #print(f'ok til here {group_generated.shape}, {group_real.shape}')
            #sys.exit()

            # Training the generators
            outputs_G = {}
            loss_G_local = {}
            loss_G = {}

            # Training one generator at a time
            for i in range(n_joints):
                optimizers_G[i].zero_grad()
                outputs_G[i] = discriminators[i](generated_samples[i])
                loss_G_local[i] = loss_function(outputs_G[i], torch.ones_like(outputs_G[i]))
                if True:

                    generated_samples_new = {}
                    
                    for j in range(n_joints):
                        generated_samples_new[j] = generators[j](shared_noise)

                        if i == j:
                            generated_samples_new[j] = generated_samples_new[j].float()
                        else:
                            generated_samples_new[j] = generated_samples_new[j].detach().float() # No gradients as we are not training these generators in this iteration
 
                    temp_group_generated = [generated_samples_new[i] for i in range(n_joints)]
                    group_generated_new = torch.cat(temp_group_generated, dim=2)
                    group_generated_new = torch.flatten(group_generated_new, start_dim=-2)
                    output_central_discriminator_new = central_discriminator(group_generated_new) 
                    loss_central_discriminator_new = loss_function(
                        output_central_discriminator_new, torch.ones_like(output_central_discriminator_new))
                    
                    loss_G[i] = loss_G_local[i] - gamma[epoch] * loss_central_discriminator_new
                else:
                    loss_G[i] = loss_G_local[i]

                loss_G[i].backward(retain_graph=True)
                optimizers_G[i].step()

        log_Dict = {}
        for i in range(n_joints):
            log_Dict[f'loss_D_{i}'] = loss_D[i].cpu()
            log_Dict[f'loss_G_{i}'] = loss_G[i].cpu()
            
        if True:
            log_Dict['loss_CD'] = loss_central_discriminator.cpu()

        #"""
        if epoch % 10 == 0:
            # Saving the models
            for i in range(n_joints):
                #torch.save(generators[i].state_dict(), f'../Results/Models/{name}/{full_name}_Generator_{i}.pt')
                # torch.save(discriminators[i].state_dict(), f'../Results/Models/{name}/{full_name}_Discriminator_{i}.pt')
                save_path = save_dir/f'{full_name}_Generator_{i}.pt'
                torch.save(generators[i].state_dict(), save_path)

            # if with_CD:
            #     torch.save(central_discriminator.state_dict(), f'../Results/Models/{name}/{full_name}_Central_Discriminator.pth')
        #"""

    # Saving the models
    #save_dir = pathlib.Path(save_dir)
    #save_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_joints):
        #torch.save(generators[i].state_dict(), f'../Results/Models/{name}/{full_name}_Generator_{i}.pt')
        # torch.save(discriminators[i].state_dict(), f'../Results/Models/{name}/{full_name}_Discriminator_{i}.pt')
        save_path = save_dir/f'{full_name}_Generator_{i}.pt'
        torch.save(generators[i].state_dict(), save_path)
    return full_name

if __name__ == "__main__":
    print('testing cg.py')
    COSCIGAN(n_joints = 15,
             #dataset = 'right_hand_15fps',
             num_epochs=2,
             batch_size=8,
             n_samples=150,
             generator_lr = 0.001,
             discriminator_lr = 0.001,
             central_discriminator_lr = 0.0001,
             gamma_value=5.0,
             noise_len=66,
             save_dir='test/')