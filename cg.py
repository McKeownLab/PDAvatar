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
from copy import deepcopy

from process_keypoints import get_array4CS
from process_keypoints import get_arrayH36M

from models.gan3D.gan_conv import Generator as Generator_conv
from models.gan3D.gan_conv import Discriminator as Discriminator_conv
from models.gan3D.gan_conv import LSTMGenerator as Generator
from models.gan3D.gan_conv import LSTMDiscriminator as Discriminator
from models.gan3D.gan_conv import Central_Discriminator as Central_Discriminator_conv
from models.gan3D.gan_conv import Conditional_LSTMGenerator as Generator_cond
from models.gan3D.gan_conv import Conditional_LSTMDiscriminator as Discriminator_cond
from models.gan3D.gan_conv import AltConditional_LSTMGenerator as AltGenerator_cond
from models.gan3D.gan_conv import AltConditional_LSTMDiscriminator as AltDiscriminator_cond



def COSCIGAN(n_joints,
             num_epochs,
             batch_size,
             n_samples,
             n_axes,
             criterion='BCE',
             generator_lr = 0.001,
             discriminator_lr = 0.001,
             central_discriminator_lr = 0.0001,
             gamma_value=5.0,
             noise_len=66,
             window_stride=1,
             save_dir='test/'):

    full_name = f'test'

    save_dir = pathlib.Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(0)


    # files = [f for f in glob("../Data/Predictions_S*.npy")]
    # data = get_array4CS(files, n_time_steps=n_samples, window_stride=window_stride, shuffle=True)
    files = '../Data/data_3d_h36m_gt2.npz'
    data = get_arrayH36M(files, n_time_steps=n_samples, window_stride=window_stride, shuffle=False)
    tensor_data = torch.FloatTensor(data)

    train_id = torch.tensor(np.zeros(data.shape[0]))
    train_tensor = torch.utils.data.TensorDataset(tensor_data, train_id) 

    ##

    kwargs = {'pin_memory': True}
    train_loader = torch.utils.data.DataLoader(
        train_tensor, batch_size=batch_size, shuffle=True, **kwargs
    )


    alpha = 0.1


    def initialize_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight.data, 0.0, 0.02)
            nn.init.constant_(m.bias.data, 0)


    discriminators = {}
    for i in range(n_joints):
        discriminators[i] = Discriminator_cond(ts_dim=n_samples*n_axes, hidden_dim=256, num_layers=2)                               #################################
        # discriminators[i] = Discriminator(ts_dim=3, hidden_dim=256, num_layers=2)                                                      #################################
        if os.path.exists('{}/{}_{}.pt'.format(save_dir, 'test_Discriminator',i)):
            print('Loading Dict....') 
            generator_coscigan_temp_dict = torch.load('{}/{}_{}.pt'.format(save_dir, 'test_Discriminator',i), map_location=torch.device('cpu'))
            new_generator_coscigan_temp_dict = deepcopy(generator_coscigan_temp_dict)
            #for key in generator_coscigan_temp_dict.keys():
            #    new_generator_coscigan_temp_dict[key[7:]] = new_generator_coscigan_temp_dict.pop(key)
            discriminators[i].load_state_dict(new_generator_coscigan_temp_dict)

    for i in range(n_joints):
        discriminators[i].to(device)  

    generators = {}

    for i in range(n_joints):
        # generators[i] = Generator_cond(latent_dim=noise_len, ts_dim=n_samples*n_axes, channels=n_axes, hidden_dim=512, num_layers=2)              #################################
        generators[i] = AltGenerator_cond(latent_dim=noise_len, ts_dim=n_samples, hidden_dim=256, num_layers=2)                             #################################
        if os.path.exists('{}/{}_{}.pt'.format(save_dir, 'test_Generator',i)):
            print('Loading Dict....') 
            generator_coscigan_temp_dict = torch.load('{}/{}_{}.pt'.format(save_dir, 'test_Generator',i), map_location=torch.device('cpu'))
            new_generator_coscigan_temp_dict = deepcopy(generator_coscigan_temp_dict)
            #for key in generator_coscigan_temp_dict.keys():
            #    new_generator_coscigan_temp_dict[key[7:]] = new_generator_coscigan_temp_dict.pop(key)
            generators[i].load_state_dict(new_generator_coscigan_temp_dict)

    for i in range(n_joints):
        generators[i].to(device)


    gamma = [gamma_value]*num_epochs

    loss_function = nn.BCELoss() # Discriminators should output logits


    optimizers_D = {}
    for i in range(n_joints):
        optimizers_D[i] = torch.optim.Adam(discriminators[i].parameters(), lr=discriminator_lr, betas=[0.5, 0.9])

    optimizers_G = {}
    for i in range(n_joints):
        optimizers_G[i] = torch.optim.Adam(generators[i].parameters(), lr=generator_lr, betas=[0.5, 0.9])

    central_discriminator = Central_Discriminator_conv(n_samples = (n_joints)*n_samples*n_axes, alpha = alpha)
    # central_discriminator = Discriminator(ts_dim=n_samples*n_axes*n_joints, hidden_dim=512, num_layers=3)
    if os.path.exists('{}/{}_{}.pt'.format(save_dir, 'test_CentralDiscriminator',i)):
        print('Loading Dict....') 
        generator_coscigan_temp_dict = torch.load('{}/{}.pt'.format(save_dir, 'test_CentralDiscriminator'), map_location=torch.device('cpu'))
        new_generator_coscigan_temp_dict = deepcopy(generator_coscigan_temp_dict)
        #for key in generator_coscigan_temp_dict.keys():
        #    new_generator_coscigan_temp_dict[key[7:]] = new_generator_coscigan_temp_dict.pop(key)
        central_discriminator.load_state_dict(new_generator_coscigan_temp_dict)
    
    
    central_discriminator.to(device)
    optimizer_central_discriminator = torch.optim.Adam(central_discriminator.parameters(), lr=central_discriminator_lr, betas=[0.5, 0.9])



    for epoch in tqdm(range(num_epochs)):
        for n, (signals, ID) in enumerate(train_loader):
            signals = signals.to(device)
            n_signals = len(signals)


            signal_group = {}
            # print(signals.shape)
            for i in range(n_joints):
                signal_group[i] = signals[:,i,:,:]

            # limb_length_reg_generated = 1000
            # while limb_length_reg_generated > 0.05 - 0.015*epoch/num_epochs:
            shared_noise = torch.randn(n_signals, noise_len,1).to(device)
                    

            # Generating samples
            generated_samples = {}
            for i in range(n_joints):
                #conds are the last joint in the signal
                init = signals[:,i,:,0]
                init = torch.cat((torch.unsqueeze(init,axis=-1), torch.unsqueeze(signals[:,i,:,1]-signals[:,i,:,0],axis=-1)),axis=-1)
                generated_samples[i] = generators[i](shared_noise,init,torch.cat((torch.unsqueeze(signals[:,-2,:,:],1),torch.unsqueeze(signals[:,-1,:,:],1)),dim=1)) #conditional
                # generated_samples[i] = generators[i](shared_noise) #unconditional

            temp_generated = [generated_samples[i] for i in range(n_joints)]
            group_generated = torch.cat(temp_generated, dim=2)
            group_generated = torch.flatten(group_generated, start_dim=1) #start_dim should be generalized to 1 I think


            # Training the discriminators
            loss_D = {}
            for i in range(n_joints):
                optimizers_D[i].zero_grad()

                # Discriminator loss on Fake data
                init = signals[:,i,:,0]
                init = torch.cat((torch.unsqueeze(init,axis=-1), torch.unsqueeze(signals[:,i,:,1]-signals[:,i,:,0],axis=-1)),axis=-1)
                disc_fake_pred = discriminators[i](generated_samples[i],init,torch.cat((torch.unsqueeze(signals[:,-2,:,:],1),torch.unsqueeze(signals[:,-1,:,:],1)),dim=1)) #condtional
                # disc_fake_pred = discriminators[i](generated_samples[i]) #unconditional
                disc_fake_loss = loss_function(disc_fake_pred, torch.zeros_like(disc_fake_pred))

                # Discriminator loss on real data
                disc_real_pred = discriminators[i](signal_group[i],init,torch.cat((torch.unsqueeze(signals[:,-2,:,:],1),torch.unsqueeze(signals[:,-1,:,:],1)),dim=1)) #conditional
                # disc_real_pred = discriminators[i](signal_group[i])  #unconditional
                disc_real_loss = loss_function(disc_real_pred, 0.99*torch.ones_like(disc_real_pred))
                # print("D[{}] Loss: ".format(i), (disc_fake_loss+disc_real_loss)/2)

                loss_D[i] = (disc_fake_loss+disc_real_loss)/2
                loss_D[i].backward(retain_graph=True)
                optimizers_D[i].step()


            

            temp_real = [signal_group[i] for i in range(n_joints)]
            group_real = torch.cat(temp_real, dim=2)
            group_real = torch.flatten(group_real, start_dim=1)

            # Training the central discriminator
            optimizer_central_discriminator.zero_grad()
            cdisc_fake_pred = central_discriminator(group_generated)
            cdisc_fake_loss = loss_function(cdisc_fake_pred, torch.zeros_like(cdisc_fake_pred))

            cdisc_real_pred = central_discriminator(group_real)
            cdisc_real_loss = loss_function(cdisc_real_pred, 0.99*torch.ones_like(cdisc_real_pred))
                
            loss_central_discriminator = (cdisc_fake_loss+cdisc_real_loss)/2
            # print("CD Loss: ", loss_central_discriminator)

            loss_central_discriminator.backward(retain_graph=True)
            optimizer_central_discriminator.step()


            # Training the generators
            outputs_G = {}
            loss_G_local = {}
            loss_G = {}

            # Training one generator at a time
            for i in range(n_joints):
                optimizers_G[i].zero_grad()
                init = signals[:,i,:,0]
                init = torch.cat((torch.unsqueeze(init,axis=-1), torch.unsqueeze(signals[:,i,:,1]-signals[:,i,:,0],axis=-1)),axis=-1)
                outputs_G[i] = discriminators[i](generated_samples[i],init,torch.cat((torch.unsqueeze(signals[:,-2,:,:],1),torch.unsqueeze(signals[:,-1,:,:],1)),dim=1)) #conditional
                # outputs_G[i] = discriminators[i](generated_samples[i]) #unconditional
                loss_G_local[i] = loss_function(outputs_G[i], torch.ones_like(outputs_G[i]))
                loss_G_local[i] += torch.sum(torch.abs(generated_samples[i][:,:,0]-signals[:,i,:,0]))/0.05 #For initial conditions
                loss_G_local[i] += torch.sum(torch.abs((generated_samples[i][:,0,1]-generated_samples[i][:,0,0])-(signals[:,i,0,1]-signals[:,i,0,0])))/0.1 #For initial velocity
                loss_G_local[i] += torch.sum(torch.abs((generated_samples[i][:,1,1]-generated_samples[i][:,1,0])-(signals[:,i,1,1]-signals[:,i,1,0])))/0.1 #For initial velocity
                loss_G_local[i] += torch.sum(torch.abs((generated_samples[i][:,2,1]-generated_samples[i][:,2,0])-(signals[:,i,2,1]-signals[:,i,2,0])))/0.1 #For initial velocity
                generated_samples_new = {}

                    
                for j in range(n_joints):
                    init = signals[:,i,:,0]
                    init = torch.cat((torch.unsqueeze(init,axis=-1), torch.unsqueeze(signals[:,i,:,1]-signals[:,i,:,0],axis=-1)),axis=-1)
                    generated_samples_new[j] = generators[j](shared_noise,init,torch.cat((torch.unsqueeze(signals[:,-2,:,:],1),torch.unsqueeze(signals[:,-1,:,:],1)),dim=1)) #conditional
                    # generated_samples_new[j] = generators[j](shared_noise) #unconditional

                    if i == j:
                        generated_samples_new[j] = generated_samples_new[j].float()
                    else:
                        generated_samples_new[j] = generated_samples_new[j].detach().float() # No gradients as we are not training these generators in this iteration

                indtransform = [0,1,2,3,4,5,6,7,9,10,12,13]
                temp_group_generated = [generated_samples_new[i] for i in range(n_joints)]
                #Difference between x,y,z of adjacent joints
                
                xx = [temp_group_generated[indtransform[i]][:,0,:] - temp_group_generated[indtransform[i]+1][:,0,:] for i in range(len(indtransform))]
                yy = [temp_group_generated[indtransform[i]][:,1,:] - temp_group_generated[indtransform[i]+1][:,1,:] for i in range(len(indtransform))]
                zz = [temp_group_generated[indtransform[i]][:,2,:] - temp_group_generated[indtransform[i]+1][:,2,:] for i in range(len(indtransform))]

                #euclidean distance between adjacent joints
                dd_generated = [xx[i]**2 + yy[i]**2 + zz[i]**2 for i in range(len(indtransform))]
                dd_generated = torch.stack(dd_generated) # njoints-1,batch,samples
                limb_length_reg_generated = torch.mean(torch.mean(torch.std(dd_generated,axis=-1),axis=0))

                group_generated_new = torch.cat(temp_group_generated, dim=2)
                group_generated_new = torch.flatten(group_generated_new, start_dim=1)
                output_central_discriminator_new = central_discriminator(group_generated_new) 
                loss_central_discriminator_new = loss_function(
                    output_central_discriminator_new, torch.ones_like(output_central_discriminator_new)) + 10*limb_length_reg_generated
                    
                loss_G[i] = loss_G_local[i] + gamma[epoch] * loss_central_discriminator_new
                # print(loss_G[i])
                loss_G[i].backward(retain_graph=True)
                optimizers_G[i].step()

        print('Gen loss: ', loss_G[0].item())
        print('Disc loss: ', loss_D[0].item())
        print('Central loss: ', loss_central_discriminator.item())


        log_Dict = {}
        for i in range(n_joints):
            log_Dict[f'loss_D_{i}'] = loss_D[i].cpu()
            log_Dict[f'loss_G_{i}'] = loss_G[i].cpu()
            
        log_Dict['loss_CD'] = loss_central_discriminator.cpu()

        if epoch % 10 and epoch > 0 == 0:
            # Saving the models
            for i in range(n_joints):
                save_path = save_dir/f'{full_name}_Generator_{i}.pt'
                torch.save(generators[i].state_dict(), save_path)


    if num_epochs != 0: #only save if epochs > 0
        # Saving the models
        for i in range(n_joints):
            save_path = save_dir/f'{full_name}_Generator_{i}.pt'
            torch.save(generators[i].state_dict(), save_path)
            save_path = save_dir/f'{full_name}_Discriminator_{i}.pt'
            torch.save(discriminators[i].state_dict(), save_path)
        save_path = save_dir/f'{full_name}_CentralDiscriminator.pt'
        torch.save(central_discriminator.state_dict(), save_path)
        return full_name

if __name__ == "__main__":
    print('testing cg.py')
    COSCIGAN(n_joints = 15,
             num_epochs=2,
             batch_size=8,
             n_samples=150,
             generator_lr = 0.001,
             discriminator_lr = 0.001,
             central_discriminator_lr = 0.0001,
             gamma_value=5.0,
             noise_len=66,
             save_dir='test/')

