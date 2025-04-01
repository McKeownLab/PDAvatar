import sys
from pathlib import Path
from glob import glob
from os import listdir
from os.path import isfile,join

from copy import deepcopy
import matplotlib.pyplot as plt
import seaborn as sns
import random
import cv2
import scipy
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay

import numpy as np
import pandas as pd

import torch

import pycatch22

from process_keypoints import get_array4CS
from process_keypoints import get_arrayH36M
from models.gan3D.gan_conv import Generator
from models.gan3D.gan_conv import LSTMGenerator
from models.gan3D.gan_conv import Conditional_LSTMGenerator
from models.gan3D.gan_conv import AltConditional_LSTMGenerator

from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import cnames
from matplotlib import animation

from scipy.signal import argrelextrema

#=============================================================================================
def anim(x_t,filename):
    x_t = x_t[0,:15,:,:] #X-t will be passed as N,joint,axes,t
    x_t = x_t.transpose([0,2,1])
    N_trajectories = x_t.shape[0] #number of joints
    # store data in numpy 3D array: (tag,time-stamp,xyz-coordinates)

    # Set up figure & 3D axis for animation
    fig = plt.figure()
    ax = fig.add_axes([0, 0, 1, 1], projection='3d')
    ax.axis('on')

    # choose a different color for each trajectory
    colors = plt.cm.jet(np.linspace(0, 1, N_trajectories))
    # set up trajectory lines
    lines = sum([ax.plot([], [], [], '-', c=c) for c in colors], [])
    # set up points
    pts = sum([ax.plot([], [], [], 'o', c=c) for c in colors], [])
    # set up lines which create the stick figures

    stick_defines = [
        (0, 1), #H-LH
        (0, 4), #H-RH
        (1, 2), #LH-LK
        (2, 3), #LK-LA
        (4, 5), #RH-RK
        (5, 6), #RK-RA
        (0, 7), #H-C
        (7, 8), #C-N
        (7,9), #C-LS?
        (9,10), #LS-LE?
        (10,11), #LE-LH?
        (7,12), #C-RS?
        (12,13),
        (13,14)
    ]

    stick_lines = [ax.plot([], [], [], 'k-')[0] for _ in stick_defines]

    # prepare the axes limits
    ax.set_xlim((-0.75,0.75)) #was 1.5
    ax.set_ylim((-0.75,0.75)) # note usage of z coordinate
    ax.set_zlim((-0.75,0.75 ))# note usage of y coordinate

    # set point-of-view: specified by (altitude degrees, azimuth degrees)
    ax.view_init(30, 0)

    # initialization function: plot the background of each frame
    def init():
        for line, pt in zip(lines, pts):
            # trajectory lines
            line.set_data_3d([], [], [])
            line.set_3d_properties([])
            # points
            pt.set_data_3d([], [], [])
            pt.set_3d_properties([])
        return lines + pts + stick_lines

    # animation function.  This will be called sequentially with the frame number
    def animate(i):
        # we'll step two time-steps per frame.  This leads to nice results.
        i = (1 * i) % x_t.shape[1]

        for line, pt, xi in zip(lines, pts, x_t):
            x, z, y = xi[:i].T # note ordering of points to line up with true exogenous registration (x,z,y)
            pt.set_data(x[-1:], y[-1:])
            pt.set_3d_properties(-z[-1:])

        for stick_line, (sp, ep) in zip(stick_lines, stick_defines):
            sub = x_t[[sp,ep], i, :].T
            sub[[1,2],:] = sub[[2,1],:] #swapping y and z axes
            sub[2,:] = -sub[2,:] #inverting z
            stick_line._verts3d = sub.tolist()

        ax.view_init(30, 0.3 * i)
        fig.canvas.draw()
        return lines + pts + stick_lines

    # instantiate the animator.
    fig.show()
    anim = animation.FuncAnimation(fig, animate, init_func=init, frames=x_t.shape[1], interval=30, blit=True)
    # saving to m4 using ffmpeg writer
    writervideo = animation.PillowWriter(fps=15)
    anim.save(filename, writer=writervideo)
    plt.close()

def get_gait_params(sample):
    """Calculate distance between feet for one sample (njoints, axis, time)"""
    width_vec = sample[4:5,:,:] - sample[1:2,:,:]
    normA = np.linalg.norm(width_vec,axis=1)
    width_vec = np.divide(width_vec, np.broadcast_to(np.expand_dims(normA,1),width_vec.shape))
    
    length_vec = sample[8:9,:,:] - sample[1:2,:,:]
    normB = np.linalg.norm(length_vec,axis=1)
    length_vec = np.divide(length_vec, np.broadcast_to(np.expand_dims(normB,1),length_vec.shape))
    
    width_vec = np.squeeze(width_vec)
    length_vec = np.squeeze(length_vec)

    test = np.transpose(np.cross(np.transpose(width_vec),np.transpose(length_vec)))
    
    forward_vec = test #sample[-1,:,:] #(3,150)
    side_vec = width_vec#[0,:,:] #(3,150)

    step_length = ((sample[3,:,:]-sample[6,:,:])*forward_vec).sum(0) #distance between feet in facing direction
    arm_pos = ((sample[11,:,:])*forward_vec).sum(0) #forward position of hand
    step_width = ((sample[3,:,:]-sample[6,:,:])*side_vec).sum(0)

    return step_length, step_width, arm_pos

def calc_gait(step_length, step_width):
    """Calculate average step length, width, etc."""
    minima = argrelextrema(np.array(step_length),np.less_equal,order=12)[0]
    maxima = argrelextrema(np.array(step_length),np.greater_equal,order=12)[0]
    minima2 = argrelextrema(np.array(step_width),np.less_equal,order=12)[0]
    maxima2 = argrelextrema(np.array(step_width),np.greater_equal,order=12)[0]

    # lengths = np.zeros((len(step_length)))
    # lowind = highind = 0
    # for j in range(len(step_length)):
    #     if j >= maxima[highind] and maxima[highind] > minima[lowind]:
    #         lowind = min(lowind+1, len(minima)-1)
    #     if j >= minima[lowind] and minima[lowind] > maxima[highind]:
    #         highind = min(highind+1, len(maxima)-1)
    #     lengths[j] = np.abs(step_length[minima[lowind]]-step_length[maxima[highind]])

    all1 = [np.abs(step_length[minima[j]]-step_length[maxima[j]]) for j in range(min(len(minima),len(maxima)))]
    all2 = [np.abs(step_width[minima2[j]]-step_width[maxima2[j]]) for j in range(min(len(minima2),len(maxima2)))]
    return np.mean(all1),np.std(all1),np.mean(all2) #step length, std step length, step with
    # return lengths, np.std(all1),np.mean(all2)

def calc_variablesteplength(step_length,n_time_steps):
    minima = argrelextrema(np.array(step_length),np.less_equal,order=12)[0]
    maxima = argrelextrema(np.array(step_length),np.greater_equal,order=12)[0]

    lengths = []
    lowind = highind = 0
    for j in range(n_time_steps):
        if j >= maxima[highind] and maxima[highind] > minima[lowind]:
            lowind = min(lowind+1, len(minima)-1)
        if j >= minima[lowind] and minima[lowind] > maxima[highind]:
            highind = min(highind+1, len(maxima)-1)
        lengths.append(np.abs(step_length[minima[lowind]]-step_length[maxima[highind]]))

    return lengths

def plot_joint(joint_real_samples, n_axes, save_dir, label, y_lim=(-1.1, 1.1)):
    # joint_real_samples : [sample][axis][time_step]
    #print(f'{joint_real_samples.shape}')
    nrows, ncols = 3,3
    fig, axs = plt.subplots(nrows, ncols, figsize=(9, 9))
    for row in range(nrows):
        for col in range(ncols):
            real_sample = random.randint(0, joint_real_samples.shape[0] -1)
            for joint_axis in range(n_axes): #################################################
                axs[row, col].plot(joint_real_samples[real_sample,joint_axis,:], label='axis {}'.format(joint_axis))
            axs[row, col].set_ylim(y_lim)
            axs[row, col].grid()
            axs[row, col].text(0.1, 0.8, 'Real Sample # {}'.format(real_sample))
    fig.suptitle('joint {}'.format(label))
    save_path = '{}/samples_{}.png'.format(save_dir,label)
    fig.savefig(save_path)
    return fig, save_path


def plot_fake_joint(generated_samples, naxes, save_dir, label, y_lim = (-1.1, 1.1)):
    """plotting multiple fake samples"""
    # generated sample shape : [axis][time step]
    nrows, ncols = 3,3
    fig, axs = plt.subplots(nrows, ncols, figsize=(9, 9))
    for row in range(nrows):
        for col in range(ncols):
            fake_sample = random.randint(0, generated_samples.shape[0] -1 )
            for joint_axis in range(naxes): #################################
                axs[row, col].plot(generated_samples[fake_sample, joint_axis, :], label='Axis {}'.format(joint_axis + 1))
            axs[row, col].set_ylim(y_lim)
            axs[row, col].grid()
            axs[row, col].text(0.1, 0.8, 'Fake Sample # {}'.format(fake_sample))
    fig.suptitle('joint {}'.format(label))
    save_path = '{}/fake_samples_joint{}.png'.format(save_dir,label)
    fig.savefig(save_path)
    return fig, save_path

def get_catch22_corr(samples, joint_ax1, joint_ax2):
    """Correlation of ch1 and ch2 for the given dataframe"""
    df1 = pd.DataFrame(samples[:,joint_ax1[0], joint_ax1[1]]).apply(lambda x : pycatch22.catch22_all(x)['values'], axis=1, result_type='expand')
    df2 = pd.DataFrame(samples[:,joint_ax2[0], joint_ax2[1]]).apply(lambda x : pycatch22.catch22_all(x)['values'], axis=1, result_type='expand')
    corr = pd.concat([df1, df2], axis=1).corr()
    return corr.iloc[:22, 22:]

def get_catch22_corr_gait(samples):
    """Correlation of ch1 and ch2 for the given dataframe"""
    width_vec = samples[:,4:5,:,:] - samples[:,1:2,:,:]
    normA = np.linalg.norm(width_vec,axis=2)
    width_vec = np.divide(width_vec, np.broadcast_to(np.expand_dims(normA,1),width_vec.shape))
    forward_vec = samples[:,-1,:,:] #(N,3,150)
    side_vec = width_vec[:,0,:,:] #(N,3,150)

    step_length = ((samples[:,3,:,:]-samples[:,6,:,:])*forward_vec).sum(1) #distance between feet in facing direction
    step_width = ((samples[:,3,:,:]-samples[:,6,:,:])*side_vec).sum(1)

    # print(step_length.shape)

    df1 = pd.DataFrame(step_length).apply(lambda x : pycatch22.catch22_all(x)['values'], axis=1, result_type='expand')
    df2 = pd.DataFrame(step_width).apply(lambda x : pycatch22.catch22_all(x)['values'], axis=1, result_type='expand')
    corr = pd.concat([df1, df2], axis=1).corr()
    return corr.iloc[:22, 22:]


def plot_catch22_corr(real_samples, generated_samples, joint_ax1, joint_ax2, save_dir):
    """Correlation of two time series between two time series
    joint_ax1 : (joint, axis)
    joint_ax2 : (joint, axis)
    """

    # Correlations
    corr_real = get_catch22_corr(real_samples, joint_ax1, joint_ax2)

    print('Plotting joint {}, axis {}, with joint {}, axis {}'.format(joint_ax1[0],joint_ax1[1],joint_ax2[0],joint_ax2[1]))
    corr_fake = get_catch22_corr(generated_samples, joint_ax1, joint_ax2)
    # print(f'until here {corr_fake.shape}')
    #return -1
 
    # TODO should plot NAN with a color outside of the color palette (maybe black?)
    corr_diff = corr_real - corr_fake
    corr_diff_abs = np.abs(corr_diff.values)
    # MAE of non-nan values
    corr_mae = np.nansum(corr_diff_abs)/np.count_nonzero(~np.isnan(corr_diff_abs))

    # Plotting multiple heatmap with same axis ration https://stackoverflow.com/a/42712772/4615292
    fig_corr,(ax1,ax2,ax3, axcb) = plt.subplots(1,4, 
            gridspec_kw={'width_ratios':[1,1,1,0.08]})
    ax1.sharey(ax2)
    ax2.sharey(ax3)
    #fig_corr_diff = plt.figure()
    #sns.heatmap(corr_diff,vmin=-1, vmax=1, annot=False, cmap="vlag")
    g1 = sns.heatmap(corr_diff,vmin=-1, vmax=1, annot=False, cmap="vlag",cbar=False,ax=ax1)
    ax1.set_title("Real - Fake \n MAE = %0.3f" % corr_mae)
    ax1.set_ylabel('joint{}, axis{}'.format(joint_ax1[0],joint_ax1[1]))
    ax1.set_xlabel('joint{}, axis{}'.format(joint_ax2[0],joint_ax2[1]))
    g2 = sns.heatmap(corr_fake,vmin=-1, vmax=1, annot=False, cmap="vlag",cbar=False,ax=ax2)
    ax2.set_title("Fake")
    g2.set_yticks([])
    g3 = sns.heatmap(corr_real,vmin=-1, vmax=1, annot=False, cmap="vlag",ax=ax3, cbar_ax=axcb)
    ax3.set_title("Real")
    g3.set_yticks([])
    path_corr = '{}/catch22_joint{}_ax{}_VS_joint{}_ax{}.png'.format(save_dir, joint_ax1[0], joint_ax1[1], joint_ax2[0],joint_ax2[1])
    plt.savefig(path_corr)
    return {'fig_corr' : fig_corr, 'path_corr' : path_corr, 'corr_mae_{}_{}_{}_{}'.format(joint_ax1[0], joint_ax1[1], joint_ax2[0],joint_ax2[1]) : corr_mae}, corr_mae
    # return {'corr_mae_{}_{}_{}_{}'.format(joint_ax1[0], joint_ax1[1], joint_ax2[0],joint_ax2[1]) : corr_mae}, corr_mae

def plot_catch22_corr_gait(real_samples, generated_samples, save_dir):
    """Correlation of two time series between two time series

    """
    # Correlations
    corr_real = get_catch22_corr_gait(real_samples)
    corr_fake = get_catch22_corr_gait(generated_samples)

 
    # TODO should plot NAN with a color outside of the color palette (maybe black?)
    corr_diff = corr_real - corr_fake
    corr_diff_abs = np.abs(corr_diff.values)
    # MAE of non-nan values
    corr_mae = np.nansum(corr_diff_abs)/np.count_nonzero(~np.isnan(corr_diff_abs))

    # Plotting multiple heatmap with same axis ration https://stackoverflow.com/a/42712772/4615292
    fig_corr,(ax1,ax2,ax3, axcb) = plt.subplots(1,4, 
            gridspec_kw={'width_ratios':[1,1,1,0.08]})
    #ax1.get_shared_y_axes().join(ax2,ax3)
    ax1.sharey(ax2)
    ax2.sharey(ax3)
    #fig_corr_diff = plt.figure()
    #sns.heatmap(corr_diff,vmin=-1, vmax=1, annot=False, cmap="vlag")
    g1 = sns.heatmap(corr_diff,vmin=-1, vmax=1, annot=False, cmap="vlag",cbar=False,ax=ax1)
    ax1.set_title("Real - Fake \n MAE = %0.3f" % corr_mae)
    ax1.set_ylabel('Step Length')
    ax1.set_xlabel('Step Width')
    g2 = sns.heatmap(corr_fake,vmin=-1, vmax=1, annot=False, cmap="vlag",cbar=False,ax=ax2)
    ax2.set_title("Fake")
    g2.set_yticks([])
    g3 = sns.heatmap(corr_real,vmin=-1, vmax=1, annot=False, cmap="vlag",ax=ax3, cbar_ax=axcb)
    ax3.set_title("Real")
    g3.set_yticks([])
    path_corr = '{}/catch22_gait.png'.format(save_dir)
    plt.savefig(path_corr)
    return {'fig_corr' : fig_corr, 'path_corr' : path_corr, 'corr_mae_steplength_stepwidth' : corr_mae}, corr_mae

def get_generators(models_directory, model_basename, config, n_groups):
    generator_coscigan = {}

    for i in range(n_groups):
        # generator_coscigan[i] = Conditional_LSTMGenerator(latent_dim=config['noise_len'], ts_dim=config['nsamples']*config['naxes'], channels=config['naxes'], hidden_dim=512, num_layers=2)
        #alternative arch
        generator_coscigan[i] = AltConditional_LSTMGenerator(latent_dim=config['noise_len'], ts_dim=config['nsamples'], hidden_dim=256, num_layers=2)

    for i in range(n_groups):
        generator_coscigan_temp_dict = torch.load('{}/{}_{}.pt'.format(models_directory, model_basename,i), map_location=torch.device('cpu'))
        new_generator_coscigan_temp_dict = deepcopy(generator_coscigan_temp_dict)
        #for key in generator_coscigan_temp_dict.keys():
        #    new_generator_coscigan_temp_dict[key[7:]] = new_generator_coscigan_temp_dict.pop(key)
        generator_coscigan[i].load_state_dict(new_generator_coscigan_temp_dict)
    return generator_coscigan

def get_fake_samples(n_fakes, models_directory, model_basename, config, n_joint):
    generator = get_generators(models_directory, model_basename, config, n_joint)
    new_noise = torch.randn((n_fakes, config['noise_len'], 1)).float()

    generated_samples = []# list of [samples][axis][time step] each element is a joint
    
    files = [f for f in glob("../Data/Predictions_S*.npy")]
    files.sort()
    ################################################################################
    #Y_true = [1,1,0,1,1,0,0,0,0,1,0,1,0,1,1,1,1,0,0,0,0,1,1,0,0,0,0,0,1,1,0,1,0,1]
    not3=[1,2,4,5,6,7,8,10,11,12,14,15,16,17,18,19,20,21,22,23,24,25,28,29,30,31,32,33]
    files = np.array(files)[not3] #for augmentation only
    #print(files)
    ##################################################################################
    
    real_samples,_ = get_array4CS(files, n_time_steps=config['nsamples'], config=config, window_stride=config['window_stride'], shuffle=True)
    #files = '../Data/data_3d_h36m_gt2.npz'
    #real_samples,_ = get_arrayH36M(files, n_time_steps=config['nsamples'], config=config, window_stride=config['window_stride'], shuffle=False)

    # shape is [samples][joint][axis][time_steps]
    cond = np.expand_dims(real_samples[:n_fakes,-1,:,:],axis=1) #np.concatenate((#np.expand_dims(real_samples[:n_fakes,-4,:,:],axis=1),
    #np.expand_dims(real_samples[:n_fakes,-3,:,:],axis=1),
    #np.expand_dims(real_samples[:n_fakes,-2,:,:],axis=1),
    #np.expand_dims(real_samples[:n_fakes,-1,:,:],axis=1)),axis=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cond = torch.FloatTensor(cond)

    for j in range(n_joint):
        init = torch.FloatTensor(real_samples[:n_fakes,j,:,0])
        init = torch.cat((torch.unsqueeze(init,axis=-1),torch.FloatTensor(np.expand_dims(real_samples[:n_fakes,j,:,1]-real_samples[:n_fakes,j,:,0],axis=-1))),axis=-1)
        generated_samples.append(generator[j](new_noise,init,cond).detach().cpu().numpy())
    generated_samples = np.array(generated_samples)
    #print(f'generated_samples.shape = {generated_samples.shape}')
    #Convert [joint][samples][axis][time_step] -> [samples][joint][axis][time_step]
    generated_samples = np.swapaxes(generated_samples, 0, 1)
    #print(f'generated_samples.shape = {generated_samples.shape}')
    return generated_samples

def experiment_summary(models_directory, model_basename, config, save_dir, summary_path = None):
    
    # experiment parameters
    noise_len=config['noise_len']
    n_time_steps = config['nsamples']
    n_joints = config['njoints']
    n_axes = config['naxes']
    #gen = LSTMGenerator(latent_dim=noise_len, ts_dim=n_time_steps, hidden_dim=config['lstm_hidden_dim'])

    files = [f for f in glob("../Data/Predictions_S*.npy")]
    files.sort()
    ################################################################################
    #Y_true = [1,1,0,1,1,0,0,0,0,1,0,1,0,1,1,1,1,0,0,0,0,1,1,0,0,0,0,0,1,1,0,1,0,1]
    not3=[1,2,4,5,6,7,8,10,11,12,14,15,16,17,18,19,20,21,22,23,24,25,28,29,30,31,32,33]
    files = np.array(files)[not3] #for augmentation only
    ##################################################################################
    
    #files = '../Data/data_3d_h36m_gt2.npz'
    # TODO : fill fps15 list
    real_samples, _ = get_array4CS(files, n_time_steps=config['nsamples'], config=config, window_stride=config['window_stride'], shuffle=True)
    #real_samples,_ = get_arrayH36M(files, n_time_steps=config['nsamples'], config=config, window_stride=config['window_stride'], shuffle=False)
    # shape is [samples][joint][axis][time_steps]
    
#    print(np.reshape(real_samples[:,-2,0,0]>=0.67,[1,-1]).shape)
    
    # report parameters
    n_fakes = real_samples.shape[0]

    generated_samples = get_fake_samples(n_fakes, models_directory, model_basename, config, n_joints)

    kern = np.hanning(10)   # a Hanning window with width 50
    kern /= kern.sum()      # normalize the kernel weights to sum to 1

    generated_samples = scipy.ndimage.convolve1d(generated_samples, kern, -1)
            

    # shape is [samples][joint][axis][time_steps]
    print('generated_samples.shape = {}'.format(generated_samples.shape))
    #sys.exit()

    
    index=[i for i in range(0,5760,30)]
    # test = 20
    # while True:
    #     if np.mean(real_samples[test,-2,:,:]) < 0.45:
    #         # print("0: ",real_samples[test,-2,0,0])
    #         index[0] = test
    #     if np.mean(real_samples[test+50,-2,:,:]) < 0.6 and np.mean(real_samples[test+50,-2,:,:]) > 0.5:
    #         # print("1: ",real_samples[test+50,-2,0,0])
    #         index[1] = test+50
    #     test += 1
    #     if index[0] > 0 and index[1] > 0:
    #         break

    print(index)

    sl1,sw1,_ = get_gait_params(real_samples[index[0],:,:,:])
    sl2,sw2,_ = get_gait_params(real_samples[index[1],:,:,:])
    print("test1")
    plt.figure()
    print("test2")
    plt.plot(real_samples[index[0],3,0,:]-real_samples[index[0],6,0,:])
    print("test3")
    plt.plot(real_samples[index[0],3,1,:]-real_samples[index[0],6,1,:])
    plt.plot(real_samples[index[0],3,2,:]-real_samples[index[0],6,2,:])

    plt.legend(['sl1','sl2','sl3'])
    plt.savefig('Gaittest.png')
    print("test4")


    print('Creating fake gif...')
    #anim(generated_samples[index[0]:index[0]+1,:,:,:],'{}/fake_0.gif'.format(save_dir))
    #anim(generated_samples[index[1]:index[1]+1,:,:,:],'{}/fake_1.gif'.format(save_dir))
    for i in range(len(index)):
    	#anim(generated_samples[index[i]:index[i]+1,:,:,:],'{}/fake_{}.gif'.format(save_dir,i))
    	anim(real_samples[index[i]:index[i]+1,:,:,:], '{}/real_{}.gif'.format(save_dir,i))
    print('Creating real gif...')
    #anim(real_samples[index[0]:index[0]+1,:,:,:], '{}/real_0.gif'.format(save_dir))
    #anim(real_samples[index[1]:index[1]+1,:,:,:], '{}/real_1.gif'.format(save_dir))
    print('done')

    generator = get_generators(models_directory, model_basename, config, config['njoints'])
    new_noise = torch.randn((1, config['noise_len'], 1)).float()
    
    # take conditions from a random sample time point and extend to all time points
    
    #nn = np.random.normal(loc=0.4,scale = 0.1,size=[1,3,n_time_steps])
    #bb = np.broadcast_to(np.array(0),nn.shape)
    stepcond = np.broadcast_to(real_samples[82:83,-2,:,:], [1,3,n_time_steps])
    veccond = np.broadcast_to(real_samples[82:83,-1,:,0:1], [1,3,n_time_steps])
    armcond = np.broadcast_to(real_samples[82:83,-3,:,0:1], [1,3,n_time_steps])
    #timecond = np.broadcast_to(real_samples[82:83,-4,:,0:1], [1,3,n_time_steps])

    cond = np.expand_dims(stepcond,axis=1) #np.concatenate((#np.expand_dims(timecond,axis=1),
    #np.expand_dims(armcond,axis=1),
    #np.expand_dims(stepcond,axis=1)#,
    #np.expand_dims(veccond,axis=1)),axis=1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cond = torch.FloatTensor(cond)

    def generate_with_cond(init, conds):
        g = []
        for j in range(config["njoints"]):
            g.append(generator[j](new_noise,init[0:1,j,:,],conds).detach().cpu().numpy())
            # gsamples2.append(generator[j](new_noise,torch.FloatTensor(real_samples[182:183,j,:,-1]),cond).detach().cpu().numpy())
        
        g = np.array(g)
        g = np.swapaxes(g, 0, 1)

        kern = np.hanning(10)   # a Hanning window with width 50
        kern /= kern.sum()      # normalize the kernel weights to sum to 1

        g = scipy.ndimage.convolve1d(g, kern, -1)
        return g

    init = torch.unsqueeze(torch.FloatTensor(real_samples[82:83,:,:,-1]),axis=-1)
    init = torch.cat((init,torch.FloatTensor(np.expand_dims(real_samples[82:83,:,:,-1]-real_samples[82:83,:,:,-2],axis=-1))),axis=-1)
    gsamples = generate_with_cond(init,cond)
    init = torch.unsqueeze(torch.FloatTensor(gsamples[:,:,:,-1]),axis=-1)
    init = torch.cat((init,torch.FloatTensor(np.expand_dims(gsamples[:,:,:,-1]-gsamples[:,:,:,-2],axis=-1))),axis=-1)
    gsamples2 = generate_with_cond(init,cond)
    init = torch.unsqueeze(torch.FloatTensor(gsamples2[:,:,:,-1]),axis=-1)
    init = torch.cat((init,torch.FloatTensor(np.expand_dims(gsamples2[:,:,:,-1]-gsamples2[:,:,:,-2],axis=-1))),axis=-1)
    gsamples3 = generate_with_cond(init,cond)

    gsamples2 = np.concatenate([gsamples,gsamples2,gsamples3],axis=-1)
    kern = np.hanning(5)   # a Hanning window with width 50
    kern /= kern.sum()      # normalize the kernel weights to sum to 1

    gsamples = scipy.ndimage.convolve1d(gsamples, kern, -1)
    gsamples2 = scipy.ndimage.convolve1d(gsamples2, kern, -1)


    anim(gsamples[0:1,:,:,:],'{}/fake_test.gif'.format(save_dir))
    anim(gsamples2[0:1,:,:,:],'{}/fake_test2.gif'.format(save_dir))
    

    widths = []
    lengths = []
    lengths_label = []
    stdlengths = []
    arms = []
    arms_label = []
    step_times = []
    #Calculate step length in datasets
    max_step = 0.0
    max_i = 0
    min_step = []
    min_i = 0
    for i in range(real_samples.shape[0]):
        step_length, step_width, arm_pos = get_gait_params(real_samples[i,:,:,:])

        _,sl,w = calc_gait(step_length, step_width)
        # lengths.append(l)
        l = calc_variablesteplength(step_length,n_time_steps)
        a = calc_variablesteplength(arm_pos,n_time_steps)
        for j in l:
            lengths.append(j)
        for j in a:
            arms.append(j)
        stdlengths.append(sl)
        widths.append(w)
        lowind = highind = 0
        minima = argrelextrema(np.array(step_length),np.less_equal,order=12)[0]
        maxima = argrelextrema(np.array(step_length),np.greater_equal,order=12)[0]
        for j in range(len(step_length)):
            if j >= maxima[highind] and maxima[highind] > minima[lowind]:
                lowind = min(lowind+1, len(minima)-1)
            if j >= minima[lowind] and minima[lowind] > maxima[highind]:
                highind = min(highind+1, len(maxima)-1)
            step_times.append(np.max((maxima[highind],minima[lowind]))-np.min((maxima[highind],minima[lowind])))
            
        if np.mean(np.max((maxima[highind],minima[lowind]))-np.min((maxima[highind],minima[lowind]))) > max_step:
            max_step = np.mean(np.max((maxima[highind],minima[lowind]))-np.min((maxima[highind],minima[lowind])))
            max_i = i
        #if np.mean(np.max((maxima[highind],minima[lowind]))-np.min((maxima[highind],minima[lowind]))) < min_step:
        min_step.append(np.max(np.max((maxima[highind],minima[lowind]))-np.min((maxima[highind],minima[lowind]))))
            #min_i = i
            
    #print('Max,min;',max_step, min_step)
    bb=np.argsort(min_step)[::-1]
    print("Animating stuff...")
    print(bb[-10:])
    anim(real_samples[bb[-2]:bb[-2]+1,:,:,:],'{}/max_time.gif'.format(save_dir))
    anim(generated_samples[bb[860]:bb[860]+1,:,:,:],'{}/max_time_fake.gif'.format(save_dir))
    anim(real_samples[bb[-2]+9:bb[-2]+10,:,:,:],'{}/max_time1.gif'.format(save_dir))
    anim(generated_samples[bb[975]:bb[975]+1,:,:,:],'{}/max_time_fake1.gif'.format(save_dir))
    anim(real_samples[bb[-2]+19:bb[-2]+20,:,:,:],'{}/max_time2.gif'.format(save_dir))
    anim(generated_samples[bb[-850]:bb[-850]+1,:,:,:],'{}/max_time_fake2.gif'.format(save_dir))
    anim(real_samples[bb[-2]+29:bb[-2]+30,:,:,:],'{}/max_time3.gif'.format(save_dir))
    anim(generated_samples[bb[-975]:bb[-975]+1,:,:,:],'{}/max_time_fake3.gif'.format(save_dir))
    #-550, -975
    widths_fake = []
    lengths_fake = []
    lengths_fake_label = []
    stdlengths_fake = []
    arms_fake = []
    arms_fake_label = []
    step_times_fake = []
    #Calculate step length in datasets
    for i in range(generated_samples.shape[0]):
        step_length, step_width, arm_pos = get_gait_params(generated_samples[i,:,:,:])

        _,sl,w = calc_gait(step_length, step_width)
        # lengths_fake.append(l)
        l = calc_variablesteplength(step_length,n_time_steps)
        a = calc_variablesteplength(arm_pos,n_time_steps)
        for j in l:
            lengths_fake.append(j)
        for j in a:
            arms_fake.append(j)
        stdlengths_fake.append(sl)
        widths_fake.append(w)
        lowind = highind = 0
        minima = argrelextrema(np.array(step_length),np.less_equal,order=12)[0]
        maxima = argrelextrema(np.array(step_length),np.greater_equal,order=12)[0]
        for j in range(len(step_length)):
            if j >= maxima[highind] and maxima[highind] > minima[lowind]:
                lowind = min(lowind+1, len(minima)-1)
            if j >= minima[lowind] and minima[lowind] > maxima[highind]:
                highind = min(highind+1, len(maxima)-1)
            step_times_fake.append(np.max((maxima[highind],minima[lowind]))-np.min((maxima[highind],minima[lowind])))

    sl1, sw1,_ = get_gait_params(generated_samples[index[0],:,:,:])
    sl2, sw2,_ = get_gait_params(generated_samples[index[1],:,:,:])
    
    print(len(lengths),len(lengths_fake))

	#discretize step lengths
    discrete_steps = config['discrete_steps'] # Discretize into 3 values
    divisions = [i/float(discrete_steps) for i in range(1,int(discrete_steps))]
    templengths = lengths
    threshes = np.quantile(templengths,divisions)
    for i in lengths:
        j = discrete_steps-2
        while j >=0:
            if i > threshes[int(j)]:
                lengths_label.append(1.0+(j-(discrete_steps-2.))/discrete_steps)
                j=-10
            j=j-1
            if j == -1:
                lengths_label.append(1.0+(j-(discrete_steps-2.))/discrete_steps)
        #if i > threshes[1]:
        #    lengths_label.append(1.0)
        #elif i > threshes[0]:
        #    lengths_label.append(0.66666)
        #else:
        #    lengths_label.append(0.33333)
    templengths = arms
    threshes = np.quantile(templengths,divisions)
    for i in arms:
        j = discrete_steps-2
        while j >=0:
            if i > threshes[int(j)]:
                arms_label.append(1.0+(j-(discrete_steps-2.))/discrete_steps)
                j=-10
            j=j-1
            if j == -1:
                arms_label.append(1.0+(j-(discrete_steps-2.))/discrete_steps)
        #if i > threshes[1]:
        #    arms_label.append(1.0)
        #elif i > threshes[0]:
        #    arms_label.append(0.66666)
        #else:
        #    arms_label.append(0.33333)
    templengths = lengths_fake        
    threshes = np.quantile(templengths,divisions)
    for i in lengths_fake:
        j = discrete_steps-2
        while j >=0:
            if i > threshes[int(j)]:
                lengths_fake_label.append(1.0+(j-(discrete_steps-2.))/discrete_steps)
                j=-10
            j=j-1
            if j == -1:
                lengths_fake_label.append(1.0+(j-(discrete_steps-2.))/discrete_steps)
        #if i > threshes[1]:
        #    lengths_fake_label.append(1.0)
        #elif i > threshes[0]:
        #    lengths_fake_label.append(0.66666)
        #else:
        #    lengths_fake_label.append(0.33333)
    templengths = arms_fake
    threshes = np.quantile(templengths,divisions)
    for i in arms_fake:
        j = discrete_steps-2
        while j >=0:
            if i > threshes[int(j)]:
                arms_fake_label.append(1.0+(j-(discrete_steps-2.))/discrete_steps)
                j=-10
            j=j-1
            if j == -1:
                arms_fake_label.append(1.0+(j-(discrete_steps-2.))/discrete_steps)
        #if i > threshes[1]:
        #    arms_fake_label.append(1.0)
        #elif i > threshes[0]:
        #    arms_fake_label.append(0.66666)
        #else:
        #    arms_fake_label.append(0.33333)

    #PLOR HISTOGRAMS PER CLASS
    num_classes = 3
    legendtext = ['sl'+str(i) for i in range(num_classes)]

    # plt.figure()
    # plt.plot(step_length)
    # plt.plot(step_width)
    plt.legend(['Real Step', 'Label', 'Calculated Length'])
    plt.savefig('{}/steplength.png'.format(save_dir))
    """
    def plot_stuff(quant, quantlabel,fakequant,quantlabelfake,name):
        plt.figure()
        q1 = np.array(quant)
        q1idx = [i>0.9 for i in np.array(quantlabel)]
        q1 = q1[q1idx]
        q2 = np.array(fakequant)
        q2idx = [i>0.9 for i in np.array(quantlabel)]
        q2 = q2[q2idx]
        plt.hist(q1,bins=np.arange(np.min([np.min(q2),np.min(q1)]),np.max([np.max(q2),np.max(q1)]),(np.min([np.min(q2),np.min(q1)])-np.max([np.max(q2),np.max(q1)]))/-100.),alpha=0.3)
        plt.hist(q2,bins=np.arange(np.min([np.min(q2),np.min(q1)]),np.max([np.max(q2),np.max(q1)]),(np.min([np.min(q2),np.min(q1)])-np.max([np.max(q2),np.max(q1)]))/-100.),alpha=0.3)
        plt.legend(['Real','Fake'])
        plt.title(name+' label1')
        plt.savefig('{}/{}hist1.png'.format(save_dir,name))
        print('WS lengths: ', wasserstein_distance(q1, q2))
        #print('JS:', jensenshannon(q1/np.sum(q1),q2/np.sum(q2)))
        plt.figure()
        q1 = np.array(quant)
        q1idx =[(i<0.9) & (i>0.5) for i in np.array(quantlabel)]
        q1 = q1[q1idx]
        q2 = np.array(fakequant)
        q2idx = [(i<0.9) & (i>0.5) for i in np.array(quantlabel)]
        q2 = q2[q2idx]
        plt.hist(q1,bins=np.arange(np.min([np.min(q2),np.min(q1)]),np.max([np.max(q2),np.max(q1)]),(np.min([np.min(q2),np.min(q1)])-np.max([np.max(q2),np.max(q1)]))/-100.),alpha=0.3)
        plt.hist(q2,bins=np.arange(np.min([np.min(q2),np.min(q1)]),np.max([np.max(q2),np.max(q1)]),(np.min([np.min(q2),np.min(q1)])-np.max([np.max(q2),np.max(q1)]))/-100.),alpha=0.3)
        plt.legend(['Real','Fake'])
        plt.title(name+' label2')
        plt.savefig('{}/{}hist2.png'.format(save_dir,name))
        print('WS lengths: ', wasserstein_distance(q1, q2))
        #print('JS:', jensenshannon(q1/np.sum(q1),q2/np.sum(q2)))
        plt.figure()
        q1 = np.array(quant)
        q1idx=[i<0.5 for i in np.array(quantlabel)]
        q1=q1[q1idx]
        q2 = np.array(fakequant)
        q2idx=[i<0.5 for i in np.array(quantlabel)]
        q2=q2[q2idx]
        plt.hist(q1,bins=np.arange(np.min([np.min(q2),np.min(q1)]),np.max([np.max(q2),np.max(q1)]),(np.min([np.min(q2),np.min(q1)])-np.max([np.max(q2),np.max(q1)]))/-100.),alpha=0.3)
        plt.hist(q2,bins=np.arange(np.min([np.min(q2),np.min(q1)]),np.max([np.max(q2),np.max(q1)]),(np.min([np.min(q2),np.min(q1)])-np.max([np.max(q2),np.max(q1)]))/-100.),alpha=0.3)
        plt.legend(['Real','Fake'])
        plt.title(name+' label3')
        plt.savefig('{}/{}hist3.png'.format(save_dir,name))
        print('WS lengths: ', wasserstein_distance(q1, q2))
        #print('JS:', jensenshannon(q1/np.sum(q1),q2/np.sum(q2)))
        """
    
    #length confusion matrix
    cml = confusion_matrix(np.round(np.array(lengths_label)*discrete_steps),np.round(np.array(lengths_fake_label)*discrete_steps),normalize='all')
    cma = confusion_matrix(np.round(np.array(arms_label)*discrete_steps),np.round(np.array(arms_fake_label)*discrete_steps),normalize='all')
    
    plt.figure()
    disp = ConfusionMatrixDisplay(confusion_matrix=cml)
    disp.plot()
    plt.show()
    plt.savefig('{}/cml.png'.format(save_dir))
    
    plt.figure()
    disp = ConfusionMatrixDisplay(confusion_matrix=cma)
    disp.plot()
    plt.show()
    plt.savefig('{}/cma.png'.format(save_dir))
    
    #plot_stuff(lengths,lengths_label,lengths_fake,lengths_fake_label,'step_lengths')
    #plot_stuff(arms,arms_label,arms_fake,arms_fake_label,'armswing_lengths')

    plt.figure()
    plt.hist(lengths,bins=np.arange(0,0.75,0.75/75.),alpha=0.3)
    plt.hist(lengths_fake,bins=np.arange(0,0.75,0.75/75.),alpha=0.3)
    plt.legend(['Real','Fake'])
    plt.savefig('{}/steplengthhist.png'.format(save_dir))
    print('Step Length')
    print('WS lengths: ', wasserstein_distance(lengths, lengths_fake))
    print('JS:', jensenshannon(lengths[:n_fakes]/np.sum(lengths[:n_fakes]),lengths_fake[:n_fakes]/np.sum(lengths_fake[:n_fakes])))

    plt.figure()
    plt.hist(arms,bins=np.arange(0,0.5,0.5/75.),alpha=0.3)
    plt.hist(arms_fake,bins=np.arange(0,0.5,0.5/75.),alpha=0.3)
    plt.legend(['Real','Fake'])
    plt.savefig('{}/armswinghist.png'.format(save_dir))
    print('Arm Swing')
    print('WS lengths: ', wasserstein_distance(arms, arms_fake))
    print('JS:', jensenshannon(arms[:n_fakes]/np.sum(arms[:n_fakes]),arms_fake[:n_fakes]/np.sum(arms_fake[:n_fakes])))

    plt.figure()
    plt.hist(step_times,alpha=0.3)
    plt.hist(step_times_fake,alpha=0.3)
    plt.legend(['Real','Fake'])
    plt.savefig('{}/steptimeshist.png'.format(save_dir))
    print('Cadence')
    print('WS lengths: ', wasserstein_distance(step_times, step_times_fake))
    print('JS:', jensenshannon(lengths[:n_fakes]/np.sum(lengths[:n_fakes]),lengths_fake[:n_fakes]/np.sum(lengths_fake[:n_fakes])))


    plt.figure()
    plt.hist(widths,bins=np.arange(0,0.5,0.5/75.),alpha=0.3)
    plt.hist(widths_fake,bins=np.arange(0,0.5,0.5/75.),alpha=0.3)
    plt.legend(['Real','Fake'])
    plt.savefig('{}/stepwidthhist.png'.format(save_dir))
    print('Step Width')
    print('WS widths: ', wasserstein_distance(widths, widths_fake))
    print('JS:', jensenshannon(widths[:n_fakes]/np.sum(widths[:n_fakes]),widths_fake[:n_fakes]/np.sum(widths_fake[:n_fakes])))

    plt.figure()
    plt.hist(stdlengths,bins=np.arange(0,0.5,0.5/75.),alpha=0.3)
    plt.hist(stdlengths_fake,bins=np.arange(0,0.5,0.5/75.),alpha=0.3)
    plt.legend(['Real','Fake'])
    plt.savefig('{}/steplengthstdhist.png'.format(save_dir))
    print('Step Length Var')
    print('WS stds: ', wasserstein_distance(stdlengths, stdlengths_fake))
    print('JS:', jensenshannon(stdlengths[:n_fakes]/np.sum(stdlengths[:n_fakes]),stdlengths_fake[:n_fakes]/np.sum(stdlengths_fake[:n_fakes])))

    print('Median real lengths: ', np.median(lengths))
    print('Median fake lengths: ', np.median(lengths_fake))
    print('Median real widths: ', np.median(widths))
    print('Median fake widths: ', np.median(widths_fake))

    plt.figure()
    plt.plot(generated_samples[index[0],3,0,:]-generated_samples[index[0],6,0,:])
    plt.plot(generated_samples[index[0],3,1,:]-generated_samples[index[0],6,1,:])
    plt.plot(generated_samples[index[0],3,2,:]-generated_samples[index[0],6,2,:])
    plt.legend(legendtext)
    plt.savefig('{}/Gaittestfake.png'.format(save_dir))
    
    
    #Try a hist fit to a lot of step data
    from scipy.stats import norm,skewnorm
    from scipy import stats, optimize
    def peak(x,A,a,loc,scale):
    	return A*stats.skewnorm.pdf(x,a=a,loc=loc,scale=scale)
    	
    def model(x,A1,a1,loc1,scale1,A2,a2,loc2,scale2):
    	return peak(x,A1,a1,loc1,scale1)+peak(x,A2,a2,loc2,scale2)
    	
    p0=(1.0,1.0,10.,1.,0.2,1.0,20.,1.)
    
    def fit_param(real_dist, fake_dist,name):
        plt.figure()
        n,bins,patches = plt.hist(fake_dist,bins=np.arange(0.,1.1*np.max(fake_dist),1.1*np.max(fake_dist)/75.),density=True, alpha=0.3)
        #plt.hist(real_dist,bins=np.arange(0.,1.1*np.max(fake_dist),1.1*np.max(fake_dist)/75.),density=True, alpha=0.3)
        popt,pcov = optimize.curve_fit(
        model,bins[:-1], n, p0,
        bounds = [(0,0,8,0,0,0,18,0),(1000,1000,12,1000,1000,1000,22,1000)])
        yhat = model(np.linspace(0.,1.1*np.max(fake_dist),75), *popt)
        plt.grid(True)
        plt.plot(np.linspace(0.,1.1*np.max(fake_dist),75),yhat,'r',linewidth=5)
        plt.show()
        plt.plot(np.linspace(0.,1.1*np.max(fake_dist),75),peak(np.linspace(0.,1.1*np.max(fake_dist),75), popt[0],popt[1],popt[2],popt[3]),'b--',linewidth=3)
        plt.plot(np.linspace(0.,1.1*np.max(fake_dist),75),peak(np.linspace(0.,1.1*np.max(fake_dist),75), popt[4],popt[5],popt[6],popt[7]),'g--',linewidth=3)
        plt.title('Step time histogram of PD dataset')
        plt.legend(['Bimodal Gaussian','Peak 1', 'Peak 2'])
        plt.savefig('{}/testfit{}.png'.format(save_dir,name))
    
        plt.figure()
        n,bins,patches = plt.hist(fake_dist,bins=np.arange(0.,1.1*np.max(fake_dist),1.1*np.max(fake_dist)/75.),density=True, alpha=0.3)
        plt.hist(real_dist,bins=np.arange(0.,1.1*np.max(fake_dist),2*np.max(fake_dist)/75.),density=True, alpha=0.3)
        (a,l,s) = skewnorm.fit(fake_dist)
        (a2,l2,s2) = skewnorm.fit(real_dist)
        plt.grid(True)
        test = skewnorm.pdf(np.linspace(0.,1.1*np.max(fake_dist),75),a,l,s)
        test2 = skewnorm.pdf(np.linspace(0.,1.1*np.max(fake_dist),75),a2,l2,s2)
        plt.plot(np.linspace(0.,1.1*np.max(fake_dist),75),test,'r--')
        plt.plot(np.linspace(0.,1.1*np.max(fake_dist),75),test2,'g--')
        plt.show()
        plt.title('Real: {:.2f},{:.2f},{:.2f}. Fake: {:.2f},{:.2f},{:.2f}'.format(a,l,s,a2,l2,s2))
        plt.savefig('{}/testskewfit{}.png'.format(save_dir,name))

    #fit_param(widths,widths_fake,'step')
    #fit_param(arms,arms_fake,'arms')
    #fit_param(step_times,step_times_fake,'cadence')    

    # fake
    fake_joint_figs = []
    fake_joint_paths = []
    for joint_i in range(n_joints):
        #fig_fakes, path_fakes = plot_fake_joint(generated_samples = generated_samples_coscigan[joint_i], save_dir=save_dir, label=f'{joint_i}')
        fig_fakes, path_fakes = plot_fake_joint(generated_samples[:, joint_i, :, :], n_axes, save_dir=save_dir, label='fake_{}'.format(joint_i))
        fake_joint_figs.append(fig_fakes)
        fake_joint_paths.append(path_fakes)

    # Correlation of gait parameters
    corr_results, corr_mae = plot_catch22_corr_gait(real_samples, generated_samples, save_dir) ###################################################################################################
    #Catch22 vs gait param correlations
    c22 = np.zeros((real_samples.shape[0],n_joints,3,22))
    g22 = np.zeros((real_samples.shape[0],1))

    for i in range(real_samples.shape[0]):
        sl,sw,_ = get_gait_params(real_samples[i,:,:,:])
        g22[i],_,_ = calc_gait(sl,sw) #mean step length for sample i
        for joint_i in range(1, n_joints):
            for axis_i in range(n_axes):
                c22[i,joint_i,axis_i,:] = pycatch22.catch22_all(real_samples[i,joint_i,axis_i,:])['values']
    #print(np.corrcoef(c22[:,1,0,:].T,g22.T))
    #print(np.corrcoef(c22[:,1,0,:].T,g22.T).shape)
    
    for i in range(1,n_joints):
        test = np.corrcoef(np.mean(c22[:,i,:,:],axis=1).T,g22.T)
        plt.figure()
        sns.heatmap(test[:-1,-1:],vmin=-1, vmax=1, cmap="vlag")
        plt.show()
        plt.savefig('{}/gaitcorr_joint{}.png'.format(save_dir,i))
        plt.close()
        #test2x = np.corrcoef(c22[:,i,0,:].T,g22.T)
        #test2y = np.corrcoef(c22[:,i,1,:].T,g22.T)
        #test2z = np.corrcoef(c22[:,i,2,:].T,g22.T)
        #print('Strongest correlations, joint{}: '.format(i),np.argmax(test2x[:-1,-1]),np.max(test2x[:-1,-1]))
        #print('Strongest correlations, joint{}: '.format(i),np.argmax(test2y[:-1,-1]),np.max(test2y[:-1,-1]))
        #print('Strongest correlations, joint{}: '.format(i),np.argmax(test2z[:-1,-1]),np.max(test2z[:-1,-1]))    
    
    
    # Pair-wise catch22 correlations (Real vs Fake)
    print(f'real_samples.shape : {real_samples.shape}')
    print(f'generated_samples.shape : {generated_samples.shape}')
    corr_maes = []
    for joint_i in range(1, n_joints):
        for joint_j in range(joint_i,n_joints):
            for axis_i in range(n_axes):
                for axis_j in range(axis_i, n_axes):
                    corr_results, corr_mae = plot_catch22_corr(real_samples, generated_samples, (joint_i,axis_i), (joint_j,axis_j), save_dir) ###################################################################################################
                    corr_maes.append(corr_mae)
                    
     



    # Real
    real_joint_figs = []
    real_joint_paths = []
    for joint_i in range(n_joints):
        fig_reals, path_reals = plot_joint(real_samples[:, joint_i, :, :], n_axes, save_dir=save_dir, label='real_{}'.format(joint_i))
        real_joint_figs.append(fig_reals)
    #fig_reals = plot_real_joint(real_samples[:, 0, :, :], n_groups, n_time_steps, save_dir)

     # Summary image
    fig_summary = plt.figure(figsize=(10,7))
    n_summary_rows = 1
    n_summary_columns = 2
    fig_summary.add_subplot(n_summary_rows, n_summary_columns, 1)
    plt.hist(corr_maes)
    plt.xlabel('MAE')
    plt.ylabel('Count')
    plt.title('MAE of catch-22 corrs') 
    
     # img_catch22_corr = cv2.imread(corr_results['path_corr'])
    # plt.imshow(img_catch22_corr)
    fig_summary.add_subplot(n_summary_rows, n_summary_columns, 2)
    plt.boxplot(corr_maes)
    plt.ylim([0,0.75])
    plt.title('Summary - MAE of corrs')
    plt.ylabel('MAE of catch-22 corrs')
    # img_fakes = cv2.imread(fake_joint_paths[0])
    # plt.imshow(img_fakes)
    plt.savefig('{}/summary_fig.png'.format(save_dir)) 
    print(np.mean(corr_maes))
    
    # Saving metrics
    # np.savez(f'{save_dir}/metrics.npz', corr_mae_0_0_0_1=corr_results['corr_mae_0_0_0_1'])

    # if summary_path is not None:
    #     p = PdfPages(summary_path)
    #     fig_summary.savefig(p, format='pdf')
    #     fig_nums = plt.get_fignums()  
    #     figs = [plt.figure(n) for n in fig_nums]
    #     for fig in figs[:-1]:
    #         fig.savefig(p, format='pdf')
    #     p.close()
    plt.close('all')
    
    print(config)
    with open(save_dir+'/params.txt', 'w') as f:
        print(config, file=f)

if __name__=="__main__":
    #dataset_path = '../Dataset/right_hand_15fps.csv'
    models_directory = Path('../Results/Models')
    model_basename = 'test_Generator'
    config = {'noise_len':32, 'n_joints': 2, 'n_time_steps': 150}
    experiment_summary(models_directory, model_basename, config, 'summary_test', 'summary_test/test.pdf')
