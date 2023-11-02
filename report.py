import sys
from pathlib import Path
from glob import glob

from copy import deepcopy
import matplotlib.pyplot as plt
import seaborn as sns
import random
import cv2
import scipy
from matplotlib.backends.backend_pdf import PdfPages

import numpy as np
import pandas as pd

import torch

import pycatch22

from process_keypoints import get_array4CS
from process_keypoints import get_arrayH36M
from models.gan3D.gan_conv import Generator
from models.gan3D.gan_conv import LSTMGenerator
from models.gan3D.gan_conv import Conditional_LSTMGenerator

from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import cnames
from matplotlib import animation

#=============================================================================================
def anim(x_t,filename):
    x_t = x_t[0,:,:,:] #X-t will be passed as N,joint,axes,t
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
        (7, 8) #C-N
    ]

    stick_lines = [ax.plot([], [], [], 'k-')[0] for _ in stick_defines]

    # prepare the axes limits
    ax.set_xlim((-1.5,1.5))
    ax.set_ylim((-1.5,1.5)) # note usage of z coordinate
    ax.set_zlim((-1.5,1.5 ))# note usage of y coordinate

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
    anim = animation.FuncAnimation(fig, animate, init_func=init, frames=None, interval=30, blit=True)
    # saving to m4 using ffmpeg writer
    writervideo = animation.PillowWriter(fps=15)
    anim.save(filename, writer=writervideo)
    plt.close()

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

def get_catch22_corr_fake(generated_samples_coscigan, joint_ax1, joint_ax2):
    df1 = pd.DataFrame(generated_samples_coscigan[:,joint_ax1[0], joint_ax1[1]]).apply(lambda x : pycatch22.catch22_all(x)['values'], axis=1, result_type='expand')
    df2 = pd.DataFrame(generated_samples_coscigan[:,joint_ax2[0], joint_ax2[1]]).apply(lambda x : pycatch22.catch22_all(x)['values'], axis=1, result_type='expand')
    corr = pd.concat([df1, df2], axis=1).corr()
    return corr.iloc[:22, 22:]

def plot_catch22_corr_fake(generated_samples_coscigan, n_groups, save_dir):
    # TODO : do for each pair of channel
    ch1 = 0
    ch2 = 1
    corr_fake_01 = get_catch22_corr_fake(generated_samples_coscigan, ch1, ch2)
    fig = plt.figure()
    sns.heatmap(corr_fake_01,vmin=-1, vmax=1, annot=False, cmap="vlag")
    _ = plt.title("Catch22 fake CH{} vs CH{}".format(ch1,ch2))
    save_path = '{}/catch22_fake_CH{}vsCH{}.png'.format(save_dir,ch1,ch2)
    plt.savefig(save_path)
    return fig, save_path

#def get_catch22_corr_real(real_samples, joint_ax1, joint_ax2):
def get_catch22_corr(samples, joint_ax1, joint_ax2):
    """Correlation of ch1 and ch2 for the given dataframe"""
    df1 = pd.DataFrame(samples[:,joint_ax1[0], joint_ax1[1]]).apply(lambda x : pycatch22.catch22_all(x)['values'], axis=1, result_type='expand')
    df2 = pd.DataFrame(samples[:,joint_ax2[0], joint_ax2[1]]).apply(lambda x : pycatch22.catch22_all(x)['values'], axis=1, result_type='expand')
    corr = pd.concat([df1, df2], axis=1).corr()
    return corr.iloc[:22, 22:]

def plot_catch22_corr_real(df, n_groups, n_time_steps, save_dir):
    # TODO : do for each pair of channel
    ch1 = 0
    ch2 = 1
    corr_real_01 = get_catch22_corr_real(df, 0, 1, n_time_steps)
    fig = plt.figure()
    sns.heatmap(corr_real_01,vmin=-1, vmax=1, annot=False, cmap="vlag")
    _ = plt.title("Catch22 real CH{} vs CH{}".format(ch1,ch2))
    plt.savefig('{}/catch22_real_CH{}vsCH{}.png'.format(save_dir,ch1,ch2))
    return fig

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
    ax1.get_shared_y_axes().join(ax2,ax3)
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

def get_generators(models_directory, model_basename, config, n_groups):
    generator_coscigan = {}

    for i in range(n_groups):
        generator_coscigan[i] = Conditional_LSTMGenerator(latent_dim=config['noise_len'], ts_dim=config['nsamples']*config['naxes'], channels=config['naxes'], hidden_dim=512, num_layers=2)
        #alternative arch
        # generator_coscigan[i] = LSTMGenerator(latent_dim=config['noise_len'], ts_dim=config['naxes'], channels=config['naxes'], hidden_dim=512, num_layers=2)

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
    
    # files = [f for f in glob("../Data/Predictions_S*.npy")]
    # real_samples = get_array4CS(files, n_time_steps=config['nsamples'], window_stride=config['window_stride'], shuffle=True)
    files = '../Data/data_3d_h36m_gt2.npz'
    real_samples = get_arrayH36M(files, n_time_steps=config['nsamples'], window_stride=config['window_stride'], shuffle=True)

    # shape is [samples][joint][axis][time_steps]
    cond = real_samples[:1024,-1,:,:]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cond = torch.FloatTensor(cond)

    for j in range(n_joint):
        generated_samples.append(generator[j](new_noise,cond).detach().cpu().numpy())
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

    # report parameters
    n_fakes = 1024

    generated_samples = get_fake_samples(n_fakes, models_directory, model_basename, config, n_joints)

    kern = np.hanning(10)   # a Hanning window with width 50
    kern /= kern.sum()      # normalize the kernel weights to sum to 1

    generated_samples = scipy.ndimage.convolve1d(generated_samples, kern, -1)

    # shape is [samples][joint][axis][time_steps]
    print('generated_samples.shape = {}'.format(generated_samples.shape))
    #sys.exit()
    # files = [f for f in glob("../Data/Predictions_S*.npy")]
    files = '../Data/data_3d_h36m_gt2.npz'
    # TODO : fill fps15 list
    # real_samples = get_array4CS(files, n_time_steps=config['nsamples'], window_stride=config['window_stride'], shuffle=True)
    real_samples = get_arrayH36M(files, n_time_steps=config['nsamples'], window_stride=config['window_stride'], shuffle=True)
    # shape is [samples][joint][axis][time_steps]

    print('Creating fake gif...')
    anim(generated_samples,'fake.gif')
    print('Creating real gif...')
    anim(real_samples, 'real.gif')
    print('done')

    # fake
    fake_joint_figs = []
    fake_joint_paths = []
    for joint_i in range(n_joints):
        #fig_fakes, path_fakes = plot_fake_joint(generated_samples = generated_samples_coscigan[joint_i], save_dir=save_dir, label=f'{joint_i}')
        fig_fakes, path_fakes = plot_fake_joint(generated_samples[:, joint_i, :, :], n_axes, save_dir=save_dir, label='fake_{}'.format(joint_i))
        fake_joint_figs.append(fig_fakes)
        fake_joint_paths.append(path_fakes)



    # Correlation
    print(f'real_samples.shape : {real_samples.shape}')
    print(f'generated_samples.shape : {generated_samples.shape}')
    corr_maes = []
    for joint_i in range(n_joints):
        for joint_j in range(joint_i,n_joints):
            for axis_i in range(n_axes):
                for axis_j in range(axis_i, n_axes):
                    corr_results, corr_mae = plot_catch22_corr(real_samples, generated_samples, (joint_i,axis_i), (joint_j,axis_j), save_dir) ###################################################################################################
                    corr_maes.append(corr_mae)
    # fig_catch22_fake, path_catch22_fake = plot_catch22_corr_fake(generated_samples_coscigan, n_groups, save_dir)
    # fig_catch22_real = plot_catch22_corr_real(df, n_groups, n_time_steps, save_dir)




    # Real
    real_joint_figs = []
    real_joint_paths = []
    for joint_i in range(n_joints):
        fig_reals, path_reals = plot_joint(real_samples[:, joint_i, :, :], n_axes, save_dir=save_dir, label='real_{}'.format(joint_i))
        real_joint_figs.append(fig_reals)
    #fig_reals = plot_real_joint(real_samples[:, 0, :, :], n_groups, n_time_steps, save_dir)

    # Summary image
    fig_summary = plt.figure(figsize=(10,7))
    fig_summary = plt.figure(figsize=(10, 7))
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
    plt.title('Summary - MAE of corrs')
    plt.ylabel('MAE of catch-22 corrs')
    # img_fakes = cv2.imread(fake_joint_paths[0])
    # plt.imshow(img_fakes)
    plt.savefig('{}/summary_fig.png'.format(save_dir))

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
