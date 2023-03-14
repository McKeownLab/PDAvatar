from pathlib import Path

from copy import deepcopy
import matplotlib.pyplot as plt
import seaborn as sns
import random
import cv2
from matplotlib.backends.backend_pdf import PdfPages

import numpy as np
import pandas as pd

import torch

import pycatch22

from cg import LSTMGenerator


def plot_reals(df, n_groups, n_time_steps, save_dir, y_lim=(-1, 1)):
    nrows, ncols = 3,3
    fig, axs = plt.subplots(nrows, ncols, figsize=(9, 9))
    for row in range(nrows):
        for col in range(ncols):
            real_sample = random.randint(0, len(df) -1)
            for i in range(n_groups):
                axs[row, col].plot(df.iloc[real_sample, i*n_time_steps:(i+1)*n_time_steps].values, label=f'ch{i + 1}')
            axs[row, col].set_ylim(y_lim)
            axs[row, col].grid()
            axs[row, col].text(0.1, 0.8, f'Real Sample # {real_sample}')
    fig.savefig(f'{save_dir}/real_samples.png')
    return fig


def plot_fakes(generated_samples_coscigan, n_groups, save_dir, y_lim = (-1, 1)):
    """plotting multiple fake samples"""
    nrows, ncols = 3,3
    fig, axs = plt.subplots(nrows, ncols, figsize=(9, 9))
    for row in range(nrows):
        for col in range(ncols):
            fake_sample = random.randint(0, generated_samples_coscigan[0].shape[0] -1 )
            for ch in range(n_groups): 
                axs[row, col].plot(generated_samples_coscigan[ch][fake_sample, :], label=f'Channel {ch + 1}')
            axs[row, col].set_ylim(y_lim)
            axs[row, col].grid()
            axs[row, col].text(0.1, 0.8, f'Fake Sample # {fake_sample}')
    save_path = f'{save_dir}/fake_samples.png'
    fig.savefig(save_path)
    return fig, save_path

def get_catch22_corr_fake(generated_samples_coscigan, ch1, ch2):
    ch1s = generated_samples_coscigan[ch1]
    ch2s = generated_samples_coscigan[ch2]
    df1 = pd.DataFrame(ch1s).apply(lambda x : pycatch22.catch22_all(x)['values'], axis=1, result_type='expand')
    df2 = pd.DataFrame(ch2s).apply(lambda x : pycatch22.catch22_all(x)['values'], axis=1, result_type='expand')
    corr = pd.concat([df1, df2], axis=1).corr()
    return corr.iloc[:22, 22:]

def plot_catch22_corr_fake(generated_samples_coscigan, n_groups, save_dir):
    # TODO : do for each pair of channel
    ch1 = 0
    ch2 = 1
    corr_fake_01 = get_catch22_corr_fake(generated_samples_coscigan, ch1, ch2)
    fig = plt.figure()
    sns.heatmap(corr_fake_01,vmin=-1, vmax=1, annot=False, cmap="vlag")
    _ = plt.title(f"Catch22 fake CH{ch1} vs CH{ch2}")
    save_path = f'{save_dir}/catch22_fake_CH{ch1}vsCH{ch2}.png'
    plt.savefig(save_path)
    return fig, save_path

def get_catch22_corr_real(df, ch1, ch2, n_time_steps):
    """Correlation of ch1 and ch2 for the given dataframe"""
    df1 = df.iloc[:,ch1*n_time_steps:(ch1+1)*n_time_steps].apply(lambda x : pycatch22.catch22_all(x)['values'], axis=1, result_type='expand')
    df2 = df.iloc[:,ch2*n_time_steps:(ch2+1)*n_time_steps].apply(lambda x : pycatch22.catch22_all(x)['values'], axis=1, result_type='expand')
    corr = pd.concat([df1, df2], axis=1).corr()
    return corr.iloc[:22, 22:]

def plot_catch22_corr_real(df, n_groups, n_time_steps, save_dir):
    # TODO : do for each pair of channel
    ch1 = 0
    ch2 = 1
    corr_real_01 = get_catch22_corr_real(df, 0, 1, n_time_steps)
    fig = plt.figure()
    sns.heatmap(corr_real_01,vmin=-1, vmax=1, annot=False, cmap="vlag")
    _ = plt.title(f"Catch22 real CH{ch1} vs CH{ch2}")
    plt.savefig(f'{save_dir}/catch22_real_CH{ch1}vsCH{ch2}.png')
    return fig

def plot_catch22_corr(df, generated_samples_coscigan, n_groups, n_time_steps, save_dir):
    # TODO : do for each pair of channel
    ch1 = 0
    ch2 = 1

    # Correlations
    corr_real = get_catch22_corr_real(df, ch1, ch2, n_time_steps)
    corr_fake = get_catch22_corr_fake(generated_samples_coscigan, ch1, ch2)
 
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
    ax1.set_title(f"Real - Fake \n MAE = {corr_mae:0.3f}")
    ax1.set_ylabel(f'CH{ch1}')
    ax1.set_xlabel(f'CH{ch2}')
    g2 = sns.heatmap(corr_fake,vmin=-1, vmax=1, annot=False, cmap="vlag",cbar=False,ax=ax2)
    ax2.set_title("Fake")
    g2.set_yticks([])
    g3 = sns.heatmap(corr_real,vmin=-1, vmax=1, annot=False, cmap="vlag",ax=ax3, cbar_ax=axcb)
    ax3.set_title("Real")
    g3.set_yticks([])
    path_corr = f'{save_dir}/catch22_CH{ch1}vsCH{ch2}.png'
    plt.savefig(path_corr)
    return {'fig_corr' : fig_corr, 'path_corr' : path_corr, f'corr_mae_ch{ch1}_ch{ch2}' : corr_mae}

def get_generators(models_directory, model_basename, config, n_groups):
    generator_coscigan = {}

    for i in range(n_groups):
        generator_coscigan[i] = LSTMGenerator(config['noise_len'], config['n_time_steps'], hidden_dim=config['lstm_hidden_dim'], num_layers=config['lstm_nlayer'])    

    for i in range(n_groups):
        generator_coscigan_temp_dict = torch.load(f'{models_directory}/{model_basename}_{i}.pt', map_location=torch.device('cpu'))
        new_generator_coscigan_temp_dict = deepcopy(generator_coscigan_temp_dict)
        for key in generator_coscigan_temp_dict.keys():
            new_generator_coscigan_temp_dict[key[7:]] = new_generator_coscigan_temp_dict.pop(key)
        generator_coscigan[i].load_state_dict(new_generator_coscigan_temp_dict)
    return generator_coscigan

def get_fake_samples(n_fakes, models_directory, model_basename, config, n_groups):
    generator_coscigan = get_generators(models_directory, model_basename, config, n_groups)
    new_noise = torch.randn((n_fakes, config['noise_len'])).float()

    generated_samples_coscigan = {}

    for i in range(n_groups):
        generated_samples_coscigan[i] = generator_coscigan[i](new_noise).detach().cpu().numpy()
    return generated_samples_coscigan

def experiment_summary(dataset_path, models_directory, model_basename, config, save_dir, summary_path = None):

    # experiment parameters
    noise_len=config['noise_len']
    n_time_steps = config['n_time_steps']
    n_groups = 3
    gen = LSTMGenerator(latent_dim=noise_len, ts_dim=n_time_steps, hidden_dim=config['lstm_hidden_dim'])

    # report parameters
    n_fakes = 1024

    generated_samples_coscigan = get_fake_samples(n_fakes, models_directory, model_basename, config, n_groups)
    df = pd.read_csv(dataset_path, header=None)

    # fake
    fig_fakes, path_fakes = plot_fakes(generated_samples_coscigan, n_groups, save_dir)

    # Correlation
    corr_results = plot_catch22_corr(df, generated_samples_coscigan, n_groups, n_time_steps, save_dir)
    #fig_catch22_fake, path_catch22_fake = plot_catch22_corr_fake(generated_samples_coscigan, n_groups, save_dir)
    #fig_catch22_real = plot_catch22_corr_real(df, n_groups, n_time_steps, save_dir)



    # Real
    fig_reals = plot_reals(df, n_groups, n_time_steps, save_dir)

    # Summary image
    fig_summary = plt.figure(figsize=(10, 7))
    n_summary_rows = 1
    n_summary_columns = 2
    fig_summary.add_subplot(n_summary_rows, n_summary_columns, 1)
    img_catch22_corr = cv2.imread(corr_results['path_corr'])
    plt.imshow(img_catch22_corr)
    fig_summary.add_subplot(n_summary_rows, n_summary_columns, 2)
    img_fakes = cv2.imread(path_fakes)
    plt.imshow(img_fakes)

    # Saving metrics
    np.savez(f'{save_dir}/metrics.npz', corr_mae_ch1_ch2=corr_results['corr_mae_ch0_ch1'])

    if summary_path is not None:
        p = PdfPages(summary_path)
        fig_summary.savefig(p, format='pdf')
        fig_nums = plt.get_fignums()  
        figs = [plt.figure(n) for n in fig_nums]
        for fig in figs[:-1]:
            fig.savefig(p, format='pdf')
        p.close()
    plt.close('all')

if __name__=="__main__":
    dataset_path = '/home/dmi/Dataset/right_hand_15fps.csv'
    models_directory = '/home/dmi/Results/Models/with_CD'
    #model_basename = 'with_CD_LSTM_G_LSTM_D_CD_type_MLP_3_100_0_57_right_hand_15fps_100_4_150_BCE_gamma_5.0_Glr_0.001_Dlr_0.001_CDlr_0.0001_noiselen_32_Generator'
    model_basename = 'with_CD_LSTM_G_LSTM_D_CD_type_MLP_3_100_0_57_right_hand_15fps_10000_32_150_BCE_gamma_5.0_Glr_0.0001_Dlr_0.0001_CDlr_1e-05_noiselen_32_Generator'
    experiment_summary(dataset_path, models_directory, model_basename, 'summary_test')
