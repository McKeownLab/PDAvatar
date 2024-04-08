# Format of the data input for coscigan with joints
# a numpy file with the following format
# Discussion : coscigan will get a generator per joint
# Ideally the data format would be [sample][joint][axis]
#

from pathlib import Path
from glob import glob
import math

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema

window_stride = 1
# TODO do all
#0: pelvis
#1: right hip
#2:right knee
#3: right ankle
#4:left hip
#5: left knee
#6:left ankle
#7:neck
#8:head
#9: right shoulder
#10: right elbow
#11:right hand
#12:left shoulder
#13: left elbow
#14: left hand(base)
JOINT_IDS = {'pelvis' : 0, 'right_hip' : 1, 'right_knee' : 2,
            'right_ankle' : 3, 'left_hip' : 4, 'left_knee': 5,
            'left ankle' : 6, 'neck' : 7, 'head': 8,
            'right_shoulder': 9, 'right_elbow': 10, 'right_hand' : 11,
            'left_shoulder' : 12, 'left_elbow': 13, 'left_hand': 14,
            }



FPS30_FILES = [f'Predictions_{i}.npy' for i in ('S01','S02','S28','S29','S31')]


def get_array4CS(files, n_time_steps, window_stride=1, shuffle=True):
    """Returns a numpy array format : [sample][joint][axis][time_step]"""
    # TODO : implement shuffle
    all_sd3 = []
    for f in files:
        s3d = np.load(f)

        # [time_step][joint][axis] - > [joint][axis][time_step]
        s3d = np.swapaxes(s3d, 0, 1)
        s3d = np.swapaxes(s3d, 1, 2)

        if Path(f).name in FPS30_FILES:
            s3d = s3d[:,:,::2]#Scaling factor for high frame rate
        if s3d.shape[2] < n_time_steps:
            print(f'Skipping {f} with shape {s3d.shape} because there is not enough samples')
            continue
        s3d_sliding = [s3d[:,:,i:i+n_time_steps] for i in range(0,s3d.shape[2]-n_time_steps+1,window_stride)]
        all_sd3.append(s3d_sliding)
        np_sd3 = np.vstack(all_sd3)
        
    #Normalize by hip to shoulder length
    normlength = np.linalg.norm(np_sd3[:,0:1,:,:] - np_sd3[:,9:10,:,:],axis=2)
    np_sd3 = np.divide(np_sd3,np.broadcast_to(np.expand_dims(normlength,1),np_sd3.shape))/2

    #Add a forward facing vector to the end
    forward_vec = np.zeros((np_sd3.shape[0],1, np_sd3.shape[2],np_sd3.shape[3]))
    vecA = np_sd3[:,4:5,:,:] - np_sd3[:,1:2,:,:]
    vecB = np_sd3[:,8:9,:,:] - np_sd3[:,1:2,:,:]
    normA = np.linalg.norm(vecA,axis=2)
    normB = np.linalg.norm(vecB,axis=2)
    vecA = np.divide(vecA, np.broadcast_to(np.expand_dims(normA,1),vecA.shape))
    vecB = np.divide(vecB, np.broadcast_to(np.expand_dims(normB,1),vecB.shape))
    lengths = []
    for i in range(np_sd3.shape[0]):
        v1,v2 = np.transpose(vecA[i,0,:,:]),np.transpose(vecB[i,0,:,:])
        cp = np.cross(v1[:,None,:],v2) #broadcast for speed
        forward_vec[i,0,:,:] = np.array([cp[j,j,:] for j in range(np_sd3.shape[3])]).T

        #Calculate step length in datasets
        step_lengths = []
        step_length = np.zeros((n_time_steps))
        # step_widths = []
        # step_width = np.zeros((n_time_steps))
        for t in range(np_sd3.shape[-1]):
            # side_vec = width_vec[i,0,:,t]
            step_length[t] = np.dot(np_sd3[i,3,:,t]-np_sd3[i,6,:,t],forward_vec[i,0,:,t]) #distance between feet in facing direction
            # step_width[t] = np.dot(np_sd3[i,3,:,t]-np_sd3[i,6,:,t],side_vec)

        minima = argrelextrema(np.array(step_length),np.less_equal,order=16)[0]
        maxima = argrelextrema(np.array(step_length),np.greater_equal,order=16)[0]
        # minima2 = argrelextrema(np.array(step_width),np.less_equal,order=16)[0]
        # maxima2 = argrelextrema(np.array(step_width),np.greater_equal,order=16)[0]

        all = [np.abs(step_length[minima[j]]-step_length[maxima[j]]) for j in range(min(len(minima),len(maxima)))]
        # all2 = [np.abs(step_width[minima2[j]]-step_width[maxima2[j]]) for j in range(min(len(minima2),len(maxima2)))]
        lengths.append(np.mean(all))
        # widths.append(np.mean(all2))

    lengths = np.broadcast_to(np.reshape(np.array(lengths)>.3,[forward_vec.shape[0],1,1,1])*1,forward_vec.shape)*2

    np_sd3 = np.concatenate((np_sd3,lengths),axis=1)
    np_sd3 = np.concatenate((np_sd3,forward_vec),axis=1)

    np_sd3 = np_sd3[:,[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14-2,-1],0:3,:]/2 #Select only right knee for now, and forward vec
    # print(np.shape(np_sd3))
    
    return np_sd3

def get_arrayH36M(filename, n_time_steps, window_stride=150, shuffle=True):
    """Returns a numpy array format : [sample][joint][axis][time_step]"""
    
    dat = dict(np.load(filename,allow_pickle=True))['positions_3d'][()]
    subjects = list(dat.keys())
    
    all_sd3 = []
    for subject in subjects:
        print(subject)
        for cam in range(1):
            s3d = dat[subject]['Walking'][cam]
            s3d[:,:,0] = s3d[:,:,0]-np.expand_dims(s3d[:,0,0],axis=-1) #Center coordinate system on hip on average (or at all times?)
            s3d[:,:,1] = s3d[:,:,1]-np.expand_dims(s3d[:,0,1],axis=-1)
            s3d[:,:,2] = s3d[:,:,2]-np.expand_dims(s3d[:,0,2],axis=-1)

            # [time_step][joint][axis] - > [joint][axis][time_step]
            print(s3d.shape)
            s3d = np.swapaxes(s3d, 0, 1)
            s3d = np.swapaxes(s3d, 1, 2)

            s3d = s3d[:,:,::4]#Scaling factor for high frame rate - scales to 15fps

            if s3d.shape[2] < n_time_steps:
                print(f'Skipping {f} with shape {s3d.shape} because there is not enough samples')
                continue
            s3d_sliding = [s3d[:,:,i:i+n_time_steps] for i in range(0,s3d.shape[2]-n_time_steps+1,window_stride)]
            all_sd3.append(s3d_sliding)
            np_sd3 = np.vstack(all_sd3)

    #Normalize by hip to shoulder length
    normlength = np.linalg.norm(np_sd3[:,0:1,:,:] - np_sd3[:,9:10,:,:],axis=2)
    np_sd3 = np.divide(np_sd3,np.broadcast_to(np.expand_dims(normlength,1),np_sd3.shape))/4
            
    #Add a forward facing vector to the end
    forward_vec = np.zeros((np_sd3.shape[0],1, np_sd3.shape[2],np_sd3.shape[3]))
    vecA = np_sd3[:,4:5,:,:] - np_sd3[:,1:2,:,:]
    vecB = np_sd3[:,8:9,:,:] - np_sd3[:,1:2,:,:]
    normA = np.linalg.norm(vecA,axis=2)
    normB = np.linalg.norm(vecB,axis=2)
    vecA = np.divide(vecA, np.broadcast_to(np.expand_dims(normA,1),vecA.shape))
    vecB = np.divide(vecB, np.broadcast_to(np.expand_dims(normB,1),vecB.shape))

    # widths = []
    # width_vec = np_sd3[:,4:5,:,:] - np_sd3[:,1:2,:,:]
    # normA = np.linalg.norm(width_vec,axis=2)
    # width_vec = np.divide(width_vec, np.broadcast_to(np.expand_dims(normA,1),width_vec.shape))
    # lengths = []
    lengths = np.zeros((np_sd3.shape[0],1,1,n_time_steps))
    # stdlengths = []

    for i in range(np_sd3.shape[0]):
        v1,v2 = np.transpose(vecA[i,0,:,:]),np.transpose(vecB[i,0,:,:])
        cp = np.cross(v1[:,None,:],v2) #broadcast for speed
        forward_vec[i,0,:,:] = np.array([cp[j,j,:] for j in range(np_sd3.shape[3])]).T

        #Calculate step length in datasets
        step_lengths = []
        step_length = np.zeros((n_time_steps))
        # step_widths = []
        # step_width = np.zeros((n_time_steps))
        for t in range(np_sd3.shape[-1]):
            # side_vec = width_vec[i,0,:,t]
            step_length[t] = np.dot(np_sd3[i,3,:,t]-np_sd3[i,6,:,t],forward_vec[i,0,:,t]) #distance between feet in facing direction
            # step_width[t] = np.dot(np_sd3[i,3,:,t]-np_sd3[i,6,:,t],side_vec)

        minima = argrelextrema(np.array(step_length),np.less_equal,order=12)[0]
        maxima = argrelextrema(np.array(step_length),np.greater_equal,order=12)[0]
        # minima2 = argrelextrema(np.array(step_width),np.less_equal,order=16)[0]
        # maxima2 = argrelextrema(np.array(step_width),np.greater_equal,order=16)[0]

        lowind = highind = 0
        for j in range(n_time_steps):
            if j >= maxima[highind] and maxima[highind] > minima[lowind]:
                lowind = min(lowind+1, len(minima)-1)
            if j >= minima[lowind] and minima[lowind] > maxima[highind]:
                highind = min(highind+1, len(maxima)-1)
            lengths[i,0,0,j] = np.abs(step_length[minima[lowind]]-step_length[maxima[highind]])

        # all = [np.abs(step_length[minima[j]]-step_length[maxima[j]]) for j in range(min(len(minima),len(maxima)))]
        # all2 = [np.abs(step_width[minima2[j]]-step_width[maxima2[j]]) for j in range(min(len(minima2),len(maxima2)))]
        # lengths.append(np.mean(all))

        # stdlengths.append(np.std(all))
        # widths.append(np.mean(all2))

    templengths = lengths
    # lengths = np.broadcast_to(np.reshape(np.array(templengths)>.6,[forward_vec.shape[0],1,1,1])*1,forward_vec.shape) # label2
    # lengths2 = np.broadcast_to(np.reshape(np.array(templengths)>.4,[forward_vec.shape[0],1,1,1])*1,forward_vec.shape)# label1
    lengths = np.broadcast_to((templengths>0.4)*1, forward_vec.shape)
    lengths2 = np.broadcast_to((templengths>0.5)*1, forward_vec.shape)
    lengths3 = np.broadcast_to((templengths>0.6)*1, forward_vec.shape)
    # lengths4 = np.broadcast_to((templengths>0.5)*1, forward_vec.shape)
    # lengths5 = np.broadcast_to((templengths>0.55)*1, forward_vec.shape)
    # lengths6 = np.broadcast_to((templengths>0.65)*1, forward_vec.shape)
    lengths = (lengths+lengths2+lengths3)/3 #6 labels

    np_sd3 = np.concatenate((np_sd3,lengths),axis=1)
    np_sd3 = np.concatenate((np_sd3,forward_vec),axis=1)

    np_sd3 = np_sd3[:,[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14-2,-1],0:3,:] #Select 9 joints for now, and forward vec
    print(np.shape(np_sd3))
    
    return np_sd3

def get_joint_ts(fname, joints, n_time_steps, fps15 = True):
    """Returns a dataframe in the format expected by cosci-gan"""

    factor = 1 if fps15 else 2 #Scaling factor for high frame rate
    s3d = np.load(fname)
    if s3d.shape[0] < n_time_steps//factor:
        print(f'Skipping {fname} with shape {s3d.shape} because there is not enough samples')
        return None
    ts3D = [(s3d[::factor, i, 0], s3d[::factor, i, 1],  s3d[::factor, i, 2]) for i in range(s3d.shape[1])]
    dic4df = {} # Will contain [joint_axis][time series]
    for joint in joints:
        for ax in range(3):
            dic4df[f'{joint}_{ax}'] = ts3D[JOINT_IDS[joint]][ax]
    df_joints_TS = pd.DataFrame(dic4df)
    
    joint_ts_dic = {} # format [joint][list of chunk3D_flatten]
    # Where chunk3D_flatten is the chunks of each axis appended, i.e. size is 3*n_time_steps
    for joint in joints:
        joint_ts_dic[joint] = []
    for i in range(0,len(df_joints_TS)-n_time_steps+1,window_stride):
        chunk_df = df_joints_TS.iloc[i:i+n_time_steps]
        for joint in joints:
            chunk_joint = [chunk_df[f'{joint}_{ax}'] for ax in range(3)]
            joint_ts_dic[joint].append(np.concatenate(chunk_joint))
    return joint_ts_dic

def get_list4CS(fname, joints, n_time_steps, fps15 = True):
    """Creates a list to run COSCI-GAN"""
    jt_ts1 = get_joint_ts(fname, joints, n_time_steps, fps15)
    if jt_ts1 is None:
        return None
    # Concatenate all joints
    list4CS = jt_ts1[joints[0]]
    for joint in joints[1:]:
        list4CS = [np.concatenate((i,j)) for i,j in zip(list4CS, jt_ts1[joint])]
    return list4CS

def create_file4CS(files, joints, n_time_steps, save_name):
    """Creates a file to run COSCI-GAN"""
    fps30files = ('S01','S02','S28','S29','S31')
    list4CS = [get_list4CS(fname, joints, n_time_steps,fname.split('_')[-1][:-4] not in fps30files) for fname in files]
    list4CS = [x for x in list4CS if x is not None] 
    print([len(x) for x in list4CS])
    list4CS = np.vstack(list4CS)
    print(list4CS.shape)

    # Not the most elegant choice...
    #pd.DataFrame(list4CS).to_csv(save_name, header=None, index=None)
    print(f'File for COSCI-GAN saved as {save_name}')


if __name__ == "__main__":
    #create_file4CS("../Dataset/parkinson/outputs_finetuned/Predictions_S01.npy", ('pelvis','right_hip'), n_time_steps = 125, save_name="/home/dmi/Dataset/test.csv")
    #files = ("../Dataset/parkinson/outputs_finetuned/Predictions_S01.npy", "../Dataset/parkinson/outputs_finetuned/Predictions_S01.npy")
    # fps30files = ('S01','S02','S28','S29','S31')
    #fps30files = ()
    files = [f for f in glob("../Data/Predictions_S*.npy")]
    files = sorted(files)
    #print(sorted(files))
    #files2remove = [f.split('_')[-1][:-4] for f in glob("../Dataset/parkinson/outputs_finetuned/Predictions_S*.npy")]
    #print(files2remove)
    #create_file4CS(files, ('pelvis','right_hip'), n_time_steps = 125, save_name="/home/dmi/Dataset/test.csv")
    create_file4CS(files, ('right_hand',), n_time_steps = 150, save_name="../Dataset/right_hand_15fps.csv")
    #create_file4CS(files, ('right_hand',), n_time_steps = 150, save_name="test.csv")
    # a = get_array4CS(files, n_time_steps=150, fps15=[], window_stride=1, shuffle=True)
    # print(f'a.shape = {a.shape}')
