# Format of the data input for coscigan with joints
# a numpy file with the following format
# Discussion : coscigan will get a generator per joint
# Ideally the data format would be [sample][joint][axis]
#

from pathlib import Path
from glob import glob
import report
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import cnames
from matplotlib import animation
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


def get_array4CS(files, n_time_steps, config, window_stride=1, shuffle=True):
    """Returns a numpy array format : [sample][joint][axis][time_step]"""
    # TODO : implement shuffle
    all_sd3 = []
    i=-1
    for f in files:
        i=i+1
        s3d = np.load(f)

        # [time_step][joint][axis] - > [joint][axis][time_step]
        s3d = np.swapaxes(s3d, 0, 1)
        s3d = np.swapaxes(s3d, 1, 2)

        if Path(f).name in FPS30_FILES:
            s3d = s3d[:,:,::2]#Scaling factor for high frame rate

        if s3d.shape[2] < n_time_steps:
            print(f'Skipping {f} with shape {s3d.shape} because there is not enough samples')
            continue
            
        #print('4CS Animate...')
        #report.anim(np.expand_dims(s3d,axis=0),'fullvideo'+str(i)+'.gif')
        
       
        s3d[:,0,:] = s3d[:,0,:]-np.expand_dims(s3d[0,0,:],axis=0) #Center coordinate system on hip on average (or at all times?)
        s3d[:,1,:] = s3d[:,1,:]-np.expand_dims(s3d[0,1,:],axis=0)
        s3d[:,2,:] = s3d[:,2,:]-np.expand_dims(s3d[0,2,:],axis=0)
        s3d_sliding = [s3d[:,:,i:i+n_time_steps] for i in range(0,s3d.shape[2]-n_time_steps+1,window_stride)]
        all_sd3.append(s3d_sliding)
        #print('file', f,': ',len(s3d_sliding))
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

    lengths = np.zeros((np_sd3.shape[0],1,1,n_time_steps)) #steplengths
    step_times = np.zeros((np_sd3.shape[0],1,1,n_time_steps)) #time for one full step
    a_lengths = np.zeros((np_sd3.shape[0],1,1,n_time_steps)) #armswing lengths

    for i in range(np_sd3.shape[0]):
        v1,v2 = np.transpose(vecA[i,0,:,:]),np.transpose(vecB[i,0,:,:])
        cp = np.cross(v1[:,None,:],v2) #broadcast for speed
        forward_vec[i,0,:,:] = np.array([cp[j,j,:] for j in range(np_sd3.shape[3])]).T

        #Calculate step length in datasets
        #step_lengths = []
        step_length = np.zeros((n_time_steps))
        arm_length = np.zeros((n_time_steps))
        for t in range(np_sd3.shape[-1]):
            step_length[t] = np.dot(np_sd3[i,3,:,t]-np_sd3[i,6,:,t],forward_vec[i,0,:,t]) #distance between feet in facing direction
            arm_length[t] = np.dot(np_sd3[i,11,:,t],forward_vec[i,0,:,t]) #left hand position

        minima = argrelextrema(np.array(step_length),np.less_equal,order=12)[0]
        maxima = argrelextrema(np.array(step_length),np.greater_equal,order=12)[0]
        minima2 = argrelextrema(np.array(arm_length),np.less_equal,order=12)[0]
        maxima2 = argrelextrema(np.array(arm_length),np.greater_equal,order=12)[0]

        lowind = highind = lowind2 = highind2 = 0
        current_step_time = 0
        for j in range(n_time_steps):
            if j >= maxima[highind] and maxima[highind] > minima[lowind]:
                lowind = min(lowind+1, len(minima)-1)
            if j >= minima[lowind] and minima[lowind] > maxima[highind]:
                highind = min(highind+1, len(maxima)-1)
            if j >= maxima2[highind2] and maxima2[highind2] > minima2[lowind2]:
                lowind2 = min(lowind2+1, len(minima2)-1)
            if j >= minima2[lowind2] and minima2[lowind2] > maxima2[highind2]:
                highind2 = min(highind2+1, len(maxima2)-1)
            lengths[i,0,0,j] = np.abs(step_length[minima[lowind]]-step_length[maxima[highind]])
            a_lengths[i,0,0,j] = np.abs(arm_length[minima2[lowind2]]-arm_length[maxima2[highind2]])
            step_times[i,0,0,j] = np.max((maxima[highind],minima[lowind]))-np.min((maxima[highind],minima[lowind]))

    step_times = step_times/np.max(step_times)#normalize

    #discretize step lengths
    discrete_steps = config['discrete_steps'] # Discretize into x values
    divisions = [i/discrete_steps for i in range(1,discrete_steps)]
    
    templengths = lengths
    threshes = np.quantile(templengths,divisions)

    lengths = np.broadcast_to((templengths>=-9999)*1, forward_vec.shape)
    for i in range(discrete_steps-1):
    	lengths = lengths+np.broadcast_to((templengths>=threshes[i])*1, forward_vec.shape)
    lengths = lengths/discrete_steps

    #discretize arm lengths
    templengths = a_lengths
    threshes2 = np.quantile(templengths,divisions)
    a_lengths = np.broadcast_to((templengths>-9999)*1, forward_vec.shape)
    for i in range(discrete_steps-1):
    	a_lengths = a_lengths+np.broadcast_to((templengths>=threshes2[i])*1, forward_vec.shape)
    a_lengths = a_lengths/discrete_steps

    #discretize step times
    temptimes = step_times
    threshes3 = np.quantile(temptimes,divisions)
    step_times = np.broadcast_to((temptimes>-9999)*1, forward_vec.shape)
    for i in range(discrete_steps-1):
    	step_times = step_times+np.broadcast_to((temptimes>=threshes3[i])*1, forward_vec.shape)
    step_times = step_times/discrete_steps

    np_sd3 = np.concatenate((np_sd3,step_times),axis=1)
    np_sd3 = np.concatenate((np_sd3,a_lengths),axis=1)
    np_sd3 = np.concatenate((np_sd3,lengths),axis=1)
    np_sd3 = np.concatenate((np_sd3,forward_vec),axis=1)

    np_sd3 = np_sd3[:,[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,-3,-2,-1],0:3,:] #Select 9 joints for now, and forward vec
    #print(np.shape(np_sd3))
    
    return np_sd3, (threshes,threshes2,threshes3)

def get_arrayH36M(filename, n_time_steps, config, window_stride=150, shuffle=True):
    """Returns a numpy array format : [sample][joint][axis][time_step]"""
    
    dat = dict(np.load(filename,allow_pickle=True))['positions_3d'][()]
    subjects = list(dat.keys())
    
    all_sd3 = []
    for subject in subjects:
        #print(subject)
        for cam in range(3):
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

    lengths = np.zeros((np_sd3.shape[0],1,1,n_time_steps)) #steplengths
    step_times = np.zeros((np_sd3.shape[0],1,1,n_time_steps)) #time for one full step
    a_lengths = np.zeros((np_sd3.shape[0],1,1,n_time_steps)) #armswing lengths

    for i in range(np_sd3.shape[0]):
        v1,v2 = np.transpose(vecA[i,0,:,:]),np.transpose(vecB[i,0,:,:])
        cp = np.cross(v1[:,None,:],v2) #broadcast for speed
        forward_vec[i,0,:,:] = np.array([cp[j,j,:] for j in range(np_sd3.shape[3])]).T

        #Calculate step length in datasets
        #step_lengths = []
        step_length = np.zeros((n_time_steps))
        arm_length = np.zeros((n_time_steps))
        for t in range(np_sd3.shape[-1]):
            step_length[t] = np.dot(np_sd3[i,3,:,t]-np_sd3[i,6,:,t],forward_vec[i,0,:,t]) #distance between feet in facing direction
            arm_length[t] = np.dot(np_sd3[i,11,:,t],forward_vec[i,0,:,t]) #left hand position

        minima = argrelextrema(np.array(step_length),np.less_equal,order=12)[0]
        maxima = argrelextrema(np.array(step_length),np.greater_equal,order=12)[0]
        minima2 = argrelextrema(np.array(arm_length),np.less_equal,order=12)[0]
        maxima2 = argrelextrema(np.array(arm_length),np.greater_equal,order=12)[0]

        lowind = highind = lowind2 = highind2 = 0
        current_step_time = 0
        for j in range(n_time_steps):
            if j >= maxima[highind] and maxima[highind] > minima[lowind]:
                lowind = min(lowind+1, len(minima)-1)
            if j >= minima[lowind] and minima[lowind] > maxima[highind]:
                highind = min(highind+1, len(maxima)-1)
            if j >= maxima2[highind2] and maxima2[highind2] > minima2[lowind2]:
                lowind2 = min(lowind2+1, len(minima2)-1)
            if j >= minima2[lowind2] and minima2[lowind2] > maxima2[highind2]:
                highind2 = min(highind2+1, len(maxima2)-1)
            lengths[i,0,0,j] = np.abs(step_length[minima[lowind]]-step_length[maxima[highind]])
            a_lengths[i,0,0,j] = np.abs(arm_length[minima2[lowind2]]-arm_length[maxima2[highind2]])
            step_times[i,0,0,j] = np.max((maxima[highind],minima[lowind]))-np.min((maxima[highind],minima[lowind]))

    step_times = step_times/np.max(step_times)#normalize

    #discretize step lengths
    discrete_steps = config['discrete_steps'] # Discretize into x values
    divisions = [i/discrete_steps for i in range(1,discrete_steps)]
    
    templengths = lengths
    threshes = np.quantile(templengths,divisions)

    lengths = np.broadcast_to((templengths>=-9999)*1, forward_vec.shape)
    for i in range(discrete_steps-1):
    	lengths = lengths+np.broadcast_to((templengths>=threshes[i])*1, forward_vec.shape)
    lengths = lengths/discrete_steps

    #discretize arm lengths
    templengths = a_lengths
    threshes2 = np.quantile(templengths,divisions)
    a_lengths = np.broadcast_to((templengths>-9999)*1, forward_vec.shape)
    for i in range(discrete_steps-1):
    	a_lengths = a_lengths+np.broadcast_to((templengths>=threshes2[i])*1, forward_vec.shape)
    a_lengths = a_lengths/discrete_steps

    #discretize step times
    temptimes = step_times
    threshes3 = np.quantile(temptimes,divisions)
    step_times = np.broadcast_to((temptimes>-9999)*1, forward_vec.shape)
    for i in range(discrete_steps-1):
    	step_times = step_times+np.broadcast_to((temptimes>=threshes3[i])*1, forward_vec.shape)
    step_times = step_times/discrete_steps

    np_sd3 = np.concatenate((np_sd3,step_times),axis=1)
    np_sd3 = np.concatenate((np_sd3,a_lengths),axis=1)
    np_sd3 = np.concatenate((np_sd3,lengths),axis=1)
    np_sd3 = np.concatenate((np_sd3,forward_vec),axis=1)

    np_sd3 = np_sd3[:,[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,-3,-2-1],0:3,:] #Select 9 joints for now, and forward vec
    #print(np.shape(np_sd3))
    
    return np_sd3, (threshes,threshes2,threshes3)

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
