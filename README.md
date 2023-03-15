# parkinson_avatar
Generating avatar with parkinson-related movements

## Environment
* pytorch
* pycatch22 (install with `conda install -c conda-forge pycatch22`)

## Data

### raw data
Should be in put in `../Dataset/parkinson/outputs_finetuned/`


There is a file for each subject with format name `Predictions_S??.npy`. Each file is an numpy array with a shape of [N, joint, axis], where

* N : # of time step
* joint : one of 15 joint of human body in 3D spaces (see below for name mapping)
* axis : 3D axis corresponding to space dimension (TODO what is the mapping?)

3D poses are relative to the pelvis joint. (Pelvice joint is always zero).

15 Human Joints:
* 0: pelvis
* 1: right hip
* 2:right knee
* 3: right ankle
* 4:left hip
* 5: left knee
* 6:left ankle
* 7:neck
* 8:head
* 9: right shoulder
* 10: right elbow
* 11:right hand
* 12:left shoulder
* 13: left elbow
* 14: left hand(base)

### Sampling rates

* S01,S28,S29,S31 (and S02? TBC) are 30 fps
* Others are 15 fps

## Commands

### Test command

```
python run.py --dataset data_frame_sine_normal
```

### 3d keypoints generation

First create the dataset, the following command with create a dataset named `right_hand_15fps` which contains only one joint (right hand) from the files at 15 fps

```
python process_keypoints.py
```

Then, run the training command
```
python run.py --dataset right_hand_15fps --batch_size 4 --nsamples 150 --Ngroups 3
```

To run multiple training with different parameters, run the following command
```
python multirun.py 
```

## TODOs

### Easier
- [ ] ROB : Create traing samples from sliding window (or random windows)
- [ ] Implement a configuration file for the parameters
- [ ] Add the 30 fps files (see data above) to the training set. Must skip every other time step to "convert" it to 15 fps.
- [ ] `report.py` Catch22 all channels (currently only channel 0 & 1)


### Harder
- [ ] Make cosci-GAN conditional
- [ ] one generator to produce the 3 space channel (i.e. Gen output is the X, Y Z of a joint)
