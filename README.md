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

## Commands

### Test command

```
python run.py --dataset data_frame_sine_normal
```

### 3d keypoints generation

First create the dataset
```
TODO
```

Then, run the training command
```
python run.py --dataset test --batch_size 4 --nsamples 125 --Ngroups 6
```

## TODO

* Use the Catch22 features (drafted in `notebooks/generate_data.ipynb`)