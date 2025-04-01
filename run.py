import argparse
from report import experiment_summary
from cg import COSCIGAN
from pathlib import Path
from multirun import run_with_range, run_with_random

parser = argparse.ArgumentParser()
parser.add_argument('--njoints', type=int, default=15)
parser.add_argument('--nepochs', type=int, default=2)
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--nsamples', type=int, default=150)
parser.add_argument('--naxes', type=int, default=3)
parser.add_argument('--criterion', type=str, default='BCE')
parser.add_argument('--glr', type=float, default=0.001)
parser.add_argument('--dlr', type=float, default=0.001)
parser.add_argument('--cdlr', type=float, default=0.001)
parser.add_argument('--gamma', type=float, default=0.5)
parser.add_argument('--noise_len', type=int, default=32)
parser.add_argument('--window_stride', type=int, default=1)
parser.add_argument('--save_dir', type=str, default='../Results/Models/')
parser.add_argument('--runrange', action='store_true')
parser.add_argument('--multirun', action='store_true')
parser.add_argument('--discrete_steps', type=int, default=3)
# TODO: #Add options for multi run, or range of parameters

n_joints = parser.parse_args().njoints
num_epochs = parser.parse_args().nepochs
batch_size = parser.parse_args().batch_size
n_samples = parser.parse_args().nsamples
n_axes = parser.parse_args().naxes
criterion = parser.parse_args().criterion
generator_lr = parser.parse_args().glr
discriminator_lr = parser.parse_args().dlr
central_discriminator_lr = parser.parse_args().cdlr
gamma = parser.parse_args().gamma
noise_len = parser.parse_args().noise_len
window_stride = parser.parse_args().window_stride
save_dir = parser.parse_args().save_dir
runrange = parser.parse_args().runrange
multirun = parser.parse_args().multirun
discrete_steps = parser.parse_args().discrete_steps

config = vars(parser.parse_args())
models_directory = Path(save_dir)
model_basename = 'test_Generator'

# #testing
# import h5py
# with h5py.File('/data/lbidulka/pose_datasets/mpii/train.h5','r') as f:
#     print(f.keys())
#     print(f['center'])#,f['imgname'][0:3],f['index'][0:3], f['name'][0:3], f['name_'][0:3], f['normalize'][0:3], f['part'][0:3], 
#     #f['person'][0:3], f['scale'][0:3], f['torsoangle'][0:3], f['visible'][0:3])

if runrange:
    run_with_range(config, nruns=10, param_min=1, step = 10) #Testing windowstride only for now
    raise SystemExit(0)

if multirun:
    run_with_random(config, nruns=25, offset=25)
    raise SystemExit(0)

COSCIGAN(config,
        n_joints,
        num_epochs,
        batch_size,
        n_samples,
        n_axes,
        criterion=criterion,
        generator_lr=generator_lr,
        discriminator_lr=discriminator_lr,
        central_discriminator_lr=central_discriminator_lr,
        gamma_value=gamma,
        noise_len=noise_len,
        window_stride=window_stride,
        save_dir=save_dir)


experiment_summary(models_directory, model_basename, config, save_dir, 'summary_test/test.pdf')

