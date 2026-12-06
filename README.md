# Walking in Every Direction

A Robinson/Star-tiling scaffold for sampling the walking directions of
simulated pedestrians, headless data generation with a Unity simulation, and
PyTorch training of a footstep-detection network on the resulting synthetic
data, which detects real footsteps on SensFloor sensor mats of the same shape.

Code and data for the experiments in

> J. Dünnweber, J. Geyer: *Walking in Every Direction: Aperiodic Data Enrichment
> and Anisotropic Kernels for Floor-Sensor Gait Analysis.* Submitted to the
> Journal of Ambient Intelligence and Smart Environments (JAISE).

It extends our earlier work on footstep detection with floor sensor mats
(J. Geyer, M. Melzer, J. Dünnweber, A. Sarkar: *Human Step Movement Imitation
for Training Privacy-Aware Intelligent Environments*, IEEE IE 2026,
doi:10.1109/IE69249.2026.11539056).

## What this code is good for

Floor sensor mats (here: SensFloor) detect footsteps without cameras. An
instance segmentation network assigns simultaneously active sensor
triangles to individual feet; it is trained mainly on synthetic footsteps
from a Unity simulation of walking humans driven by motion capture data.
This repository lets you

- **train and evaluate the network** on the four conditions of Table 3 in
  the paper: scarce real data only, synthetic data with the earlier
  narrow-range heading sampler (±60°), with a naive uniform 360° sampler, and
  with the direction-unbiased Robinson/Star-tiling sampler combined with
  direction-sensitive (anisotropic) convolution kernels;
- **repeat the training with several random seeds**, including an extra
  condition (Robinson headings with isotropic kernels) that separates the
  effect of the heading sampler from that of the kernels;
- **regenerate the synthetic training data** with the Unity simulation
  (optional, all data used in the paper is included);
- **verify** the property of the Robinson tiling the heading sampler relies on.

## Repository layout

```
code/                     PyTorch code
  train.py, evaluate.py   entry points (training / precision-recall at IoU 0.50, 0.75, 0.95)
  archs/                  isotropic network and the anisotropic variant
                          (oriented_conv2d.py: bank of five oriented 1x3 kernels)
  losses/                 discriminative loss (pixel embeddings)
  postprocess/            mean-shift clustering and IoU matching
  split_real_data.py      fixed split of the 49 real recordings (33 train / 16 test)
data/                     all data used in the paper (see below)
data_generation/
  generate_headings.py    heading samplers (naive 360°, Robinson)
  verify_robinson_axes.py numerical check of the Robinson heading sampler
  installUnity.sh         installs Unity Hub on Fedora/RHEL
  unity/                  headless data generation with the Unity simulation
run_smoketest.sh          2-epoch check that the environment works
run_table3_final.sh       trains and evaluates the four Table 3 conditions
run_table3_seeds.sh       the same with seeds 1-3, plus Robinson + isotropic
run_baselines.sh          conventional baselines and matched evaluation (see below)
```

## Data

Every line of a `data/*.txt` file is one training example:
`<800-character activation string>:<mask>,<mask>,...,` where the
activation string is the 20 x 40 grid of sensor triangles (row-major, 0/1)
and each mask is another 800-character 0/1 string marking the triangles of
one foot.

| File | Content |
|---|---|
| `real_scarce.txt` | 49 hand-annotated real recordings (bus and grocery store) |
| `real_scarce_train.txt`, `real_heldout_test.txt` | fixed split of the above: 33 for training (condition 1), 16 held out as the common test set of all conditions |
| `train_synthetic_old_range.txt` | 25918 synthetic examples, narrow-range heading sampler (condition 2) |
| `train_naive_360.txt` | 25918 synthetic examples, uniform 360° headings (condition 3) |
| `train_robinson.txt` | 25918 synthetic examples, Robinson/Star headings (condition 4) |
| `val_synthetic.txt` | synthetic validation set used during training |
| `smoketest/` | four examples for `run_smoketest.sh` |

## How to run it

Requirements: Python 3.11 or newer, PyTorch, scikit-learn, NumPy, Matplotlib.
A CUDA GPU is strongly recommended; install the PyTorch build that matches
your CUDA version (<https://pytorch.org/get-started/locally/>).

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
./run_smoketest.sh                          # seconds; checks the environment

EPOCHS=200 DEVICE=cuda ./run_table3_final.sh
cat results/table3_rows.tex                 # Table 3 rows (precision/recall at IoU 0.5)
cat results/*/eval.csv                      # all IoU thresholds
```

With two GPUs, run disjoint rows in parallel, e.g.
`CUDA_VISIBLE_DEVICES=0 ROWS="1 3" ./run_table3_final.sh` and
`CUDA_VISIBLE_DEVICES=1 ROWS="2 4" ./run_table3_final.sh`.
Finished rows are skipped when a script is restarted (`FORCE=1` retrains).

Repeated runs with seeds (results and mean ± standard deviation in
`results_seeds/summary.txt`):

```bash
./run_table3_seeds.sh        # env: CONDS, SEEDS, GPUS, PER_GPU, EPOCHS
```

For reference, on an AMD Ryzen Threadripper PRO 7965WX with two NVIDIA RTX
4000 Ada GPUs, 200 epochs took about 52-58 minutes per synthetic condition
(one run per GPU) and under two minutes for condition 1. Single training
runs on the 16 held-out recordings vary noticeably with the random seed;
compare conditions with `run_table3_seeds.sh` rather than single runs.

## Conventional baselines and matched evaluation

Added for the revision of the paper, to compare the network with methods
that need no training and to score all methods with a stricter metric.

| File | Purpose |
|---|---|
| `code/baselines.py` | Baseline 1: connected components of activated triangles (sharing an edge or a corner, using the real triangle layout; 4-/8-connectivity on the 20 x 40 array for comparison). Baseline 2: mean-shift and DBSCAN clustering of triangle centroids, with the bandwidth/eps chosen on the synthetic validation set only. |
| `code/evaluate_matched.py` | Scores trained models with exactly the same metrics as `baselines.py`. |
| `run_baselines.sh` | Runs the baselines and evaluates every trained model it finds (`results/<row>/models/` from `run_table3_final.sh`, `results_seeds/<cond>/seed<k>/models/` from `run_table3_seeds.sh`) on the real held-out test set and the synthetic validation set; writes per-model results and `summary.txt` (mean ± sd over seeds) to `results_baselines/`. |

Both report two metrics at IoU 0.50 / 0.75 / 0.95:

- **legacy**: the metric of `evaluate.py` (best IoU per annotated foot,
  averaged per frame). It does not penalize superfluous predicted clusters,
  so precision equals recall.
- **matched**: one-to-one (Hungarian) matching of predicted and annotated
  feet; precision = matched / predicted clusters, recall = matched /
  annotated feet, F1, pooled over all frames.

```bash
./run_table3_seeds.sh     # trains the models (GPU), if not done yet
./run_baselines.sh        # CPU only, about 30-40 minutes
cat results_baselines/baselines.txt results_baselines/summary.txt
```

## Walking-direction data (in progress)

For the direction-estimation experiments, the Unity simulation can also
record which walker every foot belongs to, the foot and walker positions and
the walker's yaw (`T4_LABELS=1`, see `data_generation/unity/apply_unity_patch.py`).
Every line of `Labels.txt` belongs to the line of `TrainingData.txt` with the
same number:

```
<session>-<scene>;<frame>;<time>;<foot> <foot> ...
<foot> = rootId,rootTag,footName,footX,footZ,rootX,rootZ,rootYaw   (metres, degrees)
```

Heading samplers (`data_generation/generate_headings.py --mode ...`):

| Mode | Headings |
|---|---|
| `narrow` | the simulation's original sampler: away from the entry side ±60° (no heading file) |
| `naive_360` | independent, uniform over [0°, 360°) |
| `robinson` | independent draws from the ten Robinson axis directions k·36° |
| `robinson_hilbert` | axis directions of the Robinson tiling read along a Hilbert curve, so that the walkers of one scene come from one patch of the tiling |
| `golden` | golden-angle (Fibonacci) sequence k·360°/φ² |
| `periodic` | 0°, 36°, …, 324°, repeated |
| `robinson_hilbert_jitter` | `robinson_hilbert`, every heading shifted uniformly within its 36° sector (continuous directions) |

The walkers of one simulated scene take consecutive headings from the file,
so the order of the headings also decides how the people within a scene walk
relative to each other.

```bash
LABELS=1 TARGET=300 PROJECT=/path/to/SensFloorSimulation \
  data_generation/unity/generate_table3_data.sh robinson_hilbert   # short pilot
LABELS=1 PROJECT=/path/to/SensFloorSimulation \
  data_generation/unity/generate_table3_data.sh "narrow naive_360 robinson robinson_hilbert golden"
```

Output: `data/direction/<mode>/TrainingData.txt` and `Labels.txt` (all
frames, unfiltered).

Direction estimation (`code/direction.py`, `code/train_direction.py`): for
each foot of a walker at frame t, estimate the walker's direction from the
frames t-7 .. t (2 s). Every condition is split by scene, 85 % training and
15 % test; every model is tested on the test scenes of every condition.

- conventional baseline: connected components per frame, nearest-neighbour
  linking back to earlier footfalls (within 1 m), direction from the oldest
  linked footfall to the current one
- network: dilated CNN on the 8 frames plus a mask of the queried foot,
  isotropic or with the oriented kernel bank as first layer, trained with
  the loss 1 - cos(angular error)

```bash
./run_direction.sh     # env: CONDS, ARCHS, SEEDS, EPOCHS, GPUS, PER_GPU
cat results_direction/summary.txt
```

Metrics: mean and median absolute angular error, share within 15°/30°, the
worst 10° bin of the true direction, and coverage (the baseline gives no
estimate without an earlier footfall; such queries count as 90° error).
`results_direction/per_direction_mean.csv` holds the error per 10° bin.

## Regenerating the synthetic data (optional)

The data for conditions 3 and 4 was generated with the SensFloorSimulation
Unity project (Unity 2022.3.26f1) of the IE 2026 paper, which is not part of
this repository; please contact the authors if you need it.
`data_generation/unity/generate_table3_data.sh` copies that project, patches
the copy so that each simulated pedestrian's heading is read from a
pre-generated file (`apply_unity_patch.py`), runs the simulation headless
until 25918 examples with at least one foot exist, and writes
`data/train_naive_360.txt` / `data/train_robinson.txt`:

```bash
sudo data_generation/installUnity.sh        # Fedora/RHEL; then install the editor via Unity Hub
PROJECT=/path/to/SensFloorSimulation data_generation/unity/generate_table3_data.sh both
```

The simulation runs in real time (about three hours per condition); a
watchdog restarts Unity if it stops producing output, and interrupted runs
resume.

`data_generation/unity/Table3DataGen.cs` is the only C# file in the
repository: a small Unity editor script that `apply_unity_patch.py` copies
into the project's `Assets/Editor/` folder. Unity can only run C# code, so
this script is the entry point that `generate_table3_data.sh` calls in batch
mode (`-executeMethod Table3DataGen.Run`) to open the simulation scene and
start it. The changes to the simulation itself are applied as text patches
by `apply_unity_patch.py`. None of this is needed for training and
evaluation with the data included in this repository.

`python3 data_generation/verify_robinson_axes.py` confirms that the axes of
symmetry of all triangles in a wheel-seeded Robinson tiling point in the ten
directions k·36° with equal frequency, which makes the Robinson heading
sampler equivalent to sampling a triangle of the tiling uniformly. The
tiling is built with the standard Robinson-triangle subdivision as presented
in J. Preshing, [*Penrose Tiling Explained*](https://preshing.com/20110831/penrose-tiling-explained/) (2011).

## Authorship and use of AI assistance

The network architecture, loss function, data loading, training loop,
post-processing, and the Unity simulation of walking humans were developed by
Johannes Geyer and Jan Dünnweber. The direction-sensitive kernel bank, the
experiment scripts, the headless data generation for the Robinson and uniform
360° conditions, and the verification of the Robinson heading sampler were
developed with the help of the AI coding assistant Claude Code (Anthropic),
under the direction of the authors, who designed the experiments,
reviewed the code, and checked all results reported in the paper.

## License

MIT, see `LICENSE`.
