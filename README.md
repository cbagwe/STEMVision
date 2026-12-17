# STEMVision

Predicts the crystal structure of a 2D material from one STEM image: the lattice, the elements and the position of every atom.

We, the team STEMVision, made this project for the
[Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/) (December 15-17, 2026), challenge 2.8.

**Dataset:** [microscopygpt-c2db-stem](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem) (3,155 training and 352 test
images).

**MicroscopyGPT paper:** K. Choudhary, *MicroscopyGPT: Generating Atomic-Structure Captions from Microscopy Images of 2D Materials
with Vision-Language Transformers*, J. Phys. Chem. Lett. 2025, 16, 7028-7035,
[doi:10.1021/acs.jpclett.5c01257](https://doi.org/10.1021/acs.jpclett.5c01257).

**Input:** the image and the chemical formula from the dataset's prompt.
**Output:** a, b, c, the angles, and the element and x, y, z of every atom.

## How it works

Many 2D materials share the same atomic arrangement. We look for a known structure (a *template*) that explains the image, and
correct it until it matches.

1. **Find similar materials.** A CNN turns every image into 128 numbers, so similar images can be found. The 40 most promising training
   structures are chosen by image similarity and chemistry, and the elements of the formula are put on their sites.
2. **Fit to the image.** An image of each candidate is simulated and laid over the real image in different sizes and orientations. The
   best 12 are fitted more finely.
3. **Correct x, y.** The atoms are found in the image (Gaussian blur, then 2D Gaussian fits). The lattice and the x, y positions are
   adjusted to them.
4. **Correct z.** The height cannot be seen from above. A graph network, the *height model*, has learned from the training structures how
   heights change with the elements and the lattice.
5. **Choose.** The candidate with the best score is the prediction. The score combines image match, image similarity, chemistry,
   orientation and the expected error in z.

All training images are used for training. Each one is fitted without its own structure as a template, and the score is learned by
cross-validation. The test images are only used for the final scores.

## Setup

Needs Python 3.10 or newer. An NVIDIA GPU is recommended for training.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
pytest                     # optional check, needs no data
```

Download the dataset (125 MB) into `data/hf/`:

```bash
pip install huggingface_hub
hf download knc6/microscopygpt-c2db-stem --repo-type dataset --local-dir data/hf
```

## Run

```bash
bash run.sh                          # asks for the number of GPUs, then runs all three steps
bash run.sh --gpus 4 --workers 26    # does not ask; workers = CPU processes (default: all cores)
```

On a server, keep it running after you log out:

```bash
nohup bash run.sh --gpus 4 --workers 26 > run.log 2>&1 &
tail -f run.log                      # shows the progress; Ctrl+C only stops the display
```

| Step | What it does | Time with 4 H200 GPUs and 26 CPU processes |
|---|---|---|
| `train` | trains the CNN | 2 minutes |
| `fit` | fits the candidates to all images (CPU) | 45 minutes |
| `heights` | trains the height models, chooses the candidates, writes scores and submission | 35 minutes |

Each step can also be run alone, for example `python -m stemvision --gpus 4 heights`. If a run was interrupted, continue it with
`bash run.sh --continue --gpus 4 --workers 26`: finished parts are reused. `--gpus 0` uses the CPU. Settings are in `config.yaml`.

## Optional: check with abTEM

[abTEM](https://abtem.github.io/doc/) simulates STEM images with more physics (multislice) than our own fit. This step simulates
the predicted and the true structures of 10 test images and compares both with the input image. It is not used for the predictions.

It needs its own environment, because its CUDA libraries can clash with those of PyTorch in `.venv`:

```bash
python3 -m venv .venv-abtem
source .venv-abtem/bin/activate
pip install -e ".[abtem]" "cupy-cuda12x[ctk]"    # leave out cupy without an NVIDIA GPU
python -m stemvision --gpus 4 abtem              # add --all for all test images; --gpus 0 uses the CPU (slow)
```

The results are in `outputs/abtem_check/`. A good match alone does not prove that a structure is right: some wrong structures match
the image as well as the true one, and the heights z hardly change it.

## Results

Everything is written to `outputs/`:

| File | Content |
|---|---|
| `metrics.json` | all scores; the final test scores are under `test`, `final_method` |
| `submission/` | predicted structures of the test images (`.csv.zip`) and `metadata.json` |
| `confusion_matrix.png`, `.csv` | true and predicted structure types of the test images (CNN) |
| `loss_curve.png`, `train_log.csv`, `best_epoch.json` | training of the CNN |
| `model.pt`, `height_models_*/` | trained networks |
| `fits_train.pkl`, `fits_test.pkl` | fitted candidates |

Main scores in `metrics.json`, with the challenge targets:

| Score | Meaning | Target |
|---|---|---|
| `mae_a` | mean error of the lattice length a | < 0.3 Å |
| `rmsd_xyz_mean` | mean RMSD between predicted and true atoms, with x, y and z | < 0.1 Å |
| `rmsd_xy_mean` | the same without z | |
| `correct_elements` | share of structures with the correct elements; only these have an RMSD | |

`metrics.json` also has the scores `without_height_model`, to show what the height model adds.

## Code

| File in `src/stemvision/` | Job |
|---|---|
| `cli.py` | the commands `train`, `fit` and `heights` |
| `data.py`, `structure.py` | read the dataset; crystal structures and their text format |
| `model.py`, `train.py`, `prototypes.py` | the CNN, its training, and the structure types |
| `templates.py`, `elements.py` | choose templates; chemical similarity of elements |
| `simulate.py`, `peaks.py`, `fit.py` | simulate STEM images, find atoms, fit the candidates |
| `heights.py` | the height model |
| `final.py` | train the height models, choose the candidates, score |
| `metrics.py`, `report.py`, `submit.py` | scores, plots, submission file |
| `abtem_check.py` | optional check with abTEM |
