# Traffic Sign Recognition and Defence against Adversarial Attacks

Code for my MSc dissertation. The project builds an accurate traffic sign
recognition (TSR) system on the GTSRB dataset and evaluates its robustness
against a black-box attack and a white-box attack, both before and after
defences.

A fine-tuned **ResNet-18** is trained as the baseline, then attacked in two ways:

- **Black-box (SimBA):** the Simple Black-box Attack adds imperceptible
  perturbations using only the model's output probabilities. Defended with
  noise injection and PGD-L2 adversarial training.
- **White-box (adversarial patch):** a patch is trained under
  \Expectation-over-Transformation (EOT)\ so it stays effective under changes
  of position, scale, rotation and lighting. Defended with patch adversarial
  training.

Each defence is also tested under adaptive attacks, and the whole pipeline is
repeated on a CNN trained from scratch to check the effects are not specific
to one model.

## Files

| File | Description |
|------|-------------|
| `main.ipynb` | Main notebook: runs the full pipeline and generates all figures and tables |
| `Common.py` | GTSRB dataset/loader, image preprocessing, caching helpers |
| `Models.py` | ResNet-18 builder, training loop, and a CNN (`TSRCNN`) |
| `SimBA_attack.py` | SimBA black-box attack (pixel / DCT / expanding-frequency variants) |
| `Noise_injection.py` | Noise-injection defence and EOT evaluation |
| `PGD_defense.py` | PGD-L2 adversarial training |
| `Patch_attack.py` | Adversarial patch attack |
| `Patch_defense.py` | Patch adversarial training |
| `Viz.py` | Visualisation |

## Requirements

- Python 3.8+
- PyTorch, torchvision
- numpy, pandas, matplotlib
- Jupyter

```bash
pip install torch torchvision numpy pandas matplotlib jupyter
```

## Dataset

Download the **German Traffic Sign Recognition Benchmark (GTSRB)** and place it
in a `./GTSRB` folder (with `Train.csv` and `Test.csv`):

https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign

## Usage

Open and run `main.ipynb` from top to bottom. A CUDA GPU is recommended;
trained weights and intermediate results are cached under `weights/` and
`Cache/` so later runs are faster.
