# Arabic Handwritten Character Recognition (AHCD)

This is our project for the deep learning course (ICS 471). The goal is to classify images of handwritten Arabic letters into the correct letter class.

Team: Abdulaziz Alguraini, Bader Alqahatani

## The problem

We're using the Arabic Handwritten Characters Dataset (AHCD). Given a 32x32 grayscale image of a single handwritten Arabic letter, the model should predict which of the 28 letters it is. This is a multi-class image classification problem.

We picked this because Arabic handwriting recognition is less developed than English/Latin handwriting recognition, and it could be useful for things like digitizing handwritten Arabic documents and forms.

## Dataset

AHCD has 16,800 images total, written by 60 people. It comes with an official split of 13,440 training images and 3,360 test images, 480 and 120 per letter respectively, so the classes are perfectly balanced. Each image is 32x32 pixels, grayscale, and the data is provided as CSV files where each row is a flattened image.

- Download it here: https://www.kaggle.com/mloey1/ahcd1 (you need a free Kaggle account)
- License: [check the Kaggle page sidebar and put it here]
- Source: El-Sawy, A., Loey, M., & El-Bakry, H. (2017). Arabic Handwritten Characters Recognition using Convolutional Neural Network. WSEAS Transactions on Computer Research, 5.

The dataset itself isn't included in this repo, you have to download it separately (see below).

## How to run this

1. Download and unzip the dataset from the Kaggle link above.
2. Put the CSV files in a `data/` folder in the project root.
3. Install the requirements:
   ```
   python -m pip install -r requirements.txt
   ```
4. Run the notebook:
   ```
   python -m notebook ahcd_exploration.ipynb
   ```
   and run all cells.

Milestone 3 needs a GPU (it trains VGG19, ResNet18 and MobileNetV2). We ran `milestone3_cnn.ipynb` on Google Colab: upload the notebook, switch the runtime to a T4 GPU, create a `data` folder with the four CSV files, and use Runtime → Run all. It takes about 30–45 minutes.

Milestone 4 (`milestone4_transformer.ipynb`) also needs a GPU and runs the same way on Colab. It trains 7 Vision Transformers and retrains the three baselines, which takes about 20–30 minutes on a T4.

## What's in this repo

- `ahcd_exploration.ipynb` — loads the data, checks it, makes the plots, and creates the train/val split
- `milestone2_mlp.ipynb` — Milestone 2: PyTorch data pipeline, shallow (2 hidden layers) and deep (5 hidden layers) MLPs, loss/optimizer/learning rate comparisons
- `milestone3_cnn.ipynb` — Milestone 3: CNN from scratch (augmentation, tuning, early stopping) and transfer learning with VGG19, ResNet18 and MobileNetV2, plus SVM / random forest / logistic regression on the pretrained features. We ran it on Google Colab with a GPU
- `milestone4_transformer.ipynb` — Milestone 4: Vision Transformer built from PyTorch modules (4 × 4 patches, CLS token, learned positional embedding), a one-factor-at-a-time study of encoder blocks, `d_model` and attention heads, and a test-set comparison with the MLP, CNN and ResNet18 on the same GPU
- `logs/` — per-epoch training logs (CSV) from Milestones 3 and 4 (Milestone 4 logs start with `m4_`)
- `checkpoints/` — the selected CNN (`cnn_best.pt`), the final ViT (`vit_best.pt`) and their configuration files. The pretrained checkpoints are too big for GitHub (VGG19 is over 500 MB), so they are not included
- `data/` — where the dataset CSVs go (not included, you download it yourself)
- `figures/` — the plots the notebook generates
- `splits/` — the train/validation split indices, so it's reproducible
- `results/` — a summary of the dataset stats, and the Milestone 4 result tables (`m4_config_study.csv`, `m4_comparison.csv`)

## Split and metric

We're keeping the official test set (3,360 images) untouched until final evaluation. From the official training set, we split off 15% for validation (stratified by class, random seed 42), leaving 85% for actual training. That's 11,424 train / 2,016 validation / 3,360 test.

From Milestone 2 on we use an 80/20 train/validation split instead, since the milestone asks for it. That's 10,752 train / 2,688 validation / 3,360 test.

For the evaluation metric we're using accuracy, since the classes are perfectly balanced.

## Results

All numbers are on the official AHCD test set (3,360 images).

| Milestone | Model | Test accuracy |
|---|---|---|
| 2 | Shallow MLP (2 hidden layers) | 0.7914 |
| 2 | Deep MLP (5 hidden layers) | 0.7345 |
| 3 | CNN from scratch (6 conv layers, early stopping) | **0.9845** |
| 3 | ResNet18, last 3 layers fine-tuned | 0.9357 |
| 3 | SVM on ResNet18 features | 0.9482 |
| 4 | Vision Transformer from scratch (4 blocks, d_model 128, 2 heads) | 0.9051 |

In Milestone 4 we retrained the MLP, CNN and ResNet18 on the same GPU as the ViT so we could compare training and inference time too:

| Model | Parameters | Test accuracy | Test macro F1 | Train time / epoch | Inference |
|---|---|---|---|---|---|
| Shallow MLP | 663K | 0.7935 | 0.7927 | 0.41 s | 0.001 ms / image |
| CNN from scratch | 819K | **0.9848** | **0.9848** | 1.53 s | 0.036 ms / image |
| ResNet18, last 3 layers | 11.19M (4.74M trainable) | 0.9318 | 0.9311 | 1.40 s | 0.118 ms / image |
| ViT B4-D128-H2 | 544K | 0.9051 | 0.9050 | 2.38 s | 0.050 ms / image |

The CNN trained from scratch is still our best model. The ViT beats the MLP but is less accurate than the CNN and also slower to train and run, mostly because it confuses letters that only differ by their dots (like teh and theh). The full analysis is in `milestone4_transformer.ipynb`.
