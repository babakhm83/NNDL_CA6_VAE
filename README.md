# EndoVAE: Variational Autoencoders for Endoscopic Image Generation and Anomaly Assessment

An implementation of a convolutional Variational Autoencoder for endoscopic (colonoscopy) images, trained exclusively on normal tissue images and evaluated on its ability to generate realistic samples, reconstruct normal versus anomalous (polyp) images, and produce reconstructions that a downstream classifier can distinguish from the originals.

**Institution:** University of Tehran, School of Electrical and Computer Engineering
**Course:** Neural Networks and Deep Learning
**Author:** Babak Hosseini Mohtasham
**Full report:** [`CA6_Q2_report.pdf`](./CA6_Q2_report.pdf)
**Assignment specification:** [`HW6.pdf`](./HW6.pdf)
**Reference paper:** [`HW6_ENDOVAE.pdf`](./HW6_ENDOVAE.pdf) *(EndoVAE: Generating Endoscopic Images with a Variational Autoencoder, Diamantis et al., IVMSP 2022)*

---

## Overview

Endoscopic image datasets are naturally imbalanced — normal tissue images vastly outnumber pathological ones such as polyps — which makes standard supervised classification data-hungry and prone to overfitting on the minority class. This project instead trains a VAE only on normal endoscopic images, following the EndoVAE approach, and studies what the model's generative and reconstruction behavior reveals about the normal/anomalous distinction, without ever training on labeled polyp images.

**Objectives:**

1. Prepare and preprocess the Kvasir endoscopic image dataset, separating normal tissue images from polyp images.
2. Implement a convolutional VAE (encoder, reparameterization, decoder) and train it exclusively on normal images, comparing two reconstruction loss formulations (MSE and binary cross-entropy).
3. Qualitatively evaluate the trained VAEs by sampling from the latent prior and by reconstructing both normal and polyp images.
4. Quantitatively evaluate reconstruction fidelity on polyp (out-of-distribution) images using PSNR and SSIM, to test whether the VAE — trained only on normal data — reconstructs anomalies noticeably worse than it reconstructs normal images.
5. Train a downstream ResNet18-based classifier to distinguish real polyp images from the VAE's own reconstructions of those images, as a further probe of reconstruction realism.

## Methodology

| Component | Description |
|---|---|
| **Dataset** | Kvasir endoscopic image dataset, split into a "normal" class (combining `normal-z-line`, `normal-pylorus`, `normal-cecum`) and a "polyps" class; normal images are augmented via horizontal/vertical flips and random-scale center cropping, expanding the 500-image base normal set to 1,500 training images |
| **Encoder** | A convolutional stack (progressively downsampling via strided convolutions) mapping each 96×96 RGB image to the mean and log-variance of a 6-dimensional latent Gaussian |
| **Decoder** | A mirrored convolutional/transposed-convolutional stack mapping a sampled latent vector back to a 96×96 RGB image |
| **Training** | Two VAEs trained for 3,000 epochs each on normal images only — one with a pixel-wise MSE reconstruction loss, one with a BCE reconstruction loss — each combined with the standard KL-divergence term against the latent Gaussian prior |
| **Anomaly probe classifier** | A ResNet18 (ImageNet-pretrained, backbone frozen, custom classification head) trained to distinguish real polyp images from their VAE-reconstructed counterparts, as a learned measure of how distinguishable the VAE's reconstructions are from real (out-of-distribution) images |

## Repository Structure

| File | Description |
|---|---|
| [`NNDL_CA6_2.ipynb`](./NNDL_CA6_2.ipynb) | Complete implementation: dataset preparation, VAE architecture and training (MSE and BCE variants), qualitative and quantitative evaluation, and the real-vs-reconstruction probe classifier. All cells were executed and outputs preserved. |
| [`CA6_Q2_report.pdf`](./CA6_Q2_report.pdf) | Written report: methodology, results, and discussion |
| [`HW6.pdf`](./HW6.pdf) | Original assignment specification |
| [`HW6_ENDOVAE.pdf`](./HW6_ENDOVAE.pdf) | Reference paper: *EndoVAE: Generating Endoscopic Images with a Variational Autoencoder* (Diamantis, Iakovidis, et al., IVMSP 2022) |

### Notebook outline

1. Prepare the dataset — load the Kvasir dataset, separate normal/polyp classes, preprocess and augment normal images
2. Create the model — convolutional encoder, decoder, and the full VAE with reparameterization
3. Train two VAE variants (MSE reconstruction loss and BCE reconstruction loss) on normal images only
4. Qualitative evaluation — latent-prior samples, and side-by-side reconstructions of normal and polyp images
5. Quantitative evaluation — PSNR and SSIM of polyp-image reconstructions, for both loss variants
6. Train and evaluate a classifier distinguishing real polyp images from their VAE reconstructions

## Key Results

**Both VAE variants converged over 3,000 training epochs**, with the MSE-loss model reaching a final average reconstruction loss of 6,830 (KL loss 2,778) and the BCE-loss model reaching a far larger nominal reconstruction loss of ~1,896,300 (KL loss 3,308) — a scale difference expected from the two loss functions' different formulations rather than a meaningful measure of relative reconstruction quality on its own.

**Reconstruction fidelity on out-of-distribution (polyp) images is modest, as expected for a VAE trained only on normal data:**

| Model | PSNR (mean ± std) | SSIM (mean ± std) |
|---|---|---|
| MSE-trained VAE | 16.95 ± 2.29 | 0.470 ± 0.085 |
| BCE-trained VAE | 16.58 ± 2.28 | 0.447 ± 0.094 |

Both models reconstruct polyp images with relatively low structural similarity (SSIM well below 1), consistent with the intended behavior: a VAE trained exclusively on normal tissue should struggle to faithfully reconstruct structures — such as polyps — it never saw during training, since its latent space was shaped entirely by the normal-image distribution.

**A simple classifier can distinguish real polyp images from their VAE reconstructions almost perfectly**, reaching 99.5% accuracy and a perfect AUC of 1.000 for the MSE-trained VAE, and 100% accuracy with AUC 1.000 for the BCE-trained VAE. This confirms, from a second and independent angle, that neither VAE reconstructs anomalous images convincingly enough to be mistaken for the real thing — the reconstructions are visually and statistically distinguishable, reinforcing the PSNR/SSIM findings.

**Qualitative inspection supports the same conclusion**: both VAEs generate plausible normal-tissue-style textures when sampling from the latent prior, and reconstruct normal images reasonably faithfully, but visibly blur or distort the distinguishing structure of polyp images — the kind of reconstruction gap that underlies VAE-based anomaly detection approaches like EndoVAE.

## Reproducing the Results

The notebook was developed to run against the Kvasir dataset, either via Kaggle (`kaggle datasets download -d meetnagadia/kvasir-dataset`) or an equivalent local copy.

1. Open [`NNDL_CA6_2.ipynb`](./NNDL_CA6_2.ipynb) in Google Colab, Kaggle, or Jupyter.
2. Install dependencies noted in the notebook (`torchinfo`, `torchmetrics`, `kaggle`).
3. Configure Kaggle API credentials if downloading the dataset directly, or point the notebook at a local copy of the Kvasir dataset directory structure.
4. A GPU runtime is strongly recommended — the notebook trains two VAEs for 3,000 epochs each, plus two downstream classifiers.
5. All outputs (training curves, sampled and reconstructed images, PSNR/SSIM tables, and classifier evaluation) are already preserved in the notebook and can be reviewed directly on GitHub without re-execution.

## Notes on Scope

- The VAEs are trained exclusively on normal images; polyp images are used only for evaluation, never for training, preserving the anomaly-detection framing central to the EndoVAE approach.
- The real-vs-reconstruction probe classifier is trained on a relatively small, balanced sample (200 real + 200 reconstructed images per VAE variant for training, 100 for testing) drawn from a single random batch of polyp images, so its near-perfect accuracy should be read as a targeted diagnostic on this dataset rather than a general-purpose forgery-detection benchmark.
- Data augmentation (flips and random-scale cropping) is applied only to the normal-image training set, expanding it from 500 to 1,500 images; the polyp set is used unaugmented for evaluation.
