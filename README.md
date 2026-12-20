# MOSAIC

**Modality-Matched Mixture of Experts for Intrusion Detection in Automotive Ethernet Networks**

Kirankumar Raveendiran and Sudeep Pasricha · Colorado State University

MOSAIC combines a graph-topology expert (GUARD), a sequence-continuity expert (SCOPE) and a supervised per-sequence router (MAMoE). This repository provides preprocessing, fitted model weights, split manifests, calibration settings and evaluation code for the combined Automotive Ethernet Intrusion Detection (AEID) workload and a separate CAN adaptation.

| Task | Entry point | Data needed |
| --- | --- | --- |
| Verify file integrity, model dimensions and block separation | [verify.py](verify.py) | Included files only |
| Build window features, graphs and sequences | [preprocess.py](preprocess.py) | Original recordings |
| Check the fitted AEID thresholds, router and cascade | [calibrate.py](calibrate.py) | Local training and calibration inputs |
| Run the detector and save decisions and scores | [infer.py](infer.py) | Local test inputs |
| Recompute detection metrics | [evaluate.py](evaluate.py) | Predictions from a full run |

## 1. Install and verify

Clone the repository and enter its root directory.

```sh
git clone https://github.com/Kirankumar1597/MOSAIC.git
cd MOSAIC
```

Create a Python 3.10 virtual environment. On Windows PowerShell use

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS use

```sh
python3.10 -m venv .venv
source .venv/bin/activate
```

Run these CPU checks without downloading the datasets.

```sh
python -m pip install -r requirements.txt
python -m pip check
python verify.py
python -m unittest discover -s tests -v
```

The checks cover 19 split protocols, including the 16 source-only transfer manifests. They verify identities, role boundaries and fitted parameter counts. To run preprocessing and inference, install the additional dependencies.

```sh
python -m pip install -r requirements-inference.txt
```

The reference workstation used Python 3.10.18, PyTorch 2.5.1 with CUDA 12.1 and PyTorch Geometric 2.7.0. Install a PyTorch build compatible with your hardware. The code uses CUDA when available. Differences in numerical libraries and hardware may affect scores.

## 2. Obtain the datasets

Download the recordings from the original providers under their respective terms. The repository excludes all original traffic. Please cite the corresponding studies when using these datasets.

| Dataset | Local directory | Required files |
| --- | --- | --- |
| [TOW-IDS](https://ocslab.hksecurity.net/Datasets/tow-ids-automotive-ethernet-intrusion-dataset) | `../data/tow` | Training and test PCAPs, `y_train.csv` and `y_test.csv` |
| [AVTP replay](https://ocslab.hksecurity.net/Datasets/automotive-ethernet-intrusion-dataset) | `../data/avtp` | Eight indoor and driving PCAPs, including original and injected captures |
| [HCRL Car-Hacking](https://ocslab.hksecurity.net/Datasets/car-hacking-dataset) | `../data/car` | Normal run and the DoS, Fuzzy, Gear and RPM recordings |

See [Ethernet input filenames and hashes](config/ethernet_files.json) and [CAN input filenames, hashes and time boundaries](config/car.json). Keep raw data and generated files outside the repository. The preprocessing script requires a new output directory. It creates local packet extracts and serialized graph data. Only load caches you produced yourself from trusted recordings.

## 3. Run AEID

The primary run uses the driving calibration allocation, neural seed 42 and calibration draw 42. The optional calibration check recomputes scores from the fitted experts and checks the learned rule against the stored configuration. It does not overwrite the weights.

```sh
python preprocess.py --tow ../data/tow --avtp ../data/avtp --out ../cache-aeid
python calibrate.py ../cache-aeid
python infer.py ../cache-aeid --policy both --output ../aeid-predictions.csv
python evaluate.py ../aeid-predictions.csv
```

Choose `--policy hard` or `--policy cascade` for one execution path. The default `both` shares computation when comparing decisions. It is intended for offline accuracy evaluation. Each output includes the sequence identity, ground truth, continuous margin and a flag indicating whether GUARD supplied the score. A positive margin raises an alert.

For the alternative allocation, run

```sh
python preprocess.py --tow ../data/tow --avtp ../data/avtp --allocation indoors_cal --out ../cache-indoor
python calibrate.py ../cache-indoor --allocation indoors_cal
python infer.py ../cache-indoor --allocation indoors_cal --output ../indoor-predictions.csv
python evaluate.py ../indoor-predictions.csv --allocation indoors_cal
```

Both allocations use the same test identities. Set `--seed` and `--draw` independently from 42 to 46 for the other fitted configurations. Use a new prediction filename for each run.

## 4. Run the CAN adaptation

The CAN implementation has its own features, weights and thresholds. It uses hard selection and a 20-label router fit. Both uniform and stratified calibration draws are available.

```sh
python preprocess.py --car ../data/car --out ../cache-can
python infer.py ../cache-can --allocation car --sampling stratified --draw 42 --output ../car-predictions.csv
python evaluate.py ../car-predictions.csv --allocation car
python infer.py ../cache-can --allocation car --sampling uniform --draw 43
```

For a quick diagnostic add `--limit 8` to an inference command. A partial run can contain only one class. The evaluation script requires the full ordered test set.

## Reference results and scope

| Configuration | Test sequences | FP | FN | F1 |
| --- | ---: | ---: | ---: | ---: |
| AEID hard selection, primary seed and draw | 4,663 | 0 | 8 | 0.9983 |
| AEID cascade, primary seed and draw | 4,663 | 0 | 8 | 0.9983 |
| CAN stratified, draws 42–46 individually | 6,953 | 0 | 0 | 1.0000 |
| CAN uniform, draw 42 | 6,953 | 0 | 0 | 1.0000 |
| CAN uniform, draws 43–46 individually | 6,953 | 320 | 0 | 0.9764 |

These values describe the evaluated recordings and fitted configurations. The CAN result depends on calibration coverage. The Ethernet evaluation uses known replay templates and overlapping contexts within each partition. See [the evaluation protocol](PROTOCOL.md) for the split definitions and interpretation.

This release covers MOSAIC evaluation with fitted models. It excludes raw data, archived prediction and timing traces, baseline implementations, training from scratch and manuscript-generation tools. Transfer manifests document the exploratory splits. Reproducing the transfer fits requires separate source-only training.

## References

Use [CITATION.cff](CITATION.cff) to cite the software and include the Git commit used. The following works describe the datasets and model components used in this implementation.

1. M. L. Han, B. I. Kwak, and H. K. Kim. “TOW-IDS: Intrusion Detection System Based on Three Overlapped Wavelets for Automotive Ethernet.” IEEE Transactions on Information Forensics and Security, vol. 18, pp. 411–422, 2023.
2. S. Jeong, B. Jeon, B. Chung, and H. K. Kim. “Convolutional neural network-based intrusion detection system for AVTP streams in automotive Ethernet-based networks.” Vehicular Communications, vol. 29, article 100338, 2021.
3. E. Seo, H. M. Song, and H. K. Kim. “GIDS: GAN Based Intrusion Detection System for In-Vehicle Network.” Privacy, Security and Trust, 2018. See the [HCRL Car-Hacking dataset](https://ocslab.hksecurity.net/Datasets/car-hacking-dataset).
4. T. N. Kipf and M. Welling. [Variational Graph Auto-Encoders](https://arxiv.org/abs/1611.07308), 2016.
5. T. N. Kipf and M. Welling. [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907), ICLR, 2017.
6. A. Orvieto et al. [Resurrecting Recurrent Neural Networks for Long Sequences](https://proceedings.mlr.press/v202/orvieto23a.html), ICML, 2023.
