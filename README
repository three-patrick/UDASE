# Two-Stage Unsupervised Domain Adaptation for Speech Enhancement via Foundation Model-Driven Data Augmentation and Noise-Invariant Consistency Training

This repository provides the implementation for unsupervised domain adaptation of speech enhancement models on the CHiME-5 domain.

The repository supports:

* CHiME-5 / CHiME-7 Task 2 data preparation
* Metis-based data enhancement
* SCP generation
* ReMixIT training
* Two-stage training with NICT
* Checkpoint averaging
* Speech enhancement inference
* Evaluation on CHiME-5 and Reverberant LibriCHiME-5

---

## 1. Environment

Create the required Python environment and install the dependencies.

```bash
conda create -n udase python=3.10
conda activate udase

pip install -r requirements.txt
```

Check the environment:

```bash
python --version
pip list
```

---

## 2. Dataset Preparation

The datasets used in this project are provided by the official CHiME-7 Task 2 UDASE data release.

Please download the required datasets from the official CHiME-7 Task 2 data page:

**CHiME-7 Task 2 Data**

The required datasets are:

* CHiME-5
* Reverberant LibriCHiME-5

For this project, `CHiME-5 dev/1` is used as the unlabeled target-domain training data.

The official CHiME-7 Task 2 page reports 5,719 utterances for CHiME-5 `dev/1`.

After downloading and extracting the datasets, organize them according to the paths expected by the data-processing scripts.

For example:

```text
data/
├── chime5/
│   └── ...
└── reverberant_libri_chime5/
    └── ...
```

The exact paths can be changed in the corresponding SCP/configuration files.

---

## 3. Metis Setup

Metis is used to enhance the CHiME-5 training data before training.

The Metis model and implementation are provided by Amphion.

### 3.1 Download Amphion

Clone the official Amphion repository:

```bash
git clone https://github.com/open-mmlab/Amphion.git
cd Amphion
```

Follow the Metis environment installation instructions provided by Amphion.

Then enter the Metis directory:

```bash
cd Amphion/models/tts/metis
```

The Metis repository provides both the base model and the speech enhancement model.

---

### 3.2 Download Metis Model Files

Download the required model files from the official Metis model repository:

```text
amphion/Metis
```

The required files are located under:

```text
Metis_base/
Metis_se/
```

Download the corresponding files required by `metis_infer_se.py` and place them in the locations expected by the Amphion Metis configuration.

The official model repository provides:

* Metis-Base
* Metis-SE

including the speech enhancement checkpoints.

---

### 3.3 Test Metis-SE

Enter the Metis directory:

```bash
cd Amphion/models/tts/metis
```

Prepare one WAV file for testing.

Then run:

```bash
python metis_infer_se.py
```

Before running the script, make sure that:

* the Metis model files have been downloaded;
* the paths in the configuration are correct;
* the input WAV file is specified correctly;
* the output directory exists.

A successful test confirms that the Metis speech enhancement environment is correctly configured.

---

## 4. Enhance CHiME-5 `dev/1`

After Metis-SE is configured, use it to process the CHiME-5 `dev/1` data.

The target training data used in this project is:

```text
CHiME-5 dev/1
```

First prepare the list of input WAV files.

For example:

```bash
find /path/to/chime5/dev/1 -type f -name "*.wav" > chime_dev1.list
```

Then use the Metis SE inference script to enhance the corresponding WAV files.

The exact input/output paths should be configured according to the `metis_infer_se.py` configuration.

The enhanced data should be stored separately from the original CHiME-5 data, for example:

```text
data/
├── chime5/
│   └── dev/1/
└── chime5_metis/
    └── dev/1/
```

---

## 5. Generate SCP Files

After preparing the original and enhanced data, generate the SCP files required by the training and inference scripts.

For example:

```bash
find /path/to/data -type f -name "*.wav" | sort > data.scp
```

Prepare separate SCP files for the required datasets, for example:

```text
scp/
├── chime_train.scp
├── chime_eval.scp
├── reverb_dev.scp
└── reverb_eval.scp
```

The SCP paths used by the training and inference scripts should point to the corresponding WAV files.

---

## 6. Configure the Experiment

Before training, modify the dataset and experiment paths in the corresponding scripts.

The main scripts are:

```text
remixit.py
enh_tworemix.py
inference.py
average_checkpoints.py
```

The provided shell scripts are:

```text
run_remixit.sh
run_twostage_remixit_with_nict.sh
```

Replace the placeholder SCP paths such as:

```bash
xxx.scp
```

with the SCP files prepared above.

For example:

```bash
--train /path/to/scp/chime_train.scp
```

For inference, replace:

```bash
--scp xxx
```

with the desired evaluation SCP.

---

## 7. Training

### 7.1 ReMixIT Training

Run:

```bash
bash run_remixit.sh
```

The script runs:

```bash
python remixit.py \
    --checkpoint_storage_path ${SAVE_DIR} \
    --cuda_available_devices 1 \
    --train xxx.scp
```

The training log is saved as:

```text
${SAVE_DIR}/train.log
```

The training script also supports passing additional arguments:

```bash
bash run_remixit.sh --exp_dir /path/to/experiment
```

The exact command used by the provided script is defined in `run_remixit.sh`.

---

### 7.2 Two-Stage Training

To run the two-stage experiment:

```bash
bash run_twostage_remixit_with_nict.sh --two_stage
```

The script first runs the ReMixIT training:

```bash
python remixit.py \
    --checkpoint_storage_path "${SAVE_DIR}" \
    --cuda_available_devices 0 \
    --n_epochs 100
```

and then runs the second training procedure:

```bash
python enh_tworemix.py \
    --checkpoint_storage_path "${STAGE2_DIR}" \
    --cuda_available_devices 0 \
    --train "xxx" \
    --warmup_checkpoint "${AVG_CKPT}" \
    -lr 5e-4 \
    --n_epochs 80
```

These commands are already included in:

```text
run_twostage_remixit_with_nict.sh
```

---

## 8. Checkpoint Averaging

The training scripts automatically extract the top checkpoints from the training log and average them.

For manual checkpoint averaging:

```bash
python average_checkpoints.py \
    --checkpoints CHECKPOINT_1 CHECKPOINT_2 CHECKPOINT_3 \
    --output avg_top3.pt
```

For the standard ReMixIT experiment, the output is:

```text
avg_top3.pt
```

The provided training script automatically obtains the top three checkpoints from `train.log` and calls `average_checkpoints.py`.

For the two-stage experiment, the second-stage checkpoints are averaged in the same way.

---

## 9. Inference

After obtaining the averaged checkpoint, run:

```bash
python inference.py \
    --scp /path/to/test.scp \
    --checkpoint /path/to/avg_top3.pt \
    --output_dir /path/to/output \
    --compute_output
```

For example, the provided script runs inference on CHiME-5 using:

```bash
python inference.py \
    --scp xxx \
    --checkpoint ${AVG_CKPT} \
    --output_dir ${RESULT_DIR}/chime \
    --compute_output
```

and on Reverberant LibriCHiME-5 using:

```bash
python inference.py \
    --scp xxx \
    --checkpoint ${AVG_CKPT} \
    --output_dir ${RESULT_DIR}/reverb \
    --compute_output
```

For the two-stage experiment, replace `${AVG_CKPT}` with the final second-stage averaged checkpoint when `--two_stage` is enabled.

---

## 10. Evaluation

The generated enhanced WAV files can be evaluated on:

* CHiME-5
* Reverberant LibriCHiME-5

The official CHiME-7 Task 2 evaluation uses DNS-MOS for the single-speaker CHiME-5 `eval/1` subset and SI-SDR for Reverberant LibriCHiME-5.

Please refer to the official CHiME-7 Task 2 evaluation tools and instructions for the exact evaluation procedure.

---

## 11. Main Commands

### Metis

```bash
cd Amphion/models/tts/metis

python metis_infer_se.py
```

### Generate SCP

```bash
find /path/to/data -type f -name "*.wav" | sort > data.scp
```

### ReMixIT

```bash
bash run_remixit.sh
```

### Two-stage training

```bash
bash run_twostage_remixit_with_nict.sh --two_stage
```

### Manual checkpoint averaging

```bash
python average_checkpoints.py \
    --checkpoints ckpt1.pt ckpt2.pt ckpt3.pt \
    --output avg_top3.pt
```

### Inference

```bash
python inference.py \
    --scp /path/to/test.scp \
    --checkpoint /path/to/avg_top3.pt \
    --output_dir /path/to/output \
    --compute_output
```


