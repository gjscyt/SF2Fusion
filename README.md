# SF2Fusion

Code for **SF2Fusion**, a multi-modality image fusion method for infrared-visible image fusion and medical image fusion.

## Usage

### Network Architecture

SF2Fusion is implemented in `net.py`.

### Training

**1. Virtual Environment**

```bash
# create virtual environment
conda create -n sf2fusion python=3.8.10
conda activate sf2fusion

# install PyTorch according to your CUDA version
# install SF2Fusion requirements
pip install -r requirements.txt
```

**2. Data Preparation**

Download the MSRS dataset from [this link](https://github.com/Linfeng-Tang/MSRS) and place it in the folder `./MSRS_train/`.

The expected training data structure is:

```text
MSRS_train/
  ir/
  vi/
```

**3. Pre-Processing**

Run:

```bash
python dataprocessing.py
```

The processed training dataset will be saved as:

```text
./data/MSRS_train_imgsize_128_stride_200.h5
```

**4. SF2Fusion Training**

Run:

```bash
python train.py
```

The trained checkpoints will be saved in:

```text
./checkpoint/
```

### Testing

**1. Weight File**

The weight file is:

```text
./checkpoints/best.pth
```

**2. Test Datasets**

The test datasets are stored in:

```text
./test_img/TNO
./test_img/RoadScene
./test_img/MRI_CT
./test_img/MRI_PET
./test_img/MRI_SPECT
```

The MSRS dataset can be downloaded from [this link](https://github.com/Linfeng-Tang/MSRS).

**3. Infrared-Visible Image Fusion**

Run:

```bash
python test_VIF.py
```

The fused images will be saved in:

```text
./test_result/
```

**4. Medical Image Fusion**

Run:

```bash
python test_MIF.py
```

The fused images will be saved in:

```text
./test_result/
```
