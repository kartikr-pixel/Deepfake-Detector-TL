# Deepfake Detector

A Streamlit web app that checks photos and short videos for AI-manipulated faces.
It detects faces, crops them, and classifies each one as Real or Fake using a pretrained model.

> **Status: college project.** The pretrained model is not reliable on every type of fake.
> See [Results](#results) and [Limitations](#limitations) before trusting any verdict.

## How it works

1. **Face detection:** OpenCV's YuNet detector finds faces in the image or video frame.
2. **Cropping:** each face is cropped with a 20% margin to keep the hairline and jaw.
3. **Classification:** the crop is classified by the pretrained model
   [`prithivMLmods/Deep-Fake-Detector-v2-Model`](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model).
4. **Videos:** 16 frames are sampled evenly, the largest face in each is classified, and the
   fake probabilities are averaged. A mean between 40% and 60% is reported as **Inconclusive**.

## Project structure

```text
app.py                  Streamlit app (Image and Video tabs)
src/face_detection.py   YuNet face detection and box drawing
src/preprocessing.py    Face cropping and resizing helpers
src/prediction.py       Model loading and Real/Fake classification
src/video.py            Frame sampling and video-level analysis
scripts/                Evaluation scripts (images, videos, threshold tuning, AUC)
results/                Saved per-image and per-video predictions (CSV)
models/                 YuNet face detector (.onnx, about 227 KB)
```

## Installation

Requires Python 3.14 (developed and tested on Windows). On Windows, PyTorch also needs the
[Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe).

```powershell
git clone https://github.com/kartikr-pixel/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The first run downloads the classifier (about 340 MB) from Hugging Face and caches it.

## Usage

```powershell
streamlit run app.py
```

Open http://localhost:8501, then upload a JPG/PNG in the **Image** tab or an MP4/MOV/AVI in the
**Video** tab.

## Results

Evaluated with the scripts in `scripts/`; raw predictions are in `results/`.

### Images

Dataset: [`djramirezp/face-classification-dataset`](https://huggingface.co/datasets/djramirezp/face-classification-dataset),
test split (1,126 images). 262 images (23%) were skipped because no face was detected,
so the numbers below cover 864 images.

| Metric | Value |
|---|---|
| Accuracy | 73.4% |
| Fakes caught (recall) | 94.8% |
| Real faces correctly cleared | 54.5% |
| Precision (when it says Fake) | 64.8% |

Confusion matrix (threshold 0.5):

| | Predicted Real | Predicted Fake |
|---|---|---|
| **True Real** | 250 | 209 |
| **True Fake** | 21 | 384 |

Raising the decision threshold (tuned on the validation split) changed accuracy by less than
half a point, so the default of 0.5 is kept.

### Model comparison (validation split, 428 images with a detected face)

| Model | Accuracy |
|---|---|
| `prithivMLmods/Deep-Fake-Detector-v2-Model` (used) | 75.2% |
| `king1oo1/deepfake-model` | 50.5% |
| `dima806/deepfake_vs_real_image_detection` | 29.4% |

### Videos

Dataset: FaceForensics++ (c23), test split. 50 original and 50 Deepfakes videos,
16 frames each.

| Metric | Value |
|---|---|
| AUC (real vs fake score) | 0.567 |
| Mean fake score, real videos | 0.440 |
| Mean fake score, Deepfakes videos | 0.481 |
| Accuracy, inconclusive counted as wrong | 40.0% |
| Accuracy on the 68 decided videos | 58.8% |

An AUC of 0.5 means no better than guessing, so on this kind of fake the model is
close to chance.

## Limitations

- **Poor generalization.** The model did well on a still-image set of synthetic faces but is
  near chance on FaceForensics++ face-swap videos. Results depend heavily on the type of fake.
- **Many false alarms on real faces.** About 45% of real faces in the image test were
  flagged as Fake. Do not treat a "Fake" verdict as proof.
- **Missed faces.** 23% of test images had no face detected, and those get no verdict.
- **Dataset quirks.** The image dataset does not say which generators made the fakes, and its
  real and fake images differ in style, so scores may partly reflect photo style.
- **Small video sample.** 100 videos is enough to show the trend, not a precise accuracy.
- **Video scoring is simple.** Averaging per-frame scores can hide strongly fake frames, and
  only the largest face per frame is used.
- **Not a forensic tool.** Do not use it for legal, journalistic, or safety-critical decisions.

## Data and licensing

Datasets are downloaded into `data/`, which is excluded from Git. FaceForensics++ is licensed
for non-commercial research and education only, and its videos must not be redistributed.
Check each dataset and model card for its own terms.

## Credits

Original repository: https://github.com/priyanshi-717/Deepfake-Detector-TL
See [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) for setup instructions, results and limitations.
Live demo: https://deepfake-detector-tl-slydceqml5w8ijzbuycgrk.streamlit.app/
