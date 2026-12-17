# Deepfake Detector: Proposed Methodology

**Name:** Rishi Maddheshiya | **Enrollment No:** 24118055 | **GitHub:** [RishiMaddheshiya](https://github.com/RishiMaddheshiya)

This README describes how I plan to build the Deepfake Detection web app. The implementation will follow in later commits on my branch `feature/24118055-RishiMaddheshiya`.

## Goal

Build a web app that takes an image or a short video and says whether it is **Real** or **Fake**, with a confidence score, the faces and frames that look suspicious, and honest notes on where the model fails.

## Two kinds of fake, two checks

A "deepfake" can mean two different things, and one model does not catch both:

1. **Face-swap / face-reenactment fakes:** a real video in which one face has been replaced or its expression edited (Deepfakes, Face2Face, FaceSwap, NeuralTextures). The clues are local: blending edges and texture differences around the face.
2. **Fully AI-generated images and videos:** made by tools such as Stable Diffusion, Midjourney, Veo or Kling. No face was swapped, so a face-swap detector has nothing to find.

The app will therefore run two independent checks and combine them:

| Check | Input | Model |
|---|---|---|
| Face-swap check | every detected face, cropped | EfficientNet-B0 (ImageNet-pretrained, via `timm`), fine-tuned on FaceForensics++ |
| AI-generated check | the whole image or video frame | frozen CLIP ViT-B/16 features + logistic-regression head; I will also compare pretrained Hugging Face detectors |

## Pipeline

```mermaid
flowchart LR
    A[Upload image / video] --> B[Validate and decode]
    B --> C[Sample N frames, evenly spaced]
    B --> D[Face detection]
    C --> D
    D --> E[Square face crop, resize to 224 px]
    E --> F[Face-swap model: P fake per face]
    C --> G[AI-generated model: P fake per frame]
    B --> G
    F --> H[Aggregate over faces and frames]
    G --> H
    H --> I[Verdict: Real / Fake / Uncertain + suspicious timestamps + confidence graph]
```

1. **Input validation:** check file type, size and video length, and decode with OpenCV.
2. **Frame sampling (video):** take N evenly spaced frames (default 24), so the whole clip is covered.
3. **Face detection and cropping:** use a fast CPU face detector (OpenCV YuNet; MediaPipe as an alternative) and take a square crop with some margin around each face. I will use the same crop code for training data and for the app, so the model sees faces exactly as it was trained.
4. **Classification:** the face-swap model scores each face crop, and the AI-generated model scores each whole frame.
5. **Aggregation:**
   - frame score = highest face score in that frame;
   - video score = mean of frame scores;
   - a video is called **Fake** only if the mean is high **and** a minimum share of frames is suspicious, so one odd frame cannot decide the result;
   - scores close to the threshold are reported as **Uncertain** instead of being forced into Real or Fake.
6. **Output:** verdict, confidence, annotated faces, a per-frame confidence graph and the timestamps of suspicious frames.

## Data

- **FaceForensics++ (c23)** for the face-swap model: 1,000 YouTube source videos and 4 manipulation methods. I will use the **official train/val/test split by identity**, so the same person never appears in both training and testing (otherwise the accuracy would be inflated). The dataset is used under its terms of use and will **not** be uploaded to this repository.
- **Generalisation tests (evaluation only):** a manipulation method not used in training (FaceShifter) and a different dataset (Google DeepFakeDetection).
- **AI-generated detector:** public real/AI image and video datasets from Hugging Face, with held-out generators for testing.

## Training

- Free GPUs: Google Colab and Kaggle notebooks.
- Face-swap model: BCE loss, AdamW, warm-up and cosine schedule, early stopping on validation AUC.
- Augmentation: flips, colour jitter, blur, JPEG re-compression and down-scaling, so the model copes with compressed social-media videos.
- The decision threshold is picked on the **validation** split, never on the test split.

## Evaluation

- Metrics: accuracy, balanced accuracy, ROC-AUC, confusion matrix and false-positive rate on real videos, reported at both frame level and video level.
- Results per manipulation method, plus the generalisation tests above.
- All numbers will come from actual evaluation runs and be saved as files that the app reads; nothing will be hard-coded or estimated.
- A limitations section will cover known failure cases (for example low-light, blurry or heavily compressed phone videos).

## Tech stack

Python, OpenCV, PyTorch, `timm`, Hugging Face `transformers` and Hub (model hosting), scikit-learn, Streamlit, Plotly.

## Deployment

A Streamlit app deployed on **Streamlit Community Cloud**. The model weights will be hosted on the Hugging Face Hub and downloaded by the app at start-up, so no large files are committed to Git.

## Plan (4 weeks)

| Week | Work |
|---|---|
| 1 | Frame extraction, face detection and cropping pipeline |
| 2 | Face-swap model training on FaceForensics++; image upload MVP in Streamlit |
| 3 | Video analysis (sampling, aggregation, timeline); AI-generated detector; evaluation and comparison with pretrained models |
| 4 | Deployment, README with accuracy notes, 2-minute demo video |

## Deliverables

- [ ] End-to-end face-extraction + Real/Fake classification pipeline (image + short video)
- [ ] Deployed Streamlit web app
- [ ] GitHub repo with accuracy notes + 2-minute demo video
