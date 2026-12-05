# One-Shot Detection of User-Defined Hand Gestures in Continuous Video

Chakshan Kothakota and Ziyue Liu · Stanford CS230 · [Final report (PDF)](docs/report.pdf)

A user records **one demonstration** of each gesture they want with an ordinary webcam, and the
system detects when those gestures occur in continuous video. New gestures need no retraining. A
temporal convolutional encoder, trained as a prototypical network, embeds the demonstrations and
sliding windows of the video stream, and a gesture fires when a window lands close to its
demonstration. On unseen ASL signs performed by unseen people, it beats dynamic time warping (DTW)
template matching in both isolated classification and continuous detection.

## How it works

- **Hand landmarks.** MediaPipe Hands turns each video frame into 21 hand landmarks, which become
  44 features: 40 wrist-relative and size-normalized landmark coordinates, the wrist's movement,
  the change in hand size and a hand-presence flag.
- **Encoder.** A window of frames is resampled to 32 frames and mapped to a unit-length embedding.
  *Conv* uses a per-frame MLP, dilated residual 1D convolutions and segment pooling. *Dual-shape*
  embeds hand shape and its motion in two separate branches.
- **Training.** A prototypical network on few-shot episodes built from 802 one-handed
  [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) signs. An optional
  background loss pushes non-gesture movement (from [IPN Hand](https://github.com/GibranBenitez/IPN-hand))
  away from every gesture.
- **Detection.** For each registered gesture, a window 1.25× the demonstration's length slides over
  the stream. A gesture fires when it is the nearest gesture and below a distance threshold for 3
  consecutive windows.
- **Baseline.** The same detection procedure with length-normalized DTW distance instead of the
  learned embedding.

## Results

All evaluation uses ASL signs and signers never seen in training or validation. Encoder results are
mean ± standard deviation over 3 training seeds; λ is the background-loss weight.

**One-shot classification accuracy (%)** on held-out ASL signs, with 5, 10 or 20 candidate signs:

| Model      | λ   | 5-way      | 10-way     | 20-way     |
| ---------- | --- | ---------- | ---------- | ---------- |
| Conv       | 0   | 91.0 ± 0.5 | 86.3 ± 1.0 | 80.8 ± 1.5 |
| Conv       | 1   | 90.4 ± 0.1 | 86.1 ± 0.6 | 80.6 ± 0.8 |
| Dual-shape | 0   | 90.7 ± 0.6 | 85.9 ± 0.4 | 80.5 ± 0.5 |
| Dual-shape | 0.3 | 90.5 ± 0.4 | 86.0 ± 0.7 | 80.5 ± 0.9 |
| DTW        | –   | 71.5       | 62.8       | 51.9       |

**Cross-dataset transfer accuracy (%)**, trained only on ASL Citizen (λ = 0). Dual-shape's motion
branch transfers better to gesture sets that differ in finger motion rather than hand shape:

| Method     | ASL 20-way | Zenodo 20-way | IPN Hand 10-way |
| ---------- | ---------- | ------------- | --------------- |
| Conv       | 80.8 ± 1.5 | 67.8 ± 0.3    | 46.0 ± 1.4      |
| Dual-shape | 80.5 ± 0.5 | 76.1 ± 0.5    | 51.9 ± 0.9      |
| DTW        | 51.9       | 61.7          | 38.2            |

**Streaming detection recall (%)** on 48 synthetic continuous videos built from held-out ASL signs
and IPN Hand background footage, at each false-positive budget (false positives per minute):

| Model      | λ   | @ 0.1 FP/min | @ 0.5 FP/min | @ 1 FP/min |
| ---------- | --- | ------------ | ------------ | ---------- |
| Conv       | 0   | 9.3 ± 4.0    | 31.1 ± 3.5   | 42.0 ± 2.1 |
| Conv       | 1   | 17.2 ± 2.5   | 40.9 ± 1.7   | 54.1 ± 0.3 |
| Dual-shape | 0   | 5.0 ± 0.0    | 38.0 ± 4.5   | 48.0 ± 3.7 |
| Dual-shape | 0.3 | 7.8 ± 2.2    | 41.5 ± 2.0   | 51.9 ± 3.1 |
| Dual-shape | 1   | 9.6 ± 2.6    | 42.0 ± 1.2   | 55.6 ± 2.0 |
| DTW        | –   | 2.2          | 8.9          | 15.0       |

The [report](docs/report.pdf) has the full method, training curves and recall–false-positive curves.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/):

```sh
uv sync
uv run pytest
```

## Data

Datasets go under `data/`, which is git-ignored. Hand landmarks for ASL Citizen and Zenodo are
extracted from the videos by standalone scripts that run in their own environment with MediaPipe.

**IPN Hand** (via IPN HandS, CC BY 4.0) is downloaded automatically by `prepare-data` below.

**ASL Citizen** (Microsoft Research license, non-commercial research use):

1. Accept the [dataset license](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/)
   and download `ASL_Citizen.zip` from the [project page](https://www.microsoft.com/en-us/research/project/asl-citizen/).
2. Download `signdata.csv` from [ASL-LEX 2.0](https://asl-lex.org), which supplies each sign's
   one-handed or two-handed type.
3. Download MediaPipe's
   [`hand_landmarker.task`](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task)
   model. Our extraction used the file with SHA-256 `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`.
4. Build the job list and extract (one-handed signs first; resumable):

   ```sh
   python3 src/gesture/data/asl_jobs.py ASL_Citizen.zip signdata.csv jobs.csv
   uv run --no-project --python 3.12 --with mediapipe==1.2.3 --with opencv-python-headless \
     python -I src/gesture/data/asl_extract.py --zip ASL_Citizen.zip --jobs jobs.csv \
     --model hand_landmarker.task --out-dir data/asl/extracted
   ```

**Zenodo** ([record 16040322](https://zenodo.org/records/16040322), CC BY 4.0): download
`hand_gesture_dataset_videos.zip` and `hand_gesture_timing_stats.csv`, then:

```sh
uv run --no-project --python 3.11 --with mediapipe==0.10.14 --with opencv-python-headless \
  python -I src/gesture/data/zenodo_extract.py --zip hand_gesture_dataset_videos.zip \
  --csv hand_gesture_timing_stats.csv --out data/zenodo/extracted
```

**Convert and verify** every dataset (each step skips work already done):

```sh
uv run prepare-data
```

## Reproducing the results

Splits, synthetic stream definitions and experiment settings are frozen under `benchmarks/`; each
folder's `README.txt` documents its files and commands in full. Generated data, checkpoints and
results go to `runs/`, which is git-ignored.

1. **Build the synthetic detection streams** from the frozen definitions:

   ```sh
   uv run python -m gesture.data.synthetic_suite --layout expanded --seed 0 --out runs/asl_detection/validation/streams
   uv run python -m gesture.data.synthetic_suite --split test --layout expanded --seed 1000 --out runs/asl_detection/test/streams
   ```

2. **Train and evaluate encoders.** The batch runner trains each job in
   `benchmarks/asl_detection/repeatability.json`, selects its checkpoint and detection thresholds on
   validation, then evaluates the test streams without retuning:

   ```sh
   uv run python -m gesture.experiment_batch prepare --spec benchmarks/asl_detection/repeatability.json --out runs/asl_detection/training/repeatability
   uv run python -m gesture.experiment_batch launch --out runs/asl_detection/training/repeatability
   ```

   A single model can also be trained directly with `gesture.encoder.train`, and evaluated on the
   test and transfer sets with `gesture.encoder.evaluate <run> --test`.

3. **One-shot classification** of every model registered in `benchmarks/asl_detection/runs.json`:

   ```sh
   uv run python -m gesture.encoder.classification
   ```

4. **Tables and figures** from saved results, with no new inference:

   ```sh
   uv run python -m gesture.classification_report
   uv run python -m gesture.detection_report
   ```

   Their presentation is configured in `reports/`.

## License

The code is released under the [MIT License](LICENSE). The datasets are not included and remain
under their own terms:

- ASL Citizen: Desai et al., *ASL Citizen: A Community-Sourced Dataset for Advancing Isolated Sign
  Language Recognition*, NeurIPS Datasets and Benchmarks 2023.
- IPN Hand: Benitez-Garcia et al., *IPN Hand: A Video Dataset and Benchmark for Real-Time
  Continuous Hand Gesture Recognition*, ICPR 2020.
- Zenodo: Fronteddu et al., *A Dynamic Hand Gesture Recognition Dataset for Human-Computer
  Interfaces*, Computer Networks 2022.
