# Forest-Road Wildlife Detection and Risk Awareness

**AAI-521 Final Team Project — Team 3**  
**Team members:** Moinuddin K, Ravisha Krishnamurthy, and Amita Sirohi  
**University:** University of San Diego  
**Date:** December 2026

## Project overview

This project is a computer-vision prototype that detects three wildlife classes in roadside imagery: deer, bear, and pig.

The team fine-tuned a pretrained YOLOv8s object detector using images and bounding-box annotations retrieved through the FiftyOne Open Images loader. The notebook also demonstrates video inference and a rule-based, frame-level risk-awareness overlay.

The prototype's `SAFE`, `CAUTION`, and `HIGH COLLISION RISK` labels are heuristic visual prompts for human review. They are **not calibrated collision probabilities** and are not autonomous-driving commands.

## Reported results

On the project validation split, the selected checkpoint achieved:

| Metric | Result |
|---|---:|
| Precision | 79.82% |
| Recall | 76.77% |
| mAP@50 | 84.73% |
| mAP@50–95 | 67.89% |

The roadside video demonstration processed 551 frames and recorded 1,332 detections, all classified as deer. The frame-level heuristic assigned 369 frames to `CAUTION` and 182 to `HIGH COLLISION RISK`; no frames were labeled `SAFE`.

The validation split was used for checkpoint selection, so these metrics are not results from an untouched independent test set.

## Repository structure

```text
MS-AAI-521-Group3/
├── notebooks/
│   └── AAI521_Final_Wildlife_Risk_Awareness_MS.ipynb
├── reports/
│   ├── Team03_FinalReport.pdf
│   └── AAI521_Final_Wildlife_Risk_Awareness_MS.pdf
├── presentation/
│   └── Team03_Presentation-Video.mp4
├── model/
│   └── best.pt
├── outputs/
│   ├── confusion_matrix.png
│   ├── results.csv
│   └── results.png
├── sample_images/
│   ├── Brown-bear.jpg
│   ├── Deer_forest.jpg
│   └── Locha(js).jpg
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting started

The main workflow is designed for **Google Colab with an NVIDIA GPU** (the project was trained on an NVIDIA Tesla T4).

1. Open the notebook in `notebooks/` using Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (or another supported GPU).
3. Run the notebook cells in order. The notebook installs its Python dependencies and retrieves image data through FiftyOne.
4. Follow the notebook instructions to train/evaluate the model and run video inference.

The notebook uses temporary `/content` storage. Copy outputs you want to keep to Google Drive or download them before the Colab runtime is reset.

## Dependencies

Install the packages listed in `requirements.txt` in a compatible Python environment. Google Colab may already provide PyTorch and CUDA; use a PyTorch build compatible with the runtime rather than blindly replacing it.

FFmpeg is also used by the notebook to re-encode the demonstration video when needed. It must be available on the system path.

## Model and output files

- `model/best.pt` — selected trained YOLOv8s checkpoint.
- `outputs/results.csv` — training metrics recorded by Ultralytics.
- `outputs/results.png` — training-results visualization.
- `outputs/confusion_matrix.png` — validation confusion matrix.

## Important limitations

- The detector covers wildlife classes only; it does not detect vehicles or segment the road.
- It does not estimate physical distance, vehicle speed, animal direction, trajectories, or time-to-collision.
- Bounding-box size and image position are heuristic cues affected by perspective, pose, resolution, and cropping.
- The video demonstration contained deer detections only; this does not establish that the model cannot detect bears or pigs.
- Bear has fewer validation instances than deer and pig, so class-level conclusions for bear are less stable.
- A separate independent test set and broader roadside video evaluation are recommended.

## Data and attribution

The notebook uses the FiftyOne Open Images loader for image and annotation retrieval. Refer to the final report for project references and the AI-assistance disclosure. Confirm and cite the exact source page, creator, and date for any third-party roadside video used in a public release.

## Deploy the public Streamlit demo

The repository includes a public, no-login image-inference app in `app.py`. It loads the trained checkpoint from `model/best.pt`; no Google Cloud project, OAuth credentials, or Streamlit secrets are required.

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in.
2. Connect/authorize the GitHub account that has admin access to this repository.
3. Select **Create app** and choose **Deploy a public app** (or the equivalent create/deploy option shown in your workspace).
4. Set repository to `moinuddinghouse/MS-AAI-521-Group3`, branch to `main`, and main file path to `app.py`.
5. In Advanced settings, select Python 3.11 if available, then deploy.
6. Wait for the build to finish. Streamlit will provide a public `*.streamlit.app` URL.

The demo currently supports image uploads (JPG, JPEG, PNG, WEBP). The first startup may take several minutes while the model dependencies are installed and the checkpoint is loaded. Do not add passwords or secrets for this no-login version.

**Deployment note:** The app is a public demo. Anyone with its URL can access it and submit images. Uploaded images are processed for inference by the app; do not upload sensitive or private imagery.
