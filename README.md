# Forest-Road Wildlife Detection and Risk Awareness

**AAI-521: Computer Vision and Machine Learning — Team 3**  
University of San Diego | December 2026

## Team
- Moinuddin K
- Ravisha Krishnamurthy
- Amita Sirohi

## Project overview
This project implements a computer-vision prototype that detects deer, bears, and pigs in images and roadside video using a fine-tuned YOLOv8s object detector. A separate rule-based layer converts detected bounding-box position and area into visual `SAFE`, `CAUTION`, or `HIGH COLLISION RISK` awareness labels.

These labels are heuristic prompts for human review. They are **not calibrated collision probabilities**, autonomous-driving commands, or estimates of physical distance or time-to-collision.

## Dataset
The project subset was prepared using the FiftyOne Open Images loader and exported in YOLO format.

| Split | Images | Bounding boxes |
|---|---:|---:|
| Training | 3,253 | 5,907 |
| Validation | 164 | 245 |

Target classes: Deer, Bear, Pig. The validation split was used during training/checkpoint selection; it is not an independent test set.

## Model and reported validation results
- Model: pretrained YOLOv8s fine-tuned for three classes
- Epochs: 30
- Image size: 640
- Batch size: 8
- Seed: 42
- Training hardware: NVIDIA Tesla T4

Reported project validation metrics:
- Precision: 79.82%
- Recall: 76.77%
- mAP@50: 84.73%
- mAP@50–95: 67.89%

See `reports/Team03_FinalReport.pdf` and the notebook for methodology, class-level metrics, figures, discussion, and limitations.

## Repository contents
- `notebooks/AAI521_Final_Wildlife_Risk_Awareness_MS.ipynb` — project notebook, including code and saved outputs
- `reports/Team03_FinalReport.pdf` — technical report
- `requirements.txt` — main Python dependencies

## Run in Google Colab
1. Open the notebook from `notebooks/` in Google Colab.
2. Select a GPU runtime when available.
3. Follow the notebook setup instructions and mount Google Drive if using the saved model/data paths.
4. Ensure the dataset, trained checkpoint, and demo video are available at the paths configured in the notebook.
5. Run the preparation, training, validation, and inference sections as needed. Training can take time; do not rerun it merely to inspect saved outputs.

The notebook includes environment-specific paths. Update those paths for your own Colab/Drive layout before reproducing the workflow.

## Video risk-awareness heuristic
The demonstration uses normalized bounding-box center position and box area. The configured region is center-x 0.20–0.90 and center-y at least 0.35; the box-area threshold is 0.020. These hand-set geometric rules are a prototype only. The system does not perform vehicle detection, road segmentation, camera calibration, physical-distance estimation, trajectory tracking, motion estimation, or time-to-collision calculation.

## Limitations
- Validation data were used for checkpoint selection; an untouched independent test set is still needed.
- Class balance is uneven, with fewer bear examples and validation instances.
- The selected video demonstration contained deer detections only; it does not demonstrate bears or pigs in video.
- The risk overlay is heuristic and is not a validated road-safety system.
- More diverse labeled data, negative examples, temporal tracking, road/vehicle understanding, and calibrated alert evaluation are future work.

## References and source attribution
See the References section in the technical report for Open Images, Ultralytics, FiftyOne, and Pexels sources and license information. The notebook/report also include an AI assistance disclosure.

## License
No repository software license has been specified. Dataset and demonstration-video materials remain subject to their respective source terms and licenses.
