# Model sources and notices

The application source and the model artifacts below have separate licensing terms. Keep these notices with the files.

| File | Source | Notice |
|---|---|---|
| `models/yolo26n-head-person.pt` | [wesjos/YOLO26n-Crowdhuman-Head-FullBody-Detection](https://huggingface.co/wesjos/YOLO26n-Crowdhuman-Head-FullBody-Detection) | Model card states AGPL-3.0 and CC BY-NC 4.0; intended for non-commercial research/education. It was trained using CrowdHuman; the dataset itself is not included. |
| `models/face_detection_yunet_2023mar.onnx` | [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | The model directory states MIT. |
| `models/face_recognition_sface_2021dec.onnx` | [OpenCV Zoo SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | See the model directory's Apache-2.0 license file. |
| `models/face_landmarker.task` | [MediaPipe Face Landmarker model](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker) | Model card states Apache-2.0. |

Ultralytics and Python dependencies retain their own licenses; review them separately for any use beyond this coursework package. No training datasets or student records are included.

## Runtime roles

- `yolo26n-head-person.pt`: Head/Person counting in camera and static-image views.
- YuNet ONNX: face detection and five-point alignment input, also reused in paired ablation.
- SFace ONNX: shared student face embeddings and cosine matching, also reused in paired ablation.
- `face_landmarker.task`: pose/eye landmarks, camera observation and existing orientation calibration.

No model or baseline artifact was removed by the roster/episode fixes. Evaluation tools use
local models only and never download datasets or load student records automatically.
