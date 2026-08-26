# Model selection and architecture

## Problem formulation

The project supports two inference tasks:

1. **Vehicle and plate:** detect a vehicle, classify its type, and return the
   bounding box of its license plate.
2. **Plate only:** return the license-plate bounding box without a vehicle
   classification.

Both tasks are represented as ordinary multi-class object detection. The
reserved class name `license_plate_2line` identifies plate boxes; all other class
names identify vehicle boxes, for example `car`, `motorcycle`, `bus`, and
`truck`. Task 1 therefore requires bounding-box annotations for both vehicles
and plates. Task 2 requires only plate boxes.

At inference time, Task 1 selects the highest-confidence plate and associates
it with an enclosing vehicle. When several vehicles enclose a plate, the
smallest enclosing vehicle is preferred. If no vehicle encloses the plate, the
highest-confidence vehicle is used. Task 2 filters out every non-plate class.
This standard formulation lets every backend use its native detection loss and
avoids incorrectly asking features from the plate crop alone to classify the
whole vehicle.

## Selection criteria

Each backend was chosen against the same criteria:

- **Stable:** maintained implementation, documented pretrained weights, and a
  commonly used training path.
- **Easy to implement:** the library owns matching, box regression, detection
  losses, post-processing, and pretrained-weight loading.
- **Suitable for small objects:** license plates can occupy very little of the
  image, so multi-scale features or an architecture with explicit small-object
  support are important.
- **Able to evolve:** checkpoints and model identifiers are configurable, and
  the project-facing prediction schema is independent of the backend.
- **Useful comparison:** the three choices represent two-stage CNN,
  transformer, and real-time one-stage/end-to-end detector families.

## CNN: Faster R-CNN ResNet-50 FPN v2

### Architecture

```text
image
  -> ResNet-50 convolutional backbone
  -> Feature Pyramid Network (multi-scale feature maps)
  -> Region Proposal Network
  -> RoI Align
  -> vehicle/plate classification + bounding-box regression
```

### Why this model

- Faster R-CNN is a mature two-stage detector and a strong accuracy-oriented
  baseline.
- FPN exposes high-resolution and semantic feature maps at several scales,
  which is valuable for small plates.
- TorchVision supplies pretrained COCO weights, target validation, proposal
  matching, losses, transforms, and inference post-processing.
- Replacing `FastRCNNPredictor` is enough to adapt it to project classes.
- The wrapper can later accept another TorchVision detector without changing
  the application output contract.

The main tradeoffs are higher latency and memory use than a small YOLO model.
TorchVision also marks its detection module as beta, so version pinning is
recommended. See the [TorchVision Faster R-CNN documentation](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html).

## Transformer: RT-DETRv2 with a ResNet-50 backbone

### Architecture

```text
image
  -> convolutional multi-scale backbone
  -> efficient hybrid encoder
  -> learned object queries
  -> transformer decoder with iterative box refinement
  -> vehicle/plate classes + direct bounding-box predictions
```

### Why this model

- RT-DETRv2 is an end-to-end detector, so it avoids the hand-designed anchor
  and NMS pipeline used by many conventional detectors.
- Its multi-scale features suit mixed object sizes: large vehicles and small
  plates in the same image.
- Hugging Face exposes pretrained loading, image preprocessing, training loss,
  and box post-processing through a stable model interface.
- A configurable model identifier allows later movement to another RT-DETRv2
  size or compatible Hugging Face object detector.
- It provides a meaningful architectural comparison with Faster R-CNN and
  YOLO rather than another closely related CNN detector.

The tradeoffs are a heavier dependency stack and typically more GPU memory than
a nano YOLO model. See the [Hugging Face RT-DETRv2 documentation](https://huggingface.co/docs/transformers/model_doc/rt_detr_v2).

## YOLO: Ultralytics YOLO26n

### Architecture

```text
image
  -> efficient convolutional backbone
  -> multi-scale feature aggregation neck
  -> lightweight end-to-end detection head
  -> vehicle/plate classes + bounding boxes
```

### Why this model

- YOLO26 is Ultralytics' recommended starting point for a new project as of
  August 2026; `n` is the smallest variant and is appropriate for establishing
  a fast baseline.
- The current head supports end-to-end NMS-free inference and removes DFL,
  simplifying deployment.
- Its training recipe includes small-object-oriented improvements, which are
  relevant to license plates.
- Ultralytics provides concise train, validate, predict, and export APIs.
- The model path is configurable, so YOLO26n can be exchanged for `s`, `m`,
  `l`, or `x`, or for a mature YOLO11 checkpoint, without changing the wrapper.

YOLO11 remains a sensible reproducible baseline, but YOLO26n is the default for
this greenfield implementation. Production use must also account for the
Ultralytics AGPL-3.0 or enterprise licensing terms. See the
[Ultralytics model guide](https://docs.ultralytics.com/models) and
[YOLO26 documentation](https://docs.ultralytics.com/models/yolo26).

## Common prediction schema

All backends return one result per input image.

Task 1:

```python
{
    "vehicle_type": "car",
    "vehicle_confidence": 0.94,
    "license_plate_box": [xmin, ymin, xmax, ymax],
    "license_plate_confidence": 0.91,
}
```

Task 2:

```python
{
    "license_plate_box": [xmin, ymin, xmax, ymax],
    "license_plate_confidence": 0.91,
}
```

If no plate meets the confidence threshold, the result for that image is
`None`. For Task 1, a detected plate without a detected vehicle retains the
plate result and sets the vehicle fields to `None`.

## Recommended experiment order

1. Establish the pipeline with pretrained YOLO26n because it has the shortest
   route from annotated data to an evaluated baseline.
2. Train Faster R-CNN as the accuracy-oriented CNN baseline.
3. Train RT-DETRv2 after the data and metric pipeline is verified.
4. Compare plate AP, vehicle AP, end-to-end Task 1 success rate, inference
   latency, peak memory, and model size, not only aggregate mAP.
