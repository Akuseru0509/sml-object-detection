# Training-loop implementation plan

## Goal

Implement one reproducible experiment runner that trains all three baseline
detectors on both supported tasks:

| Model key | Backend | Task |
| --- | --- | --- |
| `cnn` | Faster R-CNN ResNet-50 FPN v2 | `vehicle_and_plate` |
| `cnn` | Faster R-CNN ResNet-50 FPN v2 | `plate_only` |
| `transformer` | RT-DETRv2 ResNet-50 | `vehicle_and_plate` |
| `transformer` | RT-DETRv2 ResNet-50 | `plate_only` |
| `yolo` | Ultralytics YOLO26n | `vehicle_and_plate` |
| `yolo` | Ultralytics YOLO26n | `plate_only` |

When both tasks have the required annotations, each run creates one canonical
best checkpoint, giving six best checkpoints in total. The current dataset has
only plate polygons, so it can presently produce the three `plate_only`
checkpoints. `vehicle_and_plate` is skipped explicitly until vehicle-category
boxes are supplied. Temporary `last` checkpoints may also be retained for
resuming interrupted runs.

## Current dataset contract

The current source layout is already split into training and validation data:

```text
data/
  images/train
  images/val
  labels/train
  labels/val
```

There are 3,433 training images and 1,145 validation images. Labels are YOLO
segmentation polygons with two source classes representing plate shapes. The
runner stages them once under `artifacts/prepared_data`, converts each polygon
to its enclosing axis-aligned box, clips boxes to image boundaries, and remaps
source class `5` to class `0: license_plate_2line`. Images are hard-linked or
symlinked when possible, so staging does not duplicate roughly 1 GB of data.

## Configuration source

The repository currently contains `config/`, singular, with `cnn.yaml`,
`transformer.yaml`, and `yolo.yaml`. The runner should treat these files as the
source of truth. If the directory is later renamed to `configs/`, only the CLI
default needs to change.

Use `yaml.safe_load` and validate the result before constructing a model. Do
not silently accept unknown keys. Each model file should follow this shape:

```yaml
model:
  pretrained: true
  # backend-specific fields such as model_name or model_path

training:
  epochs: 50
  batch_size: 4
  image_size: 800
  learning_rate: 0.0001
  momentum: 0.9
  weight_decay: 0.0001
  num_workers: 4
  optimizer: adamw
  scheduler: cosine
  warmup_epochs: 2
  max_grad_norm: 1.0
  amp: true
  early_stopping_patience: 10
  horizontal_flip_probability: 0.5

evaluation:
  iou_thresholds: [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
  confidence_threshold: 0.001

runtime:
  device: auto
  seed: 42
  deterministic: true
  output_dir: artifacts

tasks:
  vehicle_and_plate:
    data: data
    class_names: [motorcycle, car, truck, bus, van, license_plate_2line]
    available: false
    unavailable_reason: Vehicle-category boxes are not present.
  plate_only:
    data: data
    class_names: [license_plate_2line]
    available: true
    class_remap: {0: 0, 1: 0}
```

Model-specific YAML files may override batch size, image size, learning rate,
and pretrained checkpoint because the three backends have different memory
requirements. Task definitions and class order must agree with each split's
`metadata.json` and `dataset.yaml`; mismatch should stop the run before model
construction.

## Proposed source layout

```text
src/experiments/
  main.py                    CLI and six-run matrix
  config.py                  YAML loading, merge, and validation
  trainer.py                 shared epoch/checkpoint orchestration
  checkpointing.py           save, resume, and best-model metadata
  metrics.py                 common detection metrics
  datasets/
    yolo_dataset.py          YOLO labels -> image and absolute boxes
    cnn_adapter.py           TorchVision dataset/collate function
    transformer_adapter.py   Hugging Face processor/collate function
  models/
    model.py
    cnn.py
    transformer.py
    yolo.py
```

Avoid duplicating the whole training loop in each model class. The shared
trainer owns epochs, validation, early stopping, logging, checkpoint choice,
and reproducibility. A backend adapter owns only the operations that genuinely
differ: preparing a batch, computing loss, decoding predictions, and saving or
restoring backend state.

## Data pipeline

Use the already generated task directories:

```text
data/splits/<task>/
  train/images and train/labels
  val/images and val/labels
  test/images and test/labels
  split_manifest.csv
  split_summary.json
  dataset.yaml
```

Create one shared dataset reader that loads an RGB image and parses normalized
YOLO records. Its neutral target representation should contain:

```python
{
    "boxes": FloatTensor[N, 4],       # absolute xyxy
    "labels": LongTensor[N],          # zero-based project class IDs
    "image_id": int,
    "area": FloatTensor[N],
    "iscrowd": LongTensor[N],
    "original_size": (height, width),
}
```

Backend conversion then happens in collate/adaptor code:

- CNN: keep images as variable-sized `C x H x W` float tensors and add one to
  label IDs because TorchVision reserves label `0` for background.
- Transformer: convert the neutral target to COCO-style `xywh` annotations,
  then call the RT-DETR image processor to resize, pad, and create labels.
- YOLO: pass the generated `dataset.yaml` to Ultralytics. Use its native
  loader and augmentation recipe for training, but export predictions into the
  neutral schema for common validation.

Only training data receives random augmentation. Start with horizontal flip,
moderate scale/translation, and restrained color jitter. Avoid aggressive
random crops until plate-box retention is explicitly tested because plates
are small. Validation and test transforms must be deterministic.

The dataset must support empty label files. This is required for the two
plate-negative images in `plate_only`.

## Shared training lifecycle

For each `(model, task)` pair, the runner performs the following sequence:

1. Load and validate `config/<model>.yaml`.
2. Resolve the task data paths and verify the configured class names.
3. Seed Python, PyTorch, CUDA, data-loader workers, and augmentation RNGs.
4. Create the model with pretrained weights when `pretrained: true`.
5. Build train and validation loaders/adapters.
6. Restore `last.pt` when `--resume` is requested, including optimizer,
   scheduler, scaler, epoch, best score, and random states.
7. For every epoch:
   - run training with automatic mixed precision when enabled;
   - reject non-finite losses;
   - unscale before gradient clipping;
   - update the optimizer and scheduler;
   - run validation and calculate common detection metrics;
   - write an atomic `last.pt` resume checkpoint;
   - replace `best.pt` only when the selection score improves;
   - append one structured JSONL history record.
8. Stop when the epoch limit or early-stopping patience is reached.
9. Reload `best.pt`, evaluate validation once, and write a run summary.
10. Do not evaluate the test split during routine training. A separate final
    evaluation command evaluates all six frozen best checkpoints once.

For CNN and RT-DETR, the shared loop directly performs forward/backward passes.
Ultralytics owns YOLO's internal epoch loop, so its adapter should use a
callback to capture validation metrics and then copy/export the selected native
checkpoint to the canonical location. The shared runner still controls naming,
configuration snapshots, and final common evaluation.

## Validation and checkpoint selection

Validation loss alone is not comparable between architectures and is not the
right checkpoint criterion for object detection. Calculate COCO-style AP from
decoded boxes in original image coordinates:

- `map`: AP averaged over IoU 0.50:0.95;
- `map_50` and `map_75`;
- per-class AP;
- plate recall;
- vehicle-type classification accuracy for correctly matched vehicle boxes;
- Task 1 end-to-end success: correct vehicle type and a plate detection at the
  chosen IoU threshold.

Use this deterministic checkpoint score:

```text
plate_only:
  selection_score = license_plate_2line AP@[0.50:0.95]

vehicle_and_plate:
  selection_score = 0.5 * license_plate_2line AP@[0.50:0.95]
                  + 0.5 * macro vehicle-class AP@[0.50:0.95]
```

The Task 1 score prevents the abundant vehicle boxes from hiding weak plate
performance while still requiring the model to learn vehicle classes. Record
the end-to-end metric for reporting, but do not initially use it for selection
because the small validation set makes it noisier.

All three backends must pass through the same metric implementation for the
final comparison. Backend-native metrics may be logged as diagnostics only.

## Checkpoint contract

Canonical output paths:

```text
artifacts/checkpoints/cnn/vehicle_and_plate/best.pt
artifacts/checkpoints/cnn/plate_only/best.pt
artifacts/checkpoints/transformer/vehicle_and_plate/best.pt
artifacts/checkpoints/transformer/plate_only/best.pt
artifacts/checkpoints/yolo/vehicle_and_plate/best.pt
artifacts/checkpoints/yolo/plate_only/best.pt
```

Each run directory should also contain `last.pt`, `config.resolved.yaml`,
`history.jsonl`, and `summary.json`. CNN and transformer resume checkpoints
store model, optimizer, scheduler, gradient-scaler state, epoch, metrics, and
class mapping. YOLO retains its native checkpoint payload and stores the same
project metadata in `summary.json`.

Write checkpoints to a temporary file in the same directory and rename them
only after a successful write. Before loading, verify model key, task, class
names, and config version so a Task 1 checkpoint cannot accidentally be loaded
into a Task 2 model.

## Command-line interface

`src/experiments/main.py` should expose both one-run and matrix execution:

```powershell
# One baseline
python -m src.experiments.main train `
  --model cnn `
  --task plate_only `
  --config-dir config

# All six baselines, executed sequentially by default
python -m src.experiments.main train `
  --model all `
  --task all `
  --config-dir config

# Resume incomplete runs
python -m src.experiments.main train `
  --model all `
  --task all `
  --config-dir config `
  --resume

# Final test evaluation after model selection is complete
python -m src.experiments.main evaluate `
  --model all `
  --task all `
  --config-dir config `
  --split test
```

With the current plate-only annotations, this matrix command trains the three
`plate_only` runs and reports the three `vehicle_and_plate` runs as skipped.
It automatically expands to all six after Task 1 is marked available with a
valid class mapping.

Run the six experiments sequentially unless explicit GPU assignments are
provided. Starting all six simultaneously on one GPU would compete for memory
and make timing results unreliable. A failed run should be reported without
overwriting a previously valid best checkpoint; `--fail-fast` can optionally
stop the matrix.

## Required fixes before training

The implementation should address these existing issues as part of the work:

1. `transformer.py` imports `ObjectDetection` from `.models.model`; from its
   current location the import must be `.model`.
2. The three YAML configuration files are empty and need validated values.
3. The existing CNN and transformer `fit()` methods lack per-epoch validation,
   AMP, resume state, early stopping, and best-checkpoint selection.
4. CNN validation currently switches the detector to training mode to obtain
   losses. Common decoded prediction metrics must be added; validation loss
   alone is insufficient.
5. YOLO delegates training entirely to Ultralytics and needs callback/output
   integration with the common run contract.
6. Dataset and backend-specific collate adapters do not exist yet.
7. The clean images and generated split directories must exist before a real
   training smoke test. Annotated files in `data/previews` must not be used.

## Implementation order and tests

1. Add config loading, schema validation, and populate the three YAML files.
2. Add the neutral YOLO-label dataset and test box conversion, empty targets,
   class offsets, and collate behavior.
3. Add common metrics and test them with perfect, missed, and false-positive
   synthetic predictions.
4. Implement checkpoint save/resume and test an interrupted two-epoch toy run
   against an uninterrupted run.
5. Integrate CNN and run one CPU batch for each task.
6. Integrate RT-DETR and run one batch for each task.
7. Integrate YOLO callbacks and run one short epoch for each task.
8. Run the six-experiment matrix with a one-epoch smoke-test override.
9. Train the real baselines, freeze the six `best.pt` files, and run the final
   test evaluation once.

Acceptance criteria:

- one CLI command can schedule all six model/task combinations;
- every run loads and archives its resolved YAML configuration;
- all models use the same prepared split for a given task;
- restart from `last.pt` continues at the next epoch;
- one canonical `best.pt` is produced per available model/task pair (three
  now, six after vehicle-category annotations are added);
- best checkpoints are chosen by common validation AP, not training loss;
- test data is never used for optimization, early stopping, or selection;
- summaries contain seed, versions, class mapping, best epoch, metrics,
  checkpoint path, and elapsed time.
