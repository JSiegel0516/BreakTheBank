"""Find corner indices in a frame with the trained YOLO model."""
from __future__ import annotations

import numpy as np

from .cards import Detection


class Detector:
    """The trained YOLO model, called once per frame.

    weights: path to a .pt file. imgsz: inference size in pixels; each frame is
    scaled, keeping its aspect ratio, so its longer side fits imgsz, then padded.
    conf: boxes scoring below this are dropped; read.py passes SUSTAIN_CONFIDENCE, below
    CONFIDENCE, and the tracker decides which boxes may start a track. device: mps, cuda, or cpu; None
    lets ultralytics choose.

    Overlapping boxes are merged whatever their names (agnostic NMS, non-maximum
    suppression), so one corner index gets one name: the most confident. iou is the
    share of their area two boxes must share to be merged (settings.NMS_IOU); lower
    merges more stacked boxes on one index.
    Construction runs the model once on a black frame, so the first live frame
    is not slow, and sets device_used to the device it ran on: mps, cuda, or cpu."""

    def __init__(self, weights: str, imgsz: int = 1280, conf: float = 0.6, device: str | None = None,
                 iou: float = 0.7):
        from ultralytics import YOLO  # slow import, only paid when a model is used
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.device, self.iou = imgsz, conf, device, iou
        self._predict(np.zeros((imgsz, imgsz, 3), np.uint8))
        self.device_used: str = self.model.predictor.device.type

    def _predict(self, frame: np.ndarray):
        return self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou, device=self.device,
                                  agnostic_nms=True, verbose=False)[0]

    def raw_predictions(self, frame: np.ndarray):
        """The model's raw output for a BGR frame, before non-maximum suppression: a (1, 4 + classes, N)
        tensor of box centres, sizes and class scores in the model's input pixels, and that input's
        height and width. For scored() and benchmark.py --nms."""
        self._predict(frame)  # sets up the predictor for this frame size
        predictor = self.model.predictor
        image = predictor.preprocess([frame])
        raw = predictor.inference(image)
        return (raw[0] if isinstance(raw, list | tuple) else raw), tuple(image.shape[2:])

    def to_frame(self, boxes, input_shape: tuple[int, int], frame_shape: tuple[int, ...]) -> np.ndarray:
        """xyxy boxes in the model's input pixels mapped back to the frame's pixels, as a numpy array."""
        from ultralytics.utils import ops
        return ops.scale_boxes(input_shape, boxes.clone(), frame_shape[:2]).cpu().numpy()

    def scored(self, frame: np.ndarray) -> list[tuple[Detection, np.ndarray]]:
        """Every box in a BGR frame, as __call__ gives them, each with its full row of class scores
        (one per class id, in model.names order). The scores are independent sigmoids: they need not sum
        to 1, and they are not calibrated probabilities. Taken from the raw predictions at the indices the
        same agnostic NMS keeps, so the boxes match __call__'s."""
        from ultralytics.utils import nms
        raw, input_shape = self.raw_predictions(frame)
        kept, indices = nms.non_max_suppression(raw, self.conf, self.iou, agnostic=True, max_det=300,
                                                return_idxs=True)
        kept, indices = kept[0], indices[0]
        if len(kept) == 0:
            return []
        boxes = self.to_frame(kept[:, :4], input_shape, frame.shape)
        scores = raw[0, 4:, indices].T.float().cpu().numpy()
        out = []
        for (x1, y1, x2, y2), row in zip(boxes, scores, strict=True):
            top = int(np.argmax(row))
            out.append((Detection(self.model.names[top], float(row[top]), (x1 + x2) / 2, (y1 + y2) / 2,
                                  (float(x1), float(y1), float(x2), float(y2))), row))
        return out

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        """Every box in a BGR frame, with its label, confidence, centre, and corners in frame pixels."""
        res = self._predict(frame)
        out = []
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            out.append(Detection(self.model.names[int(box.cls)], float(box.conf),
                                 (x1 + x2) / 2, (y1 + y2) / 2, (x1, y1, x2, y2)))
        return out
