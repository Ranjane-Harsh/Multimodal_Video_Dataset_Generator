from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Dict
import cv2
import numpy as np
import torch
from ultralytics import YOLO

@dataclass
class DetectionResult: 
    """ Representation for each segmented and tracked object"""
    track_id: int  #Bytetrack ID
    class_id: int 
    class_name: str
    confidence: float
    bbox_xyxy: np.ndarray
    centroid_xy: Tuple[int, int] #Pixel center
    mask_binary: np.ndarray #boolean mask of object in (H, W)

class PerceptionEngine:
    """ YOLO v11 seg wraped with Bytetrack frame association"""

    DEFAULT_TRACKED_CLASSES = [0,1,2,3,5,7] # 0 = Person, 1 = bicycle, 2=car, 3=motorcycle, 5 = bus, 7 = truck
    CLASS_COLORS_BGR: Dict[int, Tuple[int, int, int]] = {
        0: (56, 56, 255),    # Pedestrian (Red)
        1: (151, 157, 255),  # Bicycle (Lavender)
        2: (255, 112, 31),   # Car (Blue-Cyan)
        3: (255, 178, 29),   # Motorcycle (Sky Blue)
        5: (10, 249, 72),    # Bus (Bright Green)
        7: (134, 219, 61),   # Truck (Lime)
    }

    def __init__(self, model_name: str = "yolo11x-seg.pt",
                 confidence_threshold: float = 0.35,
                 iou_threshold: float = 0.45,
                 device: str = "cuda",
                 half_precision: bool = True,
                 tracked_classes: Optional[List[int]] = None):

        self.conf = confidence_threshold
        self.iou = iou_threshold
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.half = half_precision and (self.device == "cuda")
        self.tracked_classes = tracked_classes if tracked_classes is not None else self.DEFAULT_TRACKED_CLASSES

        print(f"[PerceptionEngine] Initializing {model_name} on {self.device.upper()} (FP16: {self.half}) ...")
        self.model = YOLO(model_name)
        self.model.to(self.device)
        if self.half:
            self.model.model.half()

        self.frame_h: Optional[int] = None
        self.frame_w: Optional[int] = None
        print(f" [PerceptionEngine] Successfully loaded {model_name}.")

    def detect_and_track(self, frame_bgr: np.ndarray) -> List[DetectionResult]:
        """ Runs Instance Segmentation and Bytetrack tracking for every frame"""

        if self.frame_h is None:
            self.frame_h, self.frame_w = frame_bgr.shape[:2]

        results = self.model.track(
            source= frame_bgr,
            persist= True,
            conf=self.conf,
            iou= self.iou,
            classes=self.tracked_classes,
            tracker="bytetrack.yaml",
            verbose= False,
            half=self.half,
            device = self.device
        )

        detections: List[DetectionResult] = []
        if not results or len(results) == 0:
            return detections

        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return detections

        for i, box in enumerate(r0.boxes):
            class_id = int(box.cls[0].item())
            conf_val = float(box.conf[0].item())
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            track_id = int(box.id[0].item()) if (box.id is not None) else -1
            class_name = self.model.names.get(class_id, f"class_{class_id}")

            x1, y1, x2, y2 = xyxy
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            if r0.masks is not None and i < len(r0.masks):
                raw_mask = r0.masks[i].data[0].cpu().float().numpy()
                mask_resized = cv2.resize(
                    raw_mask,
                    (self.frame_w, self.frame_h),
                    interpolation=cv2.INTER_NEAREST
                )
                mask_binary = (mask_resized > 0.5)

            else:
                mask_binary = np.zeros((self.frame_h, self.frame_w), dtype=bool)
                x1_cl = max(0, min(x1, self.frame_w))
                x2_cl = max(0, min(x2, self.frame_w))
                y1_cl = max(0, min(y1, self.frame_h))
                y2_cl = max(0, min(y2, self.frame_h))
                mask_binary[y1_cl:y2_cl, x1_cl:x2_cl] = True

            detections.append(DetectionResult(
                track_id=track_id,
                class_id=class_id,
                class_name=class_name,
                confidence=conf_val,
                bbox_xyxy=xyxy,
                centroid_xy=(cx, cy),
                mask_binary=mask_binary
            ))

        return detections

    def get_annotated_frame(self,
                            frame_bgr: np.ndarray,
                            detections: List[DetectionResult],
                            draw_masks: bool = True) -> np.ndarray:

        annotated = frame_bgr.copy()

        for det in detections:
            color = self.CLASS_COLORS_BGR.get(det.class_id, (0, 255, 255))
            x1, y1, x2, y2 = det.bbox_xyxy

            #Semi transparent mask overlay
            if draw_masks and det.mask_binary is not None and np.any(det.mask_binary):
                overlay = annotated.copy()
                overlay[det.mask_binary] = color
                annotated = cv2.addWeighted(overlay, 0.35, annotated, 0.65, 0)

                contours, _ = cv2.findContours(
                    det.mask_binary.astype(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(annotated, contours, -1, color, 2)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            badge_text = f"#{det.track_id} {det.class_name} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(annotated, (x1, max(0, y1 - 18)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(
                annotated, 
                badge_text,
                (x1 + 3, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        return annotated


        

