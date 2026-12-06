from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from src.perception.detector import DetectionResult

@dataclass
class Object3DGeometry:
    track_id: int                   
    class_id: int                   # COCO class integer ID
    class_name: str                 
    detection_confidence: float     # YOLO object detection score [0.0, 1.0]
    centroid_3d: np.ndarray         # [X, Y, Z] robust median centroid in meters
    dimensions_3d: np.ndarray       # [Width, Height, Length] estimated 3D span in meters
    longitudinal_z_m: float         
    lateral_x_m: float              # Lateral offset X (meters; +right, -left)
    vertical_y_m: float             # Vertical offset Y (meters; +down, -up)
    euclidean_distance_m: float     # True straight-line 3D range sqrt(X^2 + Y^2 + Z^2)
    depth_confidence: float         # Mean epistemic depth certainty [0.0, 1.0] over inliers
    num_valid_points: int  

class PointCloudUnprojector:

    def __init__(self,
        min_depth_m: float = 0.3,
        max_depth_m: float = 80.0,
        min_confidence: float = 0.40,
        percentile_low: float = 10.0,
        percentile_high: float = 90.0,
        min_valid_pixels: int = 10,
        ):
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m
        self.min_confidence = min_confidence
        self.percentile_low = percentile_low
        self.percentile_high = percentile_high
        self.min_valid_pixels = min_valid_pixels

    def _get_inverse_intrinsics(
        self,
        K: np.ndarray,
        inv_K: Optional[np.ndarray] = None   
    ) -> np.ndarray:
        if inv_K is not None:
            return inv_K.astype(np.float64)
        return np.linalg.inv(K.astype(np.float64))

    def unproject_mask(
            self,
            mask_binary: np.ndarray,
            depth_meters: np.ndarray,
            K: np.ndarray,
            inv_K: Optional[np.ndarray] = None,
            confidence_map: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, float, int]]:

        if mask_binary is None or mask_binary.shape != depth_meters.shape[:2]:
            return None

        v_coords, u_coords = np.where(mask_binary)
        if len(u_coords) < self.min_valid_pixels:
            return None

        z_vals = depth_meters[v_coords, u_coords]

        valid_depth_mask = (
            np.isfinite(z_vals) & (z_vals >= self.min_depth_m) & (z_vals <= self.max_depth_m)
        )

        if np.count_nonzero(valid_depth_mask) < self.min_valid_pixels:
            return None

        u_valid = u_coords[valid_depth_mask]
        v_valid = v_coords[valid_depth_mask]
        z_valid = z_vals[valid_depth_mask]

        if confidence_map is not None:
            conf_valid = confidence_map[v_valid, u_valid]
            high_conf_mask = np.isfinite(conf_valid) & (conf_valid >= self.min_confidence)

            if np.count_nonzero(high_conf_mask) >= self.min_valid_pixels:
                u_valid = u_valid[high_conf_mask]
                v_valid = v_valid[high_conf_mask]
                z_valid = z_valid[high_conf_mask]
                conf_selected = conf_valid[high_conf_mask]

            else:
                conf_selected = conf_valid[np.infinite(conf_valid)]

        else:
            conf_selected = None

        p_low, p_high = np.percentile(z_valid, [self.percentile_low, self.percentile_high])
        inlier_mask = (z_valid >= p_low) & (z_valid <= p_high)

        if np.count_nonzero(inlier_mask) < max(5, self.min_valid_pixels // 2):
            inlier_mask = np.ones_like(z_valid, dtype=bool)

        u_in = u_valid[inlier_mask].astype(np.float64)
        v_in = v_valid[inlier_mask].astype(np.float64)
        z_in = z_valid[inlier_mask].astype(np.float64)

        pixel_hom = np.vstack((u_in, v_in, np.ones_like(u_in)))
        inv_K_64 = self._get_inverse_intrinsics(K, inv_K)

        rays = inv_K_64 @ pixel_hom
        point_3d = (rays * z_in[None, :]).T

        centroid_3d = np.median(point_3d, axis=0).astype(np.float32)

        p5 = np.percentile(point_3d, 5, axis=0)
        p95 = np.percentile(point_3d, 95, axis=0)
        dimensions_3d = np.maximum(p95 - p5, 0.0).astype(np.float32)  

        if conf_selected is not None and len(conf_selected) > 0:
            mean_conf = float(np.mean(conf_selected))
        else:
            mean_conf = 0.85

        return centroid_3d, dimensions_3d, round(mean_conf, 3), int(len(z_in))

    def unproject_detection(self,
                            detection: DetectionResult,
                            depth_meters: np.ndarray,
                            K: np.ndarray,
                            inv_k: Optional[np.ndarray] = None,
                            confidence_map: Optional[np.ndarray] = None,
                            ) -> Optional[Object3DGeometry]:

        result = self.unproject_mask(
            mask_binary=detection.mask_binary,
            depth_meters=depth_meters,
            K=K,
            inv_K=inv_k,
            confidence_map=confidence_map,
        )

        if result is None:
            return None

        centroid_3d, dimensions_3d, depth_conf, num_pts = result
        x_m, y_m, z_m = float(centroid_3d[0]), float(centroid_3d[1]), float(centroid_3d[2])
        euclidean_dist = float(np.linalg.norm(centroid_3d))

        return Object3DGeometry(
            track_id=detection.track_id,
            class_id=detection.class_id,
            class_name=str(detection.class_name),
            detection_confidence=float(detection.confidence),
            centroid_3d=centroid_3d,
            dimensions_3d=dimensions_3d,
            longitudinal_z_m=z_m,
            lateral_x_m=x_m,
            vertical_y_m=y_m,
            euclidean_distance_m=euclidean_dist,
            depth_confidence=depth_conf,
            num_valid_points=num_pts,
        )

    def unproject_frame(
            self,
            detections: List[DetectionResult],
            depth_meters: np.ndarray,
            K: np.ndarray,
            inv_K: Optional[np.ndarray] = None,
            confidence_map: Optional[np.ndarray] = None,
    ) -> List[Object3DGeometry]:

        inv_K_64 = self._get_inverse_intrinsics(K, inv_K)
        objects_3d = List[Object3DGeometry] = []

        for det in detections:
            obj_geom = self.unproject_detection(
                detection=det,
                depth_meters=depth_meters,
                K=K,
                inv_k=inv_K,
                confidence_map=confidence_map,
            )
            if obj_geom is not None:
                objects_3d.append(obj_geom)

        return objects_3d

    @staticmethod
    def project_3d_to_pixel(
        point_3d: np.ndarray,
        K: np.ndarray
    ) -> Optional[Tuple[int, int]]:

        z = float(point_3d[2])
        if z <= 0.1:
            return None

        projected = K.astype(np.float64) @ point_3d.astype(np.float64)
        u = int(round(projected[0] / projected[2]))
        v = int(round(projected[1] / projected[2]))

        return (u, v)
        
        
