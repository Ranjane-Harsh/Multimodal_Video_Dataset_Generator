from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
import numpy as np
from unprojector import Object3DGeometry

@dataclass
class CorridorStatus:
    zone: str                         # "PRIMARY_IMMEDIATE", "PRIMARY_HORIZON", "LATERAL_ZONE", or "OUT_OF_CORRIDOR"
    in_primary_corridor: bool         # True if inside direct ego lane [-1.6m, +1.6m]
    in_lateral_zone: bool             # True if inside cut-in/turn zone (1.6m, 3.5m]
    in_immediate_zone: bool           # True if longitudinally inside bumper proximity (Z <= 5.0m)
    lateral_side: str                 # "CENTER", "LEFT", or "RIGHT"
    lateral_offset_m: float           # Signed lateral X coordinate in meters (+right, -left)
    longitudinal_z_m: float           
    distance_to_primary_edge_m: float

class TwoZoneMetricCorridor:
    def __init__(
            self,
            primary_half_width_m: float = 1.6,
            lateral_half_width_m: float = 3.5,
            immediate_zone_m: float = 5.0,
            horizon_zone_m: float = 35.0,
            min_z_m: float = 0.3
            ):
        if lateral_half_width_m < primary_half_width_m:
            raise ValueError("lateral_half_width_m must be >= primary_half_width_m")

        self.primary_half_width_m = float(primary_half_width_m)
        self.lateral_half_width_m = float(lateral_half_width_m)
        self.immediate_zone_m = float(immediate_zone_m)
        self.horizon_zone_m = float(horizon_zone_m)
        self.min_z_m = float(min_z_m)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "TwoZoneMetricCorridor":
        c_cfg = config.get("corridor", {})
        return cls(
            primary_half_width_m=float(c_cfg.get("primary_half_width_m", 1.6)),
            lateral_half_width_m=float(c_cfg.get("lateral_half_width_m", 3.5)),
            immediate_zone_m=float(c_cfg.get("immediate_zone_m", 5.0)),
            horizon_zone_m=float(c_cfg.get("horizon_zone_m", 35.0)),
        )

    def evaluate_point(self, x_m: float, z_m: float) -> CorridorStatus:
        if x_m < -0.3:
            lateral_side = "LEFT"
        elif x_m > 0.3:
            lateral_side = "RIGHT"
        else:
            lateral_side = "CENTER"

        abs_x = abs(float(x_m))
        z_val = float(z_m)
        dist_to_edge = max(0.0, abs_x - self.primary_half_width_m)

        if z_val < self.min_z_m or z_val > self.horizon_zone_m:
            return CorridorStatus(
                zone="OUT_OF_CORRIDOR",
                in_primary_corridor=False,
                in_lateral_zone=False,
                in_immediate_zone=False,
                lateral_side=lateral_side,
                lateral_offset_m=round(float(x_m), 3),
                longitudinal_z_m=round(z_val, 3),
                distance_to_primary_edge_m=round(dist_to_edge, 3),
            )

        in_immediate = z_val <= self.immediate_zone_m

        # 2. Primary Corridor check: direct ego trajectory [-1.6m, +1.6m]
        if abs_x <= self.primary_half_width_m:
            zone_label = "PRIMARY_IMMEDIATE" if in_immediate else "PRIMARY_HORIZON"
            return CorridorStatus(
                zone=zone_label,
                in_primary_corridor=True,
                in_lateral_zone=False,
                in_immediate_zone=in_immediate,
                lateral_side=lateral_side,
                lateral_offset_m=round(float(x_m), 3),
                longitudinal_z_m=round(z_val, 3),
                distance_to_primary_edge_m=0.0,
            )

        # 3. Lateral Turn / Cut-In Zone check: adjacent monitoring band (1.6m, 3.5m]
        if abs_x <= self.lateral_half_width_m:
            return CorridorStatus(
                zone="LATERAL_ZONE",
                in_primary_corridor=False,
                in_lateral_zone=True,
                in_immediate_zone=in_immediate,
                lateral_side=lateral_side,
                lateral_offset_m=round(float(x_m), 3),
                longitudinal_z_m=round(z_val, 3),
                distance_to_primary_edge_m=round(dist_to_edge, 3),
            )

        # 4. Outside both primary and lateral safety zones
        return CorridorStatus(
            zone="OUT_OF_CORRIDOR",
            in_primary_corridor=False,
            in_lateral_zone=False,
            in_immediate_zone=False,
            lateral_side=lateral_side,
            lateral_offset_m=round(float(x_m), 3),
            longitudinal_z_m=round(z_val, 3),
            distance_to_primary_edge_m=round(dist_to_edge, 3),
        )

    def evaluate_object(self, obj_3d: Object3DGeometry) -> CorridorStatus:
        return self.evaluate_object(
            x_m = obj_3d.lateral_x_m,
            z_m= obj_3d.longitudinal_z_m,
        )

    def project_corridor_to_image(
            self,
            K: np.ndarray,
            camera_height_m: float = 1.55,
            start_z_m: float = 3.0,
            num_steps: int = 20,
    ) -> Dict[str, np.ndarray]:
        z_samples = np.linspace(start_z_m, self.horizon_zone_m, num_steps)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        def _project_line(x_const: float, z_arr: np.ndarray) -> np.ndarray:
            """Helper to project a constant-X ground line across sampled Z distances."""
            u_arr = fx * (x_const / z_arr) + cx
            v_arr = fy * (camera_height_m / z_arr) + cy
            return np.column_stack((u_arr, v_arr)).astype(np.int32)

        # Project the horizontal immediate bumper threshold bar across primary width at Z = immediate_zone_m
        x_bar = np.linspace(-self.primary_half_width_m, self.primary_half_width_m, 2)
        u_bar = fx * (x_bar / self.immediate_zone_m) + cx
        v_bar = np.full_like(u_bar, fy * (camera_height_m / self.immediate_zone_m) + cy)
        immediate_bar = np.column_stack((u_bar, v_bar)).astype(np.int32)

        return {
            "primary_left": _project_line(-self.primary_half_width_m, z_samples),
            "primary_right": _project_line(self.primary_half_width_m, z_samples),
            "lateral_left": _project_line(-self.lateral_half_width_m, z_samples),
            "lateral_right": _project_line(self.lateral_half_width_m, z_samples),
            "immediate_bar": immediate_bar,
        }
