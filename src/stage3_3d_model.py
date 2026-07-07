"""
Stage 3: 3D Model Construction
================================
Steps:
  3a. Corner Feature Extraction   – Sobel operator (Gx, Gy) detects horizontal
      and vertical edge strengths; corner strength map computed as |Gx| + |Gy|;
      local maxima selected as vertex candidates.
  3b. Delaunay Triangulation      – SciPy Delaunay on detected corners builds
      the 3D triangular mesh that defines the geometric scene structure.
"""

import os
import logging
import numpy as np
import cv2
from scipy.spatial import Delaunay
from dataclasses import dataclass, field
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


# =============================================================================
# Data classes
# =============================================================================

@dataclass
class Mesh3D:
    """
    Container for a 3D triangular mesh derived from a 2D image.

    Attributes
    ----------
    vertices  : (N, 3) float32 array  – (x, y, z) positions
    triangles : (M, 3) int32 array   – vertex indices for each triangle
    uv_coords : (N, 2) float32 array – normalised UV texture coordinates
    image_shape : (H, W) of the source image
    """
    vertices   : np.ndarray
    triangles  : np.ndarray
    uv_coords  : np.ndarray
    image_shape: Tuple[int, int]

    # Optional attributes populated after rendering
    normals    : Optional[np.ndarray] = field(default=None, repr=False)


# =============================================================================
# 3a. Corner Feature Extraction via Sobel Operator
# =============================================================================

class SobelCornerDetector:
    """
    Detects corner / vertex candidate points using the Sobel operator.

    Algorithm
    ---------
    1.  Apply Sobel convolution kernels Gx and Gy:
            Gx = [[-1, 0, +1], [-2, 0, +2], [-1, 0, +1]]
            Gy = [[-1,-2, -1], [ 0, 0,  0], [+1,+2, +1]]
    2.  Compute gradient magnitude: G = |Gx| + |Gy|  (L1 norm, fast)
    3.  Threshold the magnitude map to keep the strongest edge responses.
    4.  Apply Non-Maximum Suppression (NMS) within a local window so that
        only one representative corner per region is selected.
    5.  Additionally include the four image-corner pixels so that the mesh
        always covers the full image extent.
    """

    # Standard 3×3 Sobel kernels
    GX = np.array([[-1, 0,  1],
                   [-2, 0,  2],
                   [-1, 0,  1]], dtype=np.float32)

    GY = np.array([[-1, -2, -1],
                   [ 0,  0,  0],
                   [ 1,  2,  1]], dtype=np.float32)

    def __init__(self,
                 max_corners: int = 2000,
                 edge_threshold_pct: float = 0.15,
                 min_distance: int = 8,
                 border_margin: int = 4):
        """
        Parameters
        ----------
        max_corners        : upper limit on vertex candidates
        edge_threshold_pct : fraction of peak gradient used as threshold
                             (0.15 = keep top-15 % of edge responses)
        min_distance       : minimum pixel distance between corners (NMS radius)
        border_margin      : pixels from image border to suppress
        """
        self.max_corners        = max_corners
        self.edge_threshold_pct = edge_threshold_pct
        self.min_distance       = min_distance
        self.border_margin      = border_margin

    # ------------------------------------------------------------------
    def _compute_gradient(self, gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (Gx, Gy, magnitude) as float32 arrays."""
        gx  = cv2.filter2D(gray.astype(np.float32), -1, self.GX)
        gy  = cv2.filter2D(gray.astype(np.float32), -1, self.GY)
        mag = np.abs(gx) + np.abs(gy)         # L1 gradient magnitude
        return gx, gy, mag

    # ------------------------------------------------------------------
    def _non_max_suppression(self,
                              mag: np.ndarray,
                              threshold: float) -> np.ndarray:
        """
        Return binary mask of local maxima in `mag` above `threshold`.
        Uses morphological dilation as efficient NMS.
        """
        r      = self.min_distance
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (2 * r + 1, 2 * r + 1))
        dilated = cv2.dilate(mag, kernel)
        # A pixel is a local max if it equals its dilation value AND > threshold
        local_max = (mag == dilated) & (mag > threshold)

        # Suppress border
        m = self.border_margin
        local_max[:m, :]  = False
        local_max[-m:, :] = False
        local_max[:, :m]  = False
        local_max[:, -m:] = False

        return local_max

    # ------------------------------------------------------------------
    def detect(self, sr_image: np.ndarray) -> np.ndarray:
        """
        Detect corner/vertex points in *sr_image*.

        Parameters
        ----------
        sr_image : uint8 grayscale super-resolved image

        Returns
        -------
        corners : (N, 2) int32 array of (col, row) corner pixel coordinates
        """
        gx, gy, mag = self._compute_gradient(sr_image)

        peak      = float(mag.max())
        threshold = peak * self.edge_threshold_pct
        logger.info(
            f"Sobel: peak gradient = {peak:.1f}, "
            f"threshold = {threshold:.1f} "
            f"({self.edge_threshold_pct*100:.0f}% of peak)"
        )

        local_max = self._non_max_suppression(mag, threshold)
        ys, xs    = np.where(local_max)

        # Sort by gradient magnitude (strongest first) and cap
        strengths  = mag[ys, xs]
        order      = np.argsort(-strengths)
        ys, xs     = ys[order[:self.max_corners]], xs[order[:self.max_corners]]
        corners    = np.column_stack([xs, ys]).astype(np.int32)

        # Always include the 4 image corners to bound the mesh
        h, w = sr_image.shape[:2]
        image_corners = np.array([[0, 0], [w - 1, 0],
                                   [0, h - 1], [w - 1, h - 1]],
                                  dtype=np.int32)
        corners = np.unique(np.vstack([image_corners, corners]), axis=0)

        logger.info(f"Detected {len(corners)} corner vertices")
        return corners

    # ------------------------------------------------------------------
    def visualize(self,
                  sr_image: np.ndarray,
                  corners: np.ndarray,
                  output_path: Optional[str] = None) -> np.ndarray:
        """Draw detected corners on the image and optionally save."""
        vis = cv2.cvtColor(sr_image, cv2.COLOR_GRAY2BGR)
        for (x, y) in corners:
            cv2.circle(vis, (int(x), int(y)), 2, (0, 255, 100), -1)
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cv2.imwrite(output_path, vis)
        return vis


# =============================================================================
# 3b. Delaunay Triangulation → 3D Mesh
# =============================================================================

class DelaunayMeshBuilder:
    """
    Constructs a 3D triangular mesh via Delaunay triangulation of corner points.

    The depth (z-coordinate) of each vertex is estimated from the grayscale
    luminance of the SR image, simulating a displacement/height map:
        z(x, y) = depth_scale × (pixel_intensity / 255)

    This gives the mesh a physically plausible 3D relief consistent with
    the image brightness, which is then used for texture mapping and rendering.
    """

    def __init__(self, depth_scale: float = 30.0):
        """
        Parameters
        ----------
        depth_scale : multiplier that converts normalised pixel intensity to
                      world-space depth units.  Increase for more pronounced
                      3D relief, decrease for flatter geometry.
        """
        self.depth_scale = depth_scale

    # ------------------------------------------------------------------
    def build(self,
              sr_image: np.ndarray,
              corners: np.ndarray) -> Mesh3D:
        """
        Build a 3D mesh from a super-resolved image and corner vertices.

        Parameters
        ----------
        sr_image : uint8 grayscale image (used for depth estimation)
        corners  : (N, 2) int32 array of (col, row) UV corner coords

        Returns
        -------
        mesh : Mesh3D with vertices, triangles, UV coords, and normals
        """
        h, w = sr_image.shape[:2]

        # ---- 2D Delaunay triangulation on corner (x,y) positions
        logger.info(f"Running Delaunay triangulation on {len(corners)} corners …")
        tri = Delaunay(corners.astype(np.float64))
        simplices = tri.simplices                        # (M, 3)
        logger.info(f"Triangulation complete: {len(simplices)} triangles")

        # ---- Convert 2D corners to 3D vertices (add depth from luminance)
        xs, ys = corners[:, 0].astype(np.float32), corners[:, 1].astype(np.float32)

        # Clamp indices to valid image coordinates
        xi = np.clip(xs.astype(int), 0, w - 1)
        yi = np.clip(ys.astype(int), 0, h - 1)

        intensities = sr_image[yi, xi].astype(np.float32) / 255.0
        zs          = intensities * self.depth_scale

        vertices = np.column_stack([xs, ys, zs]).astype(np.float32)

        # ---- UV texture coordinates (normalised to [0, 1])
        uv_u   = xs / (w - 1)
        uv_v   = 1.0 - ys / (h - 1)          # flip V so y=0 maps to top
        uv_coords = np.column_stack([uv_u, uv_v]).astype(np.float32)

        mesh = Mesh3D(
            vertices    = vertices,
            triangles   = simplices.astype(np.int32),
            uv_coords   = uv_coords,
            image_shape = (h, w),
        )

        # Compute face normals and store per-vertex smooth normals
        mesh.normals = self._compute_vertex_normals(mesh)

        return mesh

    # ------------------------------------------------------------------
    def _compute_vertex_normals(self, mesh: Mesh3D) -> np.ndarray:
        """
        Compute smooth per-vertex normals by averaging adjacent face normals.
        """
        v  = mesh.vertices           # (N, 3)
        t  = mesh.triangles          # (M, 3)
        N  = len(v)

        # Face normals via cross product of triangle edges
        v0 = v[t[:, 0]]
        v1 = v[t[:, 1]]
        v2 = v[t[:, 2]]
        e1 = v1 - v0
        e2 = v2 - v0
        face_normals = np.cross(e1, e2)               # (M, 3)

        # Normalize face normals
        norms = np.linalg.norm(face_normals, axis=1, keepdims=True) + 1e-8
        face_normals /= norms

        # Accumulate into vertex normals
        vertex_normals = np.zeros((N, 3), dtype=np.float32)
        for i in range(3):
            np.add.at(vertex_normals, t[:, i], face_normals)

        # Normalize vertex normals
        vnorms = np.linalg.norm(vertex_normals, axis=1, keepdims=True) + 1e-8
        vertex_normals /= vnorms

        return vertex_normals.astype(np.float32)


# =============================================================================
# Export helpers
# =============================================================================

def export_obj(mesh: Mesh3D, obj_path: str) -> None:
    """
    Export the mesh to Wavefront OBJ format (with MTL reference for texture).
    The companion MTL file and texture PNG are expected at the same location.
    """
    os.makedirs(os.path.dirname(obj_path), exist_ok=True)
    stem = os.path.splitext(os.path.basename(obj_path))[0]
    mtl_path = os.path.join(os.path.dirname(obj_path), f"{stem}.mtl")

    with open(obj_path, "w") as f:
        f.write("# 3D mesh generated by super_res_3d_project Stage 3\n")
        f.write(f"# Vertices: {len(mesh.vertices)}, "
                f"Triangles: {len(mesh.triangles)}\n")
        f.write(f"mtllib {stem}.mtl\n\n")

        # Vertices
        for v in mesh.vertices:
            f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")

        # Texture coordinates
        f.write("\n")
        for uv in mesh.uv_coords:
            f.write(f"vt {uv[0]:.6f} {uv[1]:.6f}\n")

        # Normals
        if mesh.normals is not None:
            f.write("\n")
            for n in mesh.normals:
                f.write(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n")

        # Faces (1-indexed, v/vt/vn)
        f.write("\nusemtl texture_material\n")
        for tri in mesh.triangles:
            i, j, k = tri[0] + 1, tri[1] + 1, tri[2] + 1
            f.write(f"f {i}/{i}/{i} {j}/{j}/{j} {k}/{k}/{k}\n")

    # Write companion MTL
    with open(mtl_path, "w") as f:
        f.write(f"# Material for {stem}\n")
        f.write("newmtl texture_material\n")
        f.write("Ka 0.2 0.2 0.2\n")
        f.write("Kd 1.0 1.0 1.0\n")
        f.write("Ks 0.3 0.3 0.3\n")
        f.write("Ns 32.0\n")
        f.write(f"map_Kd {stem}_texture.png\n")

    logger.info(f"Mesh exported → {obj_path}")


def export_numpy(mesh: Mesh3D, npz_path: str) -> None:
    """Save mesh data as a compressed NumPy archive."""
    os.makedirs(os.path.dirname(npz_path), exist_ok=True)
    np.savez_compressed(
        npz_path,
        vertices    = mesh.vertices,
        triangles   = mesh.triangles,
        uv_coords   = mesh.uv_coords,
        normals     = mesh.normals if mesh.normals is not None else np.array([]),
        image_shape = np.array(mesh.image_shape),
    )
    logger.info(f"Mesh NumPy archive saved → {npz_path}")


# =============================================================================
# Stage-3 Full Pipeline
# =============================================================================

def build_3d_model(sr_image_path: str,
                   output_dir: str,
                   stem: str = "scene",
                   max_corners: int = 2000,
                   depth_scale: float = 30.0) -> Mesh3D:
    """
    Full Stage-3 pipeline:
      1. Load super-resolved image
      2. Sobel corner detection
      3. Delaunay triangulation → Mesh3D
      4. Export OBJ + NumPy archive

    Parameters
    ----------
    sr_image_path : path to Stage-2 SR output (grayscale PNG)
    output_dir    : directory to write OBJ, MTL, NPZ
    stem          : base filename (without extension)
    max_corners   : Sobel detector corner limit
    depth_scale   : depth exaggeration factor

    Returns
    -------
    mesh : the constructed Mesh3D object
    """
    sr_image = cv2.imread(sr_image_path, cv2.IMREAD_GRAYSCALE)
    if sr_image is None:
        raise FileNotFoundError(
            f"Super-resolved image not found: {sr_image_path}")

    logger.info(f"Stage 3a: Sobel corner detection on {sr_image.shape} image")
    detector = SobelCornerDetector(max_corners=max_corners)
    corners  = detector.detect(sr_image)

    # Save corner visualization
    vis_path = os.path.join(output_dir, f"{stem}_corners.png")
    detector.visualize(sr_image, corners, vis_path)

    logger.info("Stage 3b: Delaunay triangulation")
    builder = DelaunayMeshBuilder(depth_scale=depth_scale)
    mesh    = builder.build(sr_image, corners)

    # Export
    os.makedirs(output_dir, exist_ok=True)
    export_obj(mesh, os.path.join(output_dir, f"{stem}.obj"))
    export_numpy(mesh, os.path.join(output_dir, f"{stem}_mesh.npz"))

    return mesh


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    sr_path    = r"data\processed\0001_sr.png"
    output_dir = r"data\processed\mesh"
    stem       = "scene_0001"

    if len(sys.argv) >= 3:
        sr_path, output_dir = sys.argv[1], sys.argv[2]
    if len(sys.argv) == 4:
        stem = sys.argv[3]

    mesh = build_3d_model(sr_path, output_dir, stem)
    print(
        f"Stage 3 Complete: "
        f"{len(mesh.vertices)} vertices, "
        f"{len(mesh.triangles)} triangles  →  {output_dir}"
    )
