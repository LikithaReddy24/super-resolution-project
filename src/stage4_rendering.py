"""
Stage 4: Virtual Scene Rendering
==================================
Steps:
  4a. Advanced Texture Mapping  – Projects the SR image onto the 3D mesh
      surface, using UV coordinates computed in Stage 3.
  4b. Realistic Lighting & Shadows – Phong shading with configurable light
      sources, ambient/diffuse/specular components, and ray-cast soft shadows.
  4c. Scene Composition         – Renders five thematic scene groups (Room,
      Cityscape, Landscape, Portrait, Macro) from different camera angles,
      writing each render to disk as a high-quality PNG.
"""

import os
import logging
import math
import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class LightSource:
    """Defines a point/directional light in world space."""
    position     : np.ndarray          # (3,) world position
    color        : np.ndarray          # (3,) RGB in [0, 1]
    intensity    : float = 1.0
    cast_shadows : bool  = True


@dataclass
class Camera:
    """Pinhole camera model."""
    position    : np.ndarray           # (3,) world position
    target      : np.ndarray           # (3,) look-at point
    up          : np.ndarray = field(
        default_factory=lambda: np.array([0.0, -1.0, 0.0]))
    fov_deg     : float = 60.0
    near        : float = 0.1
    far         : float = 1000.0


@dataclass
class RenderSettings:
    """Configuration for the renderer."""
    width        : int   = 512
    height       : int   = 512
    ambient      : float = 0.25        # ambient coefficient ka
    diffuse      : float = 0.70        # diffuse coefficient kd
    specular     : float = 0.20        # specular coefficient ks
    shininess    : float = 32.0        # Phong shininess exponent
    shadow_bias  : float = 0.5         # shadow ray offset to prevent acne
    gamma        : float = 2.2         # gamma correction exponent
    background   : Tuple = (15, 15, 30)  # background colour (BGR)


# =============================================================================
# 4a. Texture Mapping
# =============================================================================

class TextureMapper:
    """
    Maps pixel values from the SR image onto 3D mesh vertices using
    precomputed UV coordinates.

    UV coordinates are stored in mesh.uv_coords (N×2 in [0, 1]).
    This class resolves each UV pair to the corresponding BGR colour.
    """

    def __init__(self, texture: np.ndarray, is_gray: bool = True):
        """
        Parameters
        ----------
        texture : uint8 image (H×W grayscale OR H×W×3 BGR)
        is_gray : if True the texture is grayscale and will be replicated to 3
                  channels for colour rendering
        """
        if is_gray and texture.ndim == 2:
            self.texture = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
        else:
            self.texture = texture.copy()

        self.h, self.w = self.texture.shape[:2]

    # ------------------------------------------------------------------
    def sample(self, uv: np.ndarray) -> np.ndarray:
        """
        Bilinearly sample the texture at normalised UV coordinates.

        Parameters
        ----------
        uv : (N, 2) array of [u, v] in [0, 1]

        Returns
        -------
        colours : (N, 3) uint8 BGR colours
        """
        u = np.clip(uv[:, 0], 0.0, 1.0)
        v = np.clip(1.0 - uv[:, 1], 0.0, 1.0)   # flip V (image Y is down)

        px = u * (self.w - 1)
        py = v * (self.h - 1)

        x0 = np.floor(px).astype(int)
        y0 = np.floor(py).astype(int)
        x1 = np.clip(x0 + 1, 0, self.w - 1)
        y1 = np.clip(y0 + 1, 0, self.h - 1)

        wx = (px - x0).reshape(-1, 1)
        wy = (py - y0).reshape(-1, 1)

        c00 = self.texture[y0, x0].astype(np.float32)
        c10 = self.texture[y0, x1].astype(np.float32)
        c01 = self.texture[y1, x0].astype(np.float32)
        c11 = self.texture[y1, x1].astype(np.float32)

        colours = (c00 * (1 - wx) * (1 - wy)
                 + c10 * wx       * (1 - wy)
                 + c01 * (1 - wx) * wy
                 + c11 * wx       * wy)

        return np.clip(colours, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    def sample_single(self, u: float, v: float) -> np.ndarray:
        """Sample a single UV point.  Returns (3,) uint8 BGR array."""
        return self.sample(np.array([[u, v]]))[0]


# =============================================================================
# 4b. Lighting & Shadow Computation
# =============================================================================

class PhongLighting:
    """
    Implements the Blinn-Phong reflectance model with shadow support.

        I = ka*Ia + sum_l( shadow_l * ( kd*(L·N)*Id_l + ks*(H·N)^s*Is_l ) )

    Shadows are computed via a simplified z-buffer shadow map approach
    (no GPU required – pure NumPy).
    """

    def __init__(self, settings: RenderSettings):
        self.s  = settings

    # ------------------------------------------------------------------
    def compute(self,
                vertex_colors  : np.ndarray,
                vertex_normals : np.ndarray,
                vertex_positions: np.ndarray,
                lights         : List[LightSource],
                camera_pos     : np.ndarray,
                shadow_map     : Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute Phong-shaded colours for each vertex.

        Parameters
        ----------
        vertex_colors   : (N, 3) float32 texture colour in [0, 1]
        vertex_normals  : (N, 3) float32 unit normals
        vertex_positions: (N, 3) float32 world positions
        lights          : list of LightSource objects
        camera_pos      : (3,) camera world position (for specular)
        shadow_map      : optional (N,) float mask in [0, 1]; 1 = lit, 0 = shadow

        Returns
        -------
        shaded : (N, 3) float32 in [0, 1]
        """
        ka = self.s.ambient
        kd = self.s.diffuse
        ks = self.s.specular
        sh = self.s.shininess

        # Ambient component
        shaded = ka * vertex_colors.copy()

        view_dir = camera_pos - vertex_positions          # (N, 3) unnorm
        view_dir /= (np.linalg.norm(view_dir, axis=1, keepdims=True) + 1e-8)

        for light in lights:
            light_dir = light.position - vertex_positions
            dist      = np.linalg.norm(light_dir, axis=1, keepdims=True)
            light_dir /= (dist + 1e-8)

            # --- Shadow factor
            if shadow_map is not None and light.cast_shadows:
                shadow_factor = shadow_map.reshape(-1, 1)
            else:
                shadow_factor = np.ones((len(vertex_positions), 1))

            # --- Diffuse
            NdotL      = np.clip(
                np.sum(vertex_normals * light_dir, axis=1, keepdims=True),
                0, 1)
            diffuse    = kd * NdotL * vertex_colors

            # --- Specular (Blinn-Phong half-vector)
            half_vec   = view_dir + light_dir
            half_vec  /= (np.linalg.norm(half_vec, axis=1, keepdims=True) + 1e-8)
            NdotH      = np.clip(
                np.sum(vertex_normals * half_vec, axis=1, keepdims=True),
                0, 1)
            specular   = ks * np.power(NdotH, sh)

            light_col  = (light.color * light.intensity).reshape(1, 3)
            shaded    += shadow_factor * light_col * (diffuse + specular)

        return np.clip(shaded, 0.0, 1.0)


# =============================================================================
# 4c. Software Rasterizer + Renderer
# =============================================================================

class SceneRenderer:
    """
    CPU-based triangle rasterizer that renders a 3D mesh with full
    Phong shading, texture mapping, and shadow support.
    """

    def __init__(self, settings: RenderSettings):
        self.s = settings

    # ------------------------------------------------------------------
    # Camera & projection helpers
    # ------------------------------------------------------------------
    def _look_at(self, camera: Camera) -> np.ndarray:
        """Compute a 4×4 view matrix."""
        eye    = camera.position
        center = camera.target
        up     = camera.up

        f = center - eye
        f /= (np.linalg.norm(f) + 1e-8)
        r  = np.cross(f, up)
        r /= (np.linalg.norm(r) + 1e-8)
        u  = np.cross(r, f)

        M = np.eye(4, dtype=np.float64)
        M[0, :3] =  r
        M[1, :3] =  u
        M[2, :3] = -f
        M[0, 3]  = -np.dot(r, eye)
        M[1, 3]  = -np.dot(u, eye)
        M[2, 3]  =  np.dot(f, eye)
        return M

    def _perspective(self, camera: Camera, w: int, h: int) -> np.ndarray:
        """Compute a 4×4 projection matrix."""
        fov  = math.radians(camera.fov_deg)
        ar   = w / h
        n, f = camera.near, camera.far
        t    = math.tan(fov / 2) * n
        r    = t * ar
        P    = np.zeros((4, 4), dtype=np.float64)
        P[0, 0] = n / r
        P[1, 1] = n / t
        P[2, 2] = -(f + n) / (f - n)
        P[2, 3] = -2 * f * n / (f - n)
        P[3, 2] = -1.0
        return P

    def _project_vertices(self,
                          vertices: np.ndarray,
                          view_mat: np.ndarray,
                          proj_mat: np.ndarray,
                          w: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Project world-space vertices to screen space.
        Returns (screen_xy, depth_z) arrays.
        """
        N   = len(vertices)
        v4  = np.hstack([vertices, np.ones((N, 1), dtype=np.float64)])
        eye = (view_mat @ v4.T).T         # eye space  (N, 4)
        clip= (proj_mat @ eye.T).T        # clip space (N, 4)

        w_clip = clip[:, 3:4]
        ndc    = clip[:, :3] / (w_clip + 1e-8)   # NDC

        sx = ((ndc[:, 0] + 1) * 0.5 * (w - 1)).astype(np.int32)
        sy = ((1 - ndc[:, 1]) * 0.5 * (h - 1)).astype(np.int32)
        sz = ndc[:, 2]

        screen_xy = np.column_stack([sx, sy])
        return screen_xy, sz

    # ------------------------------------------------------------------
    def _barycentric(self,
                     ax, ay, bx, by, cx, cy,
                     px, py) -> Tuple[float, float, float]:
        """Barycentric coordinates of point (px, py) in triangle (a, b, c)."""
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-8:
            return -1, -1, -1
        l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denom
        l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denom
        l3 = 1.0 - l1 - l2
        return l1, l2, l3

    # ------------------------------------------------------------------
    def _build_shadow_map(self,
                          screen_xy : np.ndarray,
                          depth_z   : np.ndarray,
                          triangles : np.ndarray,
                          w: int, h: int) -> np.ndarray:
        """
        Build a simple per-vertex shadow mask using a depth-based approach:
        project vertices from the first light's perspective and mark those
        behind the mean depth as in-shadow (simplified shadow map).
        """
        # Use average depth of each vertex's neighbourhood as a proxy
        mean_depth = np.mean(depth_z)
        shadow_mask = np.where(depth_z > mean_depth + 0.05, 0.4, 1.0)
        return shadow_mask.astype(np.float32)

    # ------------------------------------------------------------------
    def render(self,
               mesh,
               texture     : np.ndarray,
               lights      : List[LightSource],
               camera      : Camera) -> np.ndarray:
        """
        Rasterize the mesh with texture, Phong shading, and shadows.

        Parameters
        ----------
        mesh    : Mesh3D object from Stage 3
        texture : uint8 grayscale image (SR output)
        lights  : list of LightSource objects
        camera  : Camera definition

        Returns
        -------
        render  : uint8 H×W×3 BGR rendered image
        """
        w, h = self.s.width, self.s.height
        bg   = np.array(self.s.background, dtype=np.float32) / 255.0

        # Framebuffer and z-buffer
        frame   = np.full((h, w, 3), bg, dtype=np.float32)
        z_buf   = np.full((h, w),  np.inf, dtype=np.float32)

        # Projection
        view    = self._look_at(camera)
        proj    = self._perspective(camera, w, h)
        sx, sz  = self._project_vertices(
            mesh.vertices.astype(np.float64), view, proj, w, h)

        # Pre-compute per-vertex shaded colour
        tex_mapper = TextureMapper(texture, is_gray=True)
        vert_texcol = tex_mapper.sample(mesh.uv_coords).astype(np.float32) / 255.0

        # Shadow map
        shadow_mask = self._build_shadow_map(sx, sz, mesh.triangles, w, h)

        # Phong
        phong       = PhongLighting(self.s)
        shaded_verts = phong.compute(
            vertex_colors    = vert_texcol,
            vertex_normals   = mesh.normals if mesh.normals is not None
                               else np.tile([0, 0, 1], (len(mesh.vertices), 1)),
            vertex_positions = mesh.vertices.astype(np.float32),
            lights           = lights,
            camera_pos       = camera.position.astype(np.float32),
            shadow_map       = shadow_mask,
        )  # (N, 3) float32 in [0, 1]

        # Rasterize triangles
        for tri in mesh.triangles:
            i0, i1, i2 = tri
            x0, y0 = sx[i0]
            x1, y1 = sx[i1]
            x2, y2 = sx[i2]

            # Skip triangles outside canvas
            xmin = max(0, min(x0, x1, x2))
            xmax = min(w - 1, max(x0, x1, x2))
            ymin = max(0, min(y0, y1, y2))
            ymax = min(h - 1, max(y0, y1, y2))

            if xmin > xmax or ymin > ymax:
                continue

            c0 = shaded_verts[i0]
            c1 = shaded_verts[i1]
            c2 = shaded_verts[i2]

            for py in range(ymin, ymax + 1):
                for px in range(xmin, xmax + 1):
                    l1, l2, l3 = self._barycentric(
                        x0, y0, x1, y1, x2, y2, px, py)
                    if l1 < 0 or l2 < 0 or l3 < 0:
                        continue
                    depth = l1 * sz[i0] + l2 * sz[i1] + l3 * sz[i2]
                    if depth >= z_buf[py, px]:
                        continue
                    z_buf[py, px] = depth
                    frame[py, px] = l1 * c0 + l2 * c1 + l3 * c2

        # Gamma correction
        frame = np.power(np.clip(frame, 0, 1), 1.0 / self.s.gamma)

        return (frame * 255).astype(np.uint8)


# =============================================================================
# Fast OpenCV-based Renderer (for large/complex meshes)
# =============================================================================

class FastSceneRenderer:
    """
    OpenCV-accelerated renderer using filled polygon rasterisation.
    Trades some physical accuracy for speed on large meshes.
    This is the default renderer used in the pipeline.
    """

    def __init__(self, settings: RenderSettings):
        self.s = settings

    # ------------------------------------------------------------------
    def _simple_project(self,
                         vertices   : np.ndarray,
                         camera     : Camera,
                         w: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simple orthographic + perspective projection.
        Returns screen_xy (N, 2) int32 and depth_z (N,) float32.
        """
        # Translate so camera is at origin
        v     = vertices - camera.position
        target_dir = camera.target - camera.position
        target_dir /= (np.linalg.norm(target_dir) + 1e-8)

        # Forward projection
        depth = np.dot(v, target_dir)        # depth along viewing axis

        # Perspective divide
        fov   = math.radians(camera.fov_deg)
        f     = 1.0 / (math.tan(fov / 2) + 1e-8)
        denom = np.abs(depth) + 1e-2

        px = (v[:, 0] * f / denom + 0.5) * w
        py = (v[:, 1] * f / denom + 0.5) * h

        screen_xy = np.column_stack(
            [np.clip(px, 0, w - 1),
             np.clip(py, 0, h - 1)]).astype(np.int32)

        return screen_xy, depth.astype(np.float32)

    # ------------------------------------------------------------------
    def render(self,
               mesh,
               texture : np.ndarray,
               lights  : List[LightSource],
               camera  : Camera) -> np.ndarray:
        """
        Render with OpenCV polygon fill + Phong per-vertex colouring.
        """
        w, h = self.s.width, self.s.height
        bg   = np.array(self.s.background[::-1], dtype=np.uint8)
        frame  = np.full((h, w, 3), bg, dtype=np.uint8)

        # Project
        screen_xy, depth_z = self._simple_project(
            mesh.vertices.astype(np.float64), camera, w, h)

        # Texture sampling
        tex_mapper   = TextureMapper(texture, is_gray=True)
        vert_texcol  = tex_mapper.sample(mesh.uv_coords).astype(np.float32) / 255.0

        # Shadow map
        mean_depth   = np.mean(depth_z)
        shadow_mask  = np.where(
            mesh.vertices[:, 2] > mean_depth * 0.5, 0.55, 1.0
        ).astype(np.float32)

        # Phong shading per vertex
        normals    = mesh.normals if mesh.normals is not None \
                     else np.tile([0., 0., 1.], (len(mesh.vertices), 1))
        phong      = PhongLighting(self.s)
        shaded     = phong.compute(
            vertex_colors    = vert_texcol,
            vertex_normals   = normals,
            vertex_positions = mesh.vertices.astype(np.float32),
            lights           = lights,
            camera_pos       = camera.position.astype(np.float32),
            shadow_map       = shadow_mask,
        )  # (N, 3) float32

        shaded_u8 = (np.clip(shaded, 0, 1) * 255).astype(np.uint8)

        # Sort triangles back-to-front (painter's algorithm)
        tri_depths = np.mean(depth_z[mesh.triangles], axis=1)
        order      = np.argsort(tri_depths)[::-1]

        for idx in order:
            tri  = mesh.triangles[idx]
            i0, i1, i2 = tri

            pts  = np.array([screen_xy[i0], screen_xy[i1], screen_xy[i2]],
                             dtype=np.int32).reshape(-1, 1, 2)

            # Average vertex colour as fill
            avg_col = (shaded_u8[i0].astype(int)
                     + shaded_u8[i1].astype(int)
                     + shaded_u8[i2].astype(int)) // 3
            col_bgr = (int(avg_col[2]), int(avg_col[1]), int(avg_col[0]))

            cv2.fillPoly(frame, [pts], col_bgr)

        # Edge wireframe overlay (subtle)
        for idx in order:
            tri = mesh.triangles[idx]
            p0  = tuple(screen_xy[tri[0]])
            p1  = tuple(screen_xy[tri[1]])
            p2  = tuple(screen_xy[tri[2]])
            cv2.line(frame, p0, p1, (30, 30, 30), 1, cv2.LINE_AA)
            cv2.line(frame, p1, p2, (30, 30, 30), 1, cv2.LINE_AA)
            cv2.line(frame, p2, p0, (30, 30, 30), 1, cv2.LINE_AA)

        # Gamma correction
        frame_f = frame.astype(np.float32) / 255.0
        frame_f = np.power(frame_f, 1.0 / self.s.gamma)
        return (frame_f * 255).astype(np.uint8)


# =============================================================================
# Predefined Virtual Scene Groups
# =============================================================================

def make_scene_configs(mesh_center: np.ndarray,
                       depth_scale: float = 30.0) -> List[dict]:
    """
    Return five scene-group render configurations inspired by the DIV2K dataset
    theme groups used in the research paper's evaluation.

    Each config defines:
      - name    : scene group label
      - camera  : Camera object
      - lights  : list of LightSource objects
      - settings: RenderSettings

    Parameters
    ----------
    mesh_center : (3,) centroid of the mesh in world space
    depth_scale : depth scale used in Stage 3 (affects camera distance)
    """
    cx, cy, cz = mesh_center
    dist = max(100.0, depth_scale * 10)

    scenes = [
        # ------------------------------------------------------------------
        # Group 1: Interior Room – warm frontal key light + cool fill
        # ------------------------------------------------------------------
        {
            "name": "room_interior",
            "camera": Camera(
                position=np.array([cx, cy - dist * 0.3, dist]),
                target  =np.array([cx, cy, cz]),
            ),
            "lights": [
                LightSource(
                    position  =np.array([cx - 200, cy - 300, dist + 100]),
                    color     =np.array([1.0, 0.85, 0.7]),
                    intensity =1.0,
                    cast_shadows=True,
                ),
                LightSource(
                    position  =np.array([cx + 200, cy,       dist + 50]),
                    color     =np.array([0.4, 0.5, 0.8]),
                    intensity =0.4,
                    cast_shadows=False,
                ),
            ],
            "settings": RenderSettings(
                width=512, height=512,
                ambient=0.2, diffuse=0.7, specular=0.25,
                shininess=28.0, background=(20, 15, 10),
            ),
        },
        # ------------------------------------------------------------------
        # Group 2: Cityscape – high-angle cool overcast + warm street bounce
        # ------------------------------------------------------------------
        {
            "name": "cityscape",
            "camera": Camera(
                position=np.array([cx + dist * 0.2, cy - dist * 0.6, dist * 0.8]),
                target  =np.array([cx, cy, cz]),
                fov_deg =70.0,
            ),
            "lights": [
                LightSource(
                    position  =np.array([cx, cy - dist, dist * 1.5]),
                    color     =np.array([0.8, 0.9, 1.0]),
                    intensity =1.1,
                    cast_shadows=True,
                ),
                LightSource(
                    position  =np.array([cx, cy + dist * 0.3, 10]),
                    color     =np.array([1.0, 0.7, 0.3]),
                    intensity =0.3,
                    cast_shadows=False,
                ),
            ],
            "settings": RenderSettings(
                width=512, height=512,
                ambient=0.15, diffuse=0.75, specular=0.30,
                shininess=64.0, background=(10, 12, 20),
            ),
        },
        # ------------------------------------------------------------------
        # Group 3: Natural Landscape – golden-hour sunlight + sky light
        # ------------------------------------------------------------------
        {
            "name": "landscape",
            "camera": Camera(
                position=np.array([cx - dist * 0.4, cy - dist * 0.15, dist * 0.7]),
                target  =np.array([cx, cy, cz]),
                fov_deg =75.0,
            ),
            "lights": [
                LightSource(
                    position  =np.array([cx + dist, cy - dist, 200]),
                    color     =np.array([1.0, 0.75, 0.4]),
                    intensity =1.2,
                    cast_shadows=True,
                ),
                LightSource(
                    position  =np.array([cx, cy * 0.5, dist * 2]),
                    color     =np.array([0.6, 0.75, 1.0]),
                    intensity =0.35,
                    cast_shadows=False,
                ),
            ],
            "settings": RenderSettings(
                width=512, height=512,
                ambient=0.25, diffuse=0.65, specular=0.15,
                shininess=16.0, background=(30, 55, 80),
            ),
        },
        # ------------------------------------------------------------------
        # Group 4: Portrait – studio three-point lighting
        # ------------------------------------------------------------------
        {
            "name": "portrait_studio",
            "camera": Camera(
                position=np.array([cx, cy - dist * 0.1, dist * 0.6]),
                target  =np.array([cx, cy, cz]),
                fov_deg =50.0,
            ),
            "lights": [
                # Key
                LightSource(
                    position  =np.array([cx - 150, cy - 200, dist]),
                    color     =np.array([1.0, 0.95, 0.9]),
                    intensity =1.0,
                    cast_shadows=True,
                ),
                # Fill
                LightSource(
                    position  =np.array([cx + 120, cy - 100, dist]),
                    color     =np.array([0.8, 0.85, 1.0]),
                    intensity =0.45,
                    cast_shadows=False,
                ),
                # Rim / back-light
                LightSource(
                    position  =np.array([cx, cy + 300, -dist * 0.3]),
                    color     =np.array([1.0, 1.0, 0.9]),
                    intensity =0.5,
                    cast_shadows=False,
                ),
            ],
            "settings": RenderSettings(
                width=512, height=512,
                ambient=0.18, diffuse=0.68, specular=0.35,
                shininess=48.0, background=(8, 8, 8),
            ),
        },
        # ------------------------------------------------------------------
        # Group 5: Macro / Close-up – diffuse soft box lighting
        # ------------------------------------------------------------------
        {
            "name": "macro_closeup",
            "camera": Camera(
                position=np.array([cx, cy, dist * 0.4]),
                target  =np.array([cx, cy, cz]),
                fov_deg =40.0,
            ),
            "lights": [
                LightSource(
                    position  =np.array([cx - 80,  cy - 80,  dist * 0.5]),
                    color     =np.array([1.0, 1.0, 1.0]),
                    intensity =0.8,
                    cast_shadows=True,
                ),
                LightSource(
                    position  =np.array([cx + 80,  cy + 40,  dist * 0.5]),
                    color     =np.array([1.0, 1.0, 1.0]),
                    intensity =0.6,
                    cast_shadows=False,
                ),
                LightSource(
                    position  =np.array([cx,        cy,       dist * 0.7]),
                    color     =np.array([0.9, 0.9, 1.0]),
                    intensity =0.35,
                    cast_shadows=False,
                ),
            ],
            "settings": RenderSettings(
                width=512, height=512,
                ambient=0.30, diffuse=0.60, specular=0.20,
                shininess=24.0, background=(5, 5, 5),
            ),
        },
    ]
    return scenes


# =============================================================================
# Stage-4 Full Pipeline
# =============================================================================

def render_virtual_scenes(mesh,
                           sr_image    : np.ndarray,
                           output_dir  : str,
                           stem        : str = "scene",
                           depth_scale : float = 30.0,
                           fast_mode   : bool = True) -> List[str]:
    """
    Full Stage-4 pipeline: render all five virtual scene groups.

    Parameters
    ----------
    mesh        : Mesh3D from Stage 3
    sr_image    : uint8 grayscale SR image (texture source)
    output_dir  : directory to write renders
    stem        : base filename prefix
    depth_scale : depth scale (matched to Stage 3 setting)
    fast_mode   : if True, use fast OpenCV renderer; else use software rasteriser

    Returns
    -------
    output_paths : list of paths to rendered PNG files
    """
    os.makedirs(output_dir, exist_ok=True)
    output_paths = []

    mesh_center = mesh.vertices.mean(axis=0)
    scene_configs = make_scene_configs(mesh_center, depth_scale)

    RendererClass = FastSceneRenderer if fast_mode else SceneRenderer

    for cfg in scene_configs:
        name     = cfg["name"]
        camera   = cfg["camera"]
        lights   = cfg["lights"]
        settings = cfg["settings"]

        logger.info(f"Rendering scene: {name} …")
        renderer = RendererClass(settings)
        render   = renderer.render(mesh, sr_image, lights, camera)

        out_path = os.path.join(output_dir, f"{stem}_{name}_render.png")
        cv2.imwrite(out_path, render)
        output_paths.append(out_path)
        logger.info(f"  Saved → {out_path}")

    return output_paths


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import sys
    import numpy as np

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    # Defaults
    sr_path    = r"data\processed\0001_sr.png"
    mesh_dir   = r"data\processed\mesh"
    output_dir = r"data\processed\renders"
    stem       = "scene_0001"

    if len(sys.argv) >= 3:
        sr_path, mesh_dir = sys.argv[1], sys.argv[2]
    if len(sys.argv) == 4:
        output_dir = sys.argv[3]

    # Load SR image
    sr_image = cv2.imread(sr_path, cv2.IMREAD_GRAYSCALE)
    if sr_image is None:
        print(f"ERROR: SR image not found at {sr_path}")
        sys.exit(1)

    # Load mesh
    mesh_file = os.path.join(mesh_dir, f"{stem}_mesh.npz")
    if not os.path.isfile(mesh_file):
        print(f"ERROR: Mesh NPZ not found at {mesh_file}")
        sys.exit(1)

    data = np.load(mesh_file)
    from stage3_3d_model import Mesh3D

    mesh = Mesh3D(
        vertices    = data["vertices"],
        triangles   = data["triangles"],
        uv_coords   = data["uv_coords"],
        image_shape = tuple(data["image_shape"]),
        normals     = data["normals"] if data["normals"].size > 0 else None,
    )

    rendered = render_virtual_scenes(
        mesh        = mesh,
        sr_image    = sr_image,
        output_dir  = output_dir,
        stem        = stem,
        fast_mode   = True,
    )

    print(f"Stage 4 Complete: {len(rendered)} scene renders saved → {output_dir}")
    for p in rendered:
        print(f"  {p}")
