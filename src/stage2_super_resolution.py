"""
Stage 2: Super-Resolution Restoration
=======================================
Sub-stages:
  2a. Generalized Huber-MRF Image Modeling  – iterative regularisation for
      noise suppression and edge preservation before the SR network.
  2b. ESRGAN Deep Learning Synthesis         – RRDB network upscales the
      regularised image by 4x, reconstructing high-frequency textures.
"""

import os
import logging
import numpy as np
import cv2
import torch

logger = logging.getLogger(__name__)


# =============================================================================
# 2a. Generalized Huber-MRF Regularisation
# =============================================================================

class GeneralizedHuberMRF:
    """
    Generalized Huber Markov Random Field (GH-MRF) image regularizer.

    The Huber potential function transitions smoothly between an L2 penalty
    (for small gradients / noise) and an L1 penalty (for large gradients /
    edges), giving robust edge-preserving noise suppression:

        ρ(x) = x²            if |x| <= δ   (quadratic, smooth region)
               δ(2|x| - δ)   if |x| >  δ   (linear,    edge region)

    Minimization is performed via iterative Gauss-Seidel / IRLS updates.
    """

    def __init__(self,
                 delta: float = 10.0,
                 lambda_reg: float = 0.15,
                 n_iters: int = 20):
        """
        Parameters
        ----------
        delta      : Huber transition threshold (controls edge sensitivity)
        lambda_reg : regularisation strength (higher → smoother)
        n_iters    : number of iterative update steps
        """
        self.delta = delta
        self.lambda_reg = lambda_reg
        self.n_iters = n_iters

    # ------------------------------------------------------------------
    def _huber_weight(self, diff: np.ndarray) -> np.ndarray:
        """Per-pixel IRLS weight for Huber penalty.
        w(d) = 1           if |d| <= delta   (quadratic region)
               delta/|d|   if |d| >  delta   (linear region)
        """
        abs_diff = np.abs(diff) + 1e-8
        w = np.where(abs_diff <= self.delta,
                     np.ones_like(abs_diff),
                     self.delta / abs_diff)
        return w

    # ------------------------------------------------------------------
    def _compute_neighbours(self, u: np.ndarray) -> tuple:
        """Return 4-connected neighbour shifted arrays with edge reflection."""
        u_up    = np.roll(u, -1, axis=0)
        u_down  = np.roll(u,  1, axis=0)
        u_left  = np.roll(u, -1, axis=1)
        u_right = np.roll(u,  1, axis=1)

        # Clamp boundary (reflect)
        u_up[-1, :]   = u[-1, :]
        u_down[0, :]  = u[0, :]
        u_left[:, -1] = u[:, -1]
        u_right[:, 0] = u[:, 0]

        return u_up, u_down, u_left, u_right

    # ------------------------------------------------------------------
    def regularize(self, observed: np.ndarray) -> np.ndarray:
        """
        Apply GH-MRF regularisation to a grayscale uint8 image.

        Parameters
        ----------
        observed : uint8 grayscale image

        Returns
        -------
        u_out : uint8 regularised image
        """
        u = observed.astype(np.float64) / 255.0
        f = u.copy()           # data fidelity term (observed)
        lam = self.lambda_reg

        for iteration in range(self.n_iters):
            u_up, u_down, u_left, u_right = self._compute_neighbours(u)

            # Compute IRLS weights for each MRF clique
            w_up    = self._huber_weight(u - u_up)
            w_down  = self._huber_weight(u - u_down)
            w_left  = self._huber_weight(u - u_left)
            w_right = self._huber_weight(u - u_right)

            # Weighted sum of neighbours
            numerator   = (f
                           + lam * (w_up    * u_up
                                  + w_down  * u_down
                                  + w_left  * u_left
                                  + w_right * u_right))
            denominator = 1.0 + lam * (w_up + w_down + w_left + w_right)

            u_new = numerator / denominator

            # Convergence check
            delta_u = np.max(np.abs(u_new - u))
            u = u_new
            if delta_u < 1e-5:
                logger.debug(f"GH-MRF converged at iteration {iteration+1}")
                break

        u_out = np.clip(u * 255.0, 0, 255).astype(np.uint8)
        return u_out


# =============================================================================
# 2b. ESRGAN – RRDB Network
# =============================================================================

class ResidualDenseBlock(torch.nn.Module):
    """
    Residual Dense Block (RDB) as used in RRDB networks.
    Each dense block has `num_feat` feature channels with `num_grow_ch`
    growth channels per dense connection.
    """

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        ch = num_feat
        gc = num_grow_ch
        self.conv1 = torch.nn.Conv2d(ch,          gc, 3, 1, 1)
        self.conv2 = torch.nn.Conv2d(ch + gc,     gc, 3, 1, 1)
        self.conv3 = torch.nn.Conv2d(ch + 2 * gc, gc, 3, 1, 1)
        self.conv4 = torch.nn.Conv2d(ch + 3 * gc, gc, 3, 1, 1)
        self.conv5 = torch.nn.Conv2d(ch + 4 * gc, ch, 3, 1, 1)
        self.act   = torch.nn.LeakyReLU(0.2, inplace=True)

        # init weights
        for layer in [self.conv1, self.conv2, self.conv3,
                      self.conv4, self.conv5]:
            torch.nn.init.kaiming_normal_(layer.weight)
            layer.weight.data *= 0.1

    def forward(self, x):
        x1 = self.act(self.conv1(x))
        x2 = self.act(self.conv2(torch.cat([x, x1], dim=1)))
        x3 = self.act(self.conv3(torch.cat([x, x1, x2], dim=1)))
        x4 = self.act(self.conv4(torch.cat([x, x1, x2, x3], dim=1)))
        x5 = self.conv5(torch.cat([x, x1, x2, x3, x4], dim=1))
        return x5 * 0.2 + x


class RRDB(torch.nn.Module):
    """Residual in Residual Dense Block (RRDB)."""

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(torch.nn.Module):
    """
    ESRGAN generator: RRDBNet
    Architecture exactly matches the published basicsr/Real-ESRGAN checkpoint
    (RealESRGAN_x4plus.pth) so weights can be loaded with strict=True.

    - in_nc  : input channels  (3 for the official RGB checkpoint)
    - out_nc : output channels (3 for the official RGB checkpoint)
    - nf     : number of feature maps (64)
    - nb     : number of RRDB blocks  (23)
    - scale  : upscale factor (4 = 2 × nearest-neighbour stages)
    """

    def __init__(self,
                 in_nc: int = 3,
                 out_nc: int = 3,
                 nf: int = 64,
                 nb: int = 23,
                 scale: int = 4,
                 num_grow_ch: int = 32):
        super().__init__()
        self.scale = scale

        self.conv_first = torch.nn.Conv2d(in_nc, nf, 3, 1, 1)

        # Trunk: nb RRDB blocks  ── named 'body' to match checkpoint keys
        self.body      = torch.nn.Sequential(*[RRDB(nf, num_grow_ch) for _ in range(nb)])
        self.conv_body = torch.nn.Conv2d(nf, nf, 3, 1, 1)

        # Upsampling: nearest-neighbour × 2 per stage (matches basicsr)
        n_up = int(np.log2(scale))         # 2 for scale=4
        up_layers = []
        for _ in range(n_up):
            up_layers += [
                torch.nn.Upsample(scale_factor=2, mode='nearest'),
                torch.nn.Conv2d(nf, nf, 3, 1, 1),
                torch.nn.LeakyReLU(0.2, inplace=True),
            ]
        self.upsampler = torch.nn.Sequential(*up_layers)

        self.conv_hr   = torch.nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = torch.nn.Conv2d(nf, out_nc, 3, 1, 1)
        self.lrelu     = torch.nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        fea   = self.conv_first(x)
        trunk = self.conv_body(self.body(fea))
        fea   = fea + trunk
        fea   = self.upsampler(fea)
        out   = self.conv_last(self.lrelu(self.conv_hr(fea)))
        return out

    # Keep old attribute aliases so existing code doesn't break
    @property
    def RRDB_trunk(self):  return self.body
    @property
    def trunk_conv(self):  return self.conv_body
    @property
    def HRconv(self):      return self.conv_hr




# =============================================================================
# ESRGAN Inference Engine
# =============================================================================

class ESRGANSuperResolver:
    """
    Wraps the RRDB network for single-image super-resolution inference.

    If a pre-trained weights file is available at `weights_path` it will be
    loaded. Otherwise the network runs with random weights (for structural
    demonstration – replace with real weights for production quality).
    """

    WEIGHTS_URL = (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/"
        "v0.1.0/RealESRGAN_x4plus.pth"
    )

    def __init__(self,
                 weights_path: str = "models/RealESRGAN_x4plus.pth",
                 device: str = "auto",
                 scale: int = 4,
                 nb: int = 23,
                 tile_size: int = 256,
                 tile_pad: int = 10):
        """
        Parameters
        ----------
        weights_path : path to pre-trained RRDB weights (.pth file)
        device       : 'cuda', 'cpu', or 'auto' (auto-detects GPU)
        scale        : upscale factor (4)
        nb           : number of RRDB blocks  (23 for standard ESRGAN)
        tile_size    : tile size for tiled inference (saves VRAM)
        tile_pad     : padding overlap between tiles
        """
        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.scale     = scale
        self.tile_size = tile_size
        self.tile_pad  = tile_pad

        # Detect whether the checkpoint is 3-channel (RGB) or 1-channel.
        # The published RealESRGAN_x4plus.pth uses 3-channel IO, so we
        # build the model to exactly match checkpoint dimensions and convert
        # grayscale <-> RGB at the boundary.
        ckpt_channels = self._peek_channels(weights_path)
        self.rgb_mode = (ckpt_channels == 3)
        in_nc = out_nc = ckpt_channels

        self.model = RRDBNet(in_nc=in_nc, out_nc=out_nc, nf=64,
                             nb=nb, scale=scale, num_grow_ch=32)

        if not os.path.isfile(weights_path):
            self._download_weights(weights_path)

        if os.path.isfile(weights_path):
            logger.info(f"Loading ESRGAN weights from {weights_path} "
                        f"(in_nc={in_nc}, out_nc={out_nc})")
            state_dict = torch.load(weights_path,
                                    map_location=self.device,
                                    weights_only=False)
            if "params_ema" in state_dict:
                state_dict = state_dict["params_ema"]
            elif "params" in state_dict:
                state_dict = state_dict["params"]
            # Remap basicsr-style keys → our RRDBNet attribute names
            state_dict = self._remap_state_dict(state_dict)
            self.model.load_state_dict(state_dict, strict=True)
            logger.info("Weights loaded successfully.")
        else:
            logger.warning(
                f"Weights not found at '{weights_path}' after download attempt. "
                "Running with random weights (low quality)."
            )

        self.model.to(self.device).eval()

    # ------------------------------------------------------------------
    def _peek_channels(self, weights_path: str) -> int:
        """Peek at conv_first.weight in checkpoint to determine in_nc."""
        if not os.path.isfile(weights_path):
            return 3          # Default to 3 (RGB) for standard Real-ESRGAN
        try:
            sd = torch.load(weights_path, map_location="cpu",
                            weights_only=False)
            if "params_ema" in sd:
                sd = sd["params_ema"]
            elif "params" in sd:
                sd = sd["params"]
            w = sd.get("conv_first.weight", None)
            if w is not None:
                return int(w.shape[1])   # (out_ch, in_ch, kH, kW)
        except Exception:
            pass
        return 1

    # ------------------------------------------------------------------
    def _download_weights(self, path: str):
        """Auto-download the 64MB ESRGAN weights if missing."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        logger.info("Downloading ESRGAN weights (63.9 MB)... ")
        try:
            import urllib.request
            urllib.request.urlretrieve(self.WEIGHTS_URL, path)
            logger.info("Download complete.")
        except Exception as e:
            logger.error(f"Download failed: {e}")

    # ------------------------------------------------------------------
    @staticmethod
    def _remap_state_dict(sd: dict) -> dict:
        """
        Remap the two upsampler conv keys from checkpoint naming
        (conv_up1, conv_up2) to our Sequential indices.

        Our upsampler = Sequential(
            [0] Upsample, [1] Conv2d, [2] LeakyReLU,   <- stage 1
            [3] Upsample, [4] Conv2d, [5] LeakyReLU,   <- stage 2
        )
        Checkpoint keys: conv_up1.* -> upsampler.1.*
                         conv_up2.* -> upsampler.4.*
        All other keys match directly.
        """
        remap = {}
        for k, v in sd.items():
            if k.startswith("conv_up1."):
                remap["upsampler.1." + k[len("conv_up1."):]] = v
            elif k.startswith("conv_up2."):
                remap["upsampler.4." + k[len("conv_up2."):]] = v
            else:
                remap[k] = v
        return remap



    # ------------------------------------------------------------------
    def _preprocess(self, gray: np.ndarray) -> torch.Tensor:
        """uint8 H×W → float32 1×C×H×W tensor in [0,1].
        If rgb_mode, replicate the grayscale channel to 3-ch (the model
        expects RGB input; a uniform grey image is equivalent).
        """
        img = gray.astype(np.float32) / 255.0
        if self.rgb_mode:
            # Stack H×W  →  3×H×W  →  1×3×H×W
            img_3ch = np.stack([img, img, img], axis=0)   # (3, H, W)
            tensor  = torch.from_numpy(img_3ch).unsqueeze(0)
        else:
            tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)
        return tensor.to(self.device)

    # ------------------------------------------------------------------
    def _postprocess(self, tensor: torch.Tensor) -> np.ndarray:
        """float32 1×C×H×W tensor → uint8 H×W numpy array.
        If rgb_mode, converts 3-ch RGB → grayscale with BT.601 weights.
        """
        out = tensor.data.squeeze().cpu().numpy()  # (C, H, W) or (H, W)
        if out.ndim == 3:
            if out.shape[0] == 3:
                # RGB → grayscale: Y = 0.2989R + 0.5870G + 0.1140B
                out = (0.2989 * out[0] + 0.5870 * out[1] + 0.1140 * out[2])
            elif out.shape[0] == 1:
                # Squeeze the single channel dimension if it survived
                out = out[0]
                
        out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        return out

    # ------------------------------------------------------------------
    def _infer_tile(self, tensor: torch.Tensor) -> torch.Tensor:
        """Run tiled inference to handle large images with limited VRAM."""
        b, c, h, w = tensor.shape
        output = torch.zeros(
            b, c, h * self.scale, w * self.scale,
            device=self.device, dtype=torch.float32
        )

        tile   = self.tile_size
        pad    = self.tile_pad
        stride = tile - 2 * pad

        if stride <= 0:
            with torch.no_grad():
                return self.model(tensor)

        for y in range(0, h, stride):
            for x in range(0, w, stride):
                y1 = max(0, y - pad)
                y2 = min(h, y + stride + pad)
                x1 = max(0, x - pad)
                x2 = min(w, x + stride + pad)

                patch = tensor[:, :, y1:y2, x1:x2]
                with torch.no_grad():
                    sr_patch = self.model(patch)

                # Destination in output (scaled)
                oy1 = y1 * self.scale
                oy2 = y2 * self.scale
                ox1 = x1 * self.scale
                ox2 = x2 * self.scale

                output[:, :, oy1:oy2, ox1:ox2] = sr_patch

        return output

    # ------------------------------------------------------------------
    def upscale(self, gray: np.ndarray) -> np.ndarray:
        """
        Super-resolve a grayscale image by `self.scale`.

        Parameters
        ----------
        gray : uint8 H×W grayscale image

        Returns
        -------
        sr : uint8 (H*scale)×(W*scale) super-resolved image
        """
        tensor = self._preprocess(gray)
        with torch.no_grad():
            sr_tensor = self.model(tensor)
        return self._postprocess(sr_tensor)


# =============================================================================
# Stage-2 Full Pipeline
# =============================================================================

def run_super_resolution(preprocessed_path: str,
                         output_path: str,
                         weights_path: str = "models/RealESRGAN_x4plus.pth",
                         mrf_iters: int = 20,
                         mrf_lambda: float = 0.15,
                         mrf_delta: float = 10.0,
                         device: str = "auto") -> np.ndarray:
    """
    Full Stage-2 pipeline:
      1. Load preprocessed grayscale image
      2. Apply GH-MRF regularisation
      3. Run ESRGAN upscaling (x4)
      4. Save and return the super-resolved image

    Parameters
    ----------
    preprocessed_path : path to Stage-1 output (grayscale PNG)
    output_path       : where to save the SR result
    weights_path      : ESRGAN model weights (.pth)
    mrf_iters         : GH-MRF iterations
    mrf_lambda        : GH-MRF regularisation strength
    mrf_delta         : GH-MRF Huber threshold
    device            : 'cuda' | 'cpu' | 'auto'

    Returns
    -------
    sr_img : uint8 super-resolved grayscale image
    """
    # Load preprocessed image
    img = cv2.imread(preprocessed_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(
            f"Preprocessed image not found: {preprocessed_path}")

    logger.info(
        f"Stage 2a: GH-MRF regularisation  "
        f"(iters={mrf_iters}, λ={mrf_lambda}, δ={mrf_delta})"
    )
    mrf = GeneralizedHuberMRF(delta=mrf_delta,
                              lambda_reg=mrf_lambda,
                              n_iters=mrf_iters)
    regularised = mrf.regularize(img)

    logger.info("Stage 2b: ESRGAN super-resolution (×4)")
    sr_engine = ESRGANSuperResolver(weights_path=weights_path, device=device)
    sr_img = sr_engine.upscale(regularised)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, sr_img)
    logger.info(f"Super-resolved image saved → {output_path}")

    return sr_img


# =============================================================================
# CLI
# =============================================================================
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    preprocessed = r"data\processed\0001_preprocessed.png"
    sr_output    = r"data\processed\0001_sr.png"
    weights      = r"models\RealESRGAN_x4plus.pth"

    if len(sys.argv) >= 3:
        preprocessed, sr_output = sys.argv[1], sys.argv[2]
    if len(sys.argv) == 4:
        weights = sys.argv[3]

    result = run_super_resolution(
        preprocessed_path=preprocessed,
        output_path=sr_output,
        weights_path=weights,
    )
    h, w = result.shape
    print(f"Stage 2 Complete: SR image ({w}×{h}) saved → {sr_output}")
