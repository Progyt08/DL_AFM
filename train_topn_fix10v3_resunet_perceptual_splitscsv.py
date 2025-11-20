# train_topn_fix10v3_resunet_perceptual_splitscsv.py
# =============================================================================
# CPU-only. ResU-Net para super-res/realce AFM con:
#   - Pérdidas perceptuales: SSIM / LPIPS / (opcional) MSE
#   - Pérdidas "edge & freq" ESTABILIZADAS:
#       * Gradiente (Sobel) con Charbonnier
#       * Pirámide Laplaciana multi-escala
#       * Fourier multibanda (log-mag + Huber) + fase suave
#   - Tolerancia a desalineación: mejor shift entero ±k y **crop válido** tras el shift
#   - Curriculum de pérdidas (3 fases) para evitar castigar demasiado al inicio
#   - Warmup + Cosine LR, gradient clipping, (opcional) EMA
#
# Carpetas por run: runs/train_TOPN_fix10v3_0/<dataset_YYYYmmdd-HHMMSS>/
#   - train_log.txt, log.csv, cfg_used.json
#   - best.pt / last.pt, model_script.pt (TorchScript I/O 1×1×256×256)
#   - triptychs_<split>/trip_*.png (LOW|PRED|HIGH 16-bit)
#   - <split>_metrics.csv, <split>_metrics_summary.json
#
# Requisitos opcionales:
#   pip install lpips
# =============================================================================

import os, json, time, math, argparse, csv, random
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import pandas as pd
import imageio.v3 as iio
from skimage.metrics import structural_similarity as ssim_skm

# ==== LPIPS opcional ====
HAS_LPIPS = False
try:
    import lpips  # pip install lpips
    HAS_LPIPS = True
except Exception:
    HAS_LPIPS = False


# ----------------- Utilidades básicas -----------------
def set_cpu_threads(n_threads: int):
    """Limita paralelismo BLAS/OMP y PyTorch para reproducibilidad en CPU."""
    os.environ["OMP_NUM_THREADS"]        = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"]   = str(n_threads)
    os.environ["MKL_NUM_THREADS"]        = str(n_threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(n_threads)
    os.environ["NUMEXPR_NUM_THREADS"]    = str(n_threads)
    torch.set_num_threads(n_threads)

def set_seed(seed: int = 1337):
    """Semillas coherentes en Python/NumPy/Torch (CPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_best_autotune():
    """Lee best.json más reciente (si existe) con sugerencias de base_ch/threads/workers/batch."""
    cand = sorted(Path("runs/autotune_B10_fix4").glob("*/best.json"),
                  key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    if cand:
        try:
            return json.loads(Path(cand[0]).read_text())
        except Exception:
            pass
    return {"base_ch": 32, "threads": 16, "workers": 0, "batch_size": 8}

def _exists(p) -> bool:
    try:
        return Path(p).exists()
    except Exception:
        return False

def resolve_patch_path(p: str, dataset_root: Path):
    """
    Resuelve rutas del CSV (absolutas o relativas) y busca por nombre si hace falta.
    Maneja prefijos duplicados con el nombre del dataset.
    """
    p = p.strip()
    if _exists(p) and os.path.isabs(p):
        return str(Path(p).resolve())

    ds_root = dataset_root.resolve()
    ds_name = ds_root.name
    parent  = ds_root.parent

    if p.startswith(ds_name + "/") or p.startswith(ds_name + os.sep):
        p_try = parent / p
        if _exists(p_try): return str(p_try.resolve())
        p2 = p[len(ds_name)+1:]
        p_try2 = ds_root / p2
        if _exists(p_try2): return str(p_try2.resolve())

    p_try = ds_root / p
    if _exists(p_try): return str(p_try.resolve())

    p_try = parent / p
    if _exists(p_try): return str(p_try.resolve())

    fname = os.path.basename(p)
    for base in (ds_root, parent):
        hits = list(base.rglob(fname))
        if hits:
            return str(hits[0].resolve())

    return str((ds_root / p).resolve())


# ----------------- Dataset desde CSV único -----------------
class PairsFromCSV(Dataset):
    """
    CSV con columnas: pair_id (opcional), low_patch, high_patch, split ∈ {train, eval, test}
    Devuelve tensores float32 en [0,1] con shape [1,H,W], usando npy/npz memmap si aplica.
    """
    def __init__(self, csv_path: Path, dataset_root: Path, split: str, mmap: bool = True):
        self.csv_path     = Path(csv_path)
        self.dataset_root = Path(dataset_root)
        self.split        = split
        self.mmap         = mmap

        df = pd.read_csv(self.csv_path)
        for col in ["low_patch", "high_patch", "split"]:
            if col not in df.columns:
                raise ValueError(f"CSV '{csv_path}' debe tener: pair_id, low_patch, high_patch, split")

        df = df[df["split"].str.lower() == split.lower()].copy()
        if df.empty:
            raise ValueError(f"No hay filas con split='{split}' en {csv_path}")

        lows, highs, missing = [], [], []
        for _, row in df.iterrows():
            lp = resolve_patch_path(str(row["low_patch"]),  self.dataset_root)
            hp = resolve_patch_path(str(row["high_patch"]), self.dataset_root)
            if not _exists(lp) or not _exists(hp):
                missing.append((row.get("pair_id", None), row["low_patch"], row["high_patch"]))
            else:
                lows.append(lp); highs.append(hp)

        if missing:
            msg = "\n".join([f"pair_id={pid} low='{l}' high='{h}'" for pid, l, h in missing[:10]])
            raise FileNotFoundError(
                f"[{split}] No se encontraron {len(missing)} archivos. Ejemplos:\n{msg}\n"
                f"Revisa 'dataset_root': {self.dataset_root}"
            )

        self.low  = lows
        self.high = highs

    def __len__(self): return len(self.low)

    def _load(self, p: str):
        return np.load(p, mmap_mode="r").astype(np.float32) if self.mmap else np.load(p).astype(np.float32)

    def __getitem__(self, idx):
        L = self._load(self.low[idx])
        H = self._load(self.high[idx])
        if L.ndim == 2: L = L[None, ...]
        if H.ndim == 2: H = H[None, ...]
        return torch.from_numpy(L), torch.from_numpy(H)


# ----------------- Dropout helper -----------------
def _make_dropout(p: float, spatial: bool) -> nn.Module:
    """p<=0 → Identity; spatial=True → Dropout2d (mejor en visión)."""
    if p is None or p <= 0.0:
        return nn.Identity()
    return nn.Dropout2d(p) if spatial else nn.Dropout(p)


# ----------------- Bloques / ResU-Net -----------------
class ResidualBlock(nn.Module):
    """Conv3×3 → GroupNorm → ReLU → (Dropout) → Conv3×3 → GroupNorm → +identity → ReLU."""
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8,
                 drop_p: float = 0.0, drop_spatial: bool = True):
        super().__init__()
        g1 = min(groups, out_ch); g2 = min(groups, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.gn1   = nn.GroupNorm(g1, out_ch)
        self.relu1 = nn.ReLU(inplace=True)
        self.drop  = _make_dropout(drop_p, spatial=drop_spatial)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.gn2   = nn.GroupNorm(g2, out_ch)
        self.proj  = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.relu_out = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.proj(x)
        out = self.conv1(x); out = self.gn1(out); out = self.relu1(out); out = self.drop(out)
        out = self.conv2(out); out = self.gn2(out)
        out = out + identity
        return self.relu_out(out)


class ResUNetDropExp(nn.Module):
    """
    U-Net residual con Dropout y bottleneck expandible. Salida configurable:
      - final_act: 'none' (lineal, por defecto), 'sigmoid' o 'tanh'
      - residual_out: si True, pred = clamp(L + out_act(...))
    """
    def __init__(self, base_ch=32, groups=8,
                 drop_p_enc: float = 0.0, drop_p_bot: float = 0.0, drop_p_dec: float = 0.0,
                 drop_spatial: bool = True, bot_mult: float = 2.0, bot_blocks: int = 2,
                 final_act: str = "none", residual_out: bool = False):
        super().__init__()
        self.final_act = final_act
        self.residual_out = bool(residual_out)

        b = base_ch
        # Encoder
        self.enc1  = ResidualBlock(1,   b,   groups=groups, drop_p=drop_p_enc, drop_spatial=drop_spatial)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2  = ResidualBlock(b,   b*2, groups=groups, drop_p=drop_p_enc, drop_spatial=drop_spatial)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3  = ResidualBlock(b*2, b*4, groups=groups, drop_p=drop_p_enc, drop_spatial=drop_spatial)
        self.pool3 = nn.MaxPool2d(2)

        # Bottleneck
        ch_bot = max(1, int(round(8 * b * float(bot_mult))))
        blocks = [ResidualBlock(b*4, ch_bot, groups=groups, drop_p=drop_p_bot, drop_spatial=drop_spatial)]
        for _ in range(max(0, bot_blocks - 1)):
            blocks.append(ResidualBlock(ch_bot, ch_bot, groups=groups, drop_p=drop_p_bot, drop_spatial=drop_spatial))
        self.bottleneck = nn.Sequential(*blocks)

        # Decoder
        self.up3  = nn.ConvTranspose2d(ch_bot, b*4, kernel_size=2, stride=2)
        self.dec3 = ResidualBlock(b*8, b*4, groups=groups, drop_p=drop_p_dec, drop_spatial=drop_spatial)
        self.up2  = nn.ConvTranspose2d(b*4, b*2, kernel_size=2, stride=2)
        self.dec2 = ResidualBlock(b*4, b*2, groups=groups, drop_p=drop_p_dec, drop_spatial=drop_spatial)
        self.up1  = nn.ConvTranspose2d(b*2, b,   kernel_size=2, stride=2)
        self.dec1 = ResidualBlock(b*2, b,   groups=groups, drop_p=drop_p_dec, drop_spatial=drop_spatial)

        self.out  = nn.Conv2d(b, 1, kernel_size=1)

        self._init_type = "gauss"; self._init_mean = 0.0; self._init_std = -1.0

    def init_weights(self, init_type: str = "gauss", mean: float = 0.0, std: float = -1.0):
        """Inicialización gaussiana (He-like por defecto) o Kaiming normal."""
        self._init_type = init_type; self._init_mean = float(mean); self._init_std = float(std)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                if init_type == "kaiming":
                    nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                else:
                    if std is not None and std >= 0.0:
                        nn.init.normal_(m.weight, mean=mean, std=std)
                    else:
                        fan_in = nn.init._calculate_correct_fan(m.weight, mode='fan_in')
                        he_std = math.sqrt(2.0 / max(1.0, fan_in))
                        nn.init.normal_(m.weight, mean=mean, std=he_std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def apply_init_from_args(self, init_type: str, mean: float, std: float):
        self.init_weights(init_type=init_type, mean=mean, std=std)

    def _act(self, x):
        if self.final_act == "sigmoid":
            return torch.sigmoid(x)
        if self.final_act == "tanh":
            return torch.tanh(x)
        return x

    def forward(self, x_low):
        e1 = self.enc1(x_low)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        bt = self.bottleneck(self.pool3(e3))

        d3 = self.up3(bt); d3 = torch.cat([d3, e3], dim=1); d3 = self.dec3(d3)
        d2 = self.up2(d3); d2 = torch.cat([d2, e2], dim=1); d2 = self.dec2(d2)
        d1 = self.up1(d2); d1 = torch.cat([d1, e1], dim=1); d1 = self.dec1(d1)

        y = self._act(self.out(d1))
        if self.residual_out:
            # Residual sobre L, luego clamp a [0,1] (suave para HR normalizada)
            return torch.clamp(x_low + y, 0.0, 1.0)
        return y


# ----------------- Métricas de validación (no-diff) -----------------
def mse(a, b): return float(torch.mean((a - b) ** 2).item())

def psnr(a, b, data_range=1.0):
    m = torch.mean((a - b) ** 2).item()
    if m <= 1e-12: return 99.0
    return 10.0 * math.log10((data_range ** 2) / m)

def ssim_torch_metric(a, b, data_range=1.0):
    a_np = a.detach().cpu().numpy(); b_np = b.detach().cpu().numpy()
    if a_np.ndim == 4:
        vals = [ssim_skm(a_np[i,0], b_np[i,0], data_range=data_range) for i in range(a_np.shape[0])]
        return float(np.mean(vals))
    return float(ssim_skm(a_np[0], b_np[0], data_range=data_range))

def lpips_score_metric(a, b, net):
    if not HAS_LPIPS or net is None: return float("nan")
    with torch.no_grad():
        A = a.repeat(1,3,1,1) * 2.0 - 1.0
        B = b.repeat(1,3,1,1) * 2.0 - 1.0
        v = net(A, B)
        return float(v.mean().item())


# ----------------- SSIM diferenciable (loss) -----------------
def _gaussian_window(window_size: int, sigma: float, channels: int, device):
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - (window_size - 1)/2
    g1d = torch.exp(-(coords**2) / (2*sigma*sigma))
    g1d = (g1d / g1d.sum()).unsqueeze(1)
    k2d = (g1d @ g1d.t()); k2d = (k2d / k2d.sum()).view(1,1,window_size,window_size)
    return k2d.repeat(channels,1,1,1)

def ssim_loss(pred: torch.Tensor, target: torch.Tensor,
              data_range: float = 1.0, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    N, C, H, W = pred.shape
    device = pred.device
    ws = int(min(window_size, H, W))
    if ws % 2 == 0: ws -= 1
    if ws < 3: ws = 3
    window = _gaussian_window(ws, sigma, C, device)
    pad = ws // 2

    mu1 = F.conv2d(pred,   window, padding=pad, groups=C)
    mu2 = F.conv2d(target, window, padding=pad, groups=C)

    mu1_sq, mu2_sq, mu12 = mu1*mu1, mu2*mu2, mu1*mu2
    sigma1_sq = F.conv2d(pred   * pred,   window, padding=pad, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=pad, groups=C) - mu2_sq
    sigma12   = F.conv2d(pred   * target, window, padding=pad, groups=C) - mu12

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    num = (2 * mu12 + C1) * (2 * sigma12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    ssim_map  = num / (den + 1e-12)
    ssim_mean = ssim_map.mean().clamp(0.0, 1.0)
    return 1.0 - ssim_mean


# ----------------- LPIPS diferenciable (loss) -----------------
def lpips_loss(pred: torch.Tensor, target: torch.Tensor, net) -> torch.Tensor:
    if not HAS_LPIPS or net is None:
        raise RuntimeError("LPIPS no disponible. Instala 'lpips' o ajusta --loss_type.")
    A = pred.repeat(1,3,1,1) * 2.0 - 1.0
    B = target.repeat(1,3,1,1) * 2.0 - 1.0
    v = net(A, B)
    return v.mean()


# ----------------- Edge & Frequency (estabilizado) -----------------
def charbonnier(x, eps=1e-6):
    return torch.sqrt(x * x + eps)

def _sobel_kernels(device):
    kx = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32, device=device) / 8.0
    ky = torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=torch.float32, device=device) / 8.0
    return kx.view(1,1,3,3), ky.view(1,1,3,3)

def grad_mag(x):
    kx, ky = _sobel_kernels(x.device)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.sqrt(gx*gx + gy*gy + 1e-12)

def edge_loss(pred, target, eps=1e-6):
    gp = grad_mag(pred); gt = grad_mag(target)
    return charbonnier(gp - gt, eps=eps).mean()

def _gauss5_kernel(device):
    k = torch.tensor([1,4,6,4,1], dtype=torch.float32, device=device)
    k = (k[:,None] @ k[None,:])
    return (k / k.sum()).view(1,1,5,5)

def _blur(x):
    k = _gauss5_kernel(x.device)
    return F.conv2d(x, k, padding=2, groups=1)

def laplacian_pyramid_loss(pred, target, scales=3, weights=(0.25,0.35,0.40), eps=1e-6):
    assert scales == len(weights), "weights debe tener 'scales' elementos"
    L = 0.0
    P, T = pred, target
    for s in range(scales):
        high_P = P - _blur(P)
        high_T = T - _blur(T)
        L = L + float(weights[s]) * charbonnier(high_P - high_T, eps=eps).mean()
        P = F.avg_pool2d(_blur(P), 2, stride=2)
        T = F.avg_pool2d(_blur(T), 2, stride=2)
    return L

# --- FFT multibanda estabilizado (log-mag + Huber) ---
def _fft_mag_phase(x):
    X = torch.fft.rfft2(x.squeeze(1), norm="ortho")
    mag = torch.log1p(X.abs())               # log-mag reduce rango dinámico
    phase_unit = X / (X.abs() + 1e-12)       # complejo unitario
    return mag, phase_unit

def _make_annular_masks_like(mag, bands):
    N, H, W2 = mag.shape
    yy = torch.linspace(-1, 1, H,  device=mag.device).view(H,1).expand(H,W2)
    xx = torch.linspace( 0, 1, W2, device=mag.device).view(1,W2).expand(H,W2)
    rr = torch.sqrt(xx*xx + yy*yy)
    masks = []
    for lo, hi in bands:
        m = ((rr >= lo) & (rr < hi)).float()
        masks.append(m)
    return torch.stack(masks, dim=0)

def _huber(x, delta=0.01):
    a = x.abs()
    quad = torch.clamp(a, max=delta)
    lin  = a - quad
    return 0.5*quad*quad/delta + lin

def fft_multiband_loss(pred, target,
                       bands=((0.35,0.65),(0.65,1.01)),   # mid y high (evita castigar LF)
                       band_weights=(0.45, 0.55),
                       phase_weight=0.06):
    Pm, Pu = _fft_mag_phase(pred)
    Tm, Tu = _fft_mag_phase(target)
    masks = _make_annular_masks_like(Pm, bands)   # [B,H,W2]
    loss = 0.0
    for w, m in zip(band_weights, masks):
        if w <= 0: 
            continue
        m = m.unsqueeze(0)
        l_mag   = (_huber((Pm - Tm)) * m).sum() / (m.sum() + 1e-12)
        cos_sim = (Pu.real*Tu.real + Pu.imag*Tu.imag)
        l_phase = ((1.0 - cos_sim) * m).sum() / (m.sum() + 1e-12)
        loss = loss + w * (l_mag + phase_weight * l_phase)
    return loss

# --- Gating suave por textura (reduce penalización HF en zonas planas) ---
def hf_weight_map(target, gamma=1.0):
    g = grad_mag(target)                # [N,1,H,W]
    g = g / (g.mean(dim=(2,3), keepdim=True) + 1e-6)
    g = torch.clamp(g, 0.0, 3.0) / 3.0  # [0,1]
    return g.pow(gamma)                 # γ=1.0 por defecto (suave)


# ----------------- Desalineación: mejor shift + crop válido -----------------
def _shift_tensor(x, dy, dx):
    N,C,H,W = x.shape
    pad_t, pad_b = max(dy,0), max(-dy,0)
    pad_l, pad_r = max(dx,0), max(-dx,0)
    xpad = F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode="replicate")
    sy = max(-dy, 0); sx = max(-dx, 0)
    return xpad[:, :, sy:sy+H, sx:sx+W]

@torch.no_grad()
def _pick_best_shift(pred, target, inner_metric="edge", max_shift=2):
    best = None; best_val = 1e9
    for dy in range(-max_shift, max_shift+1):
        for dx in range(-max_shift, max_shift+1):
            t = _shift_tensor(target, dy, dx)
            if   inner_metric == "mse": val = F.mse_loss(pred, t).item()
            elif inner_metric == "l1":  val = F.l1_loss(pred,  t).item()
            else:                       val = edge_loss(pred,  t).item()
            if val < best_val:
                best_val = val; best = (dy, dx)
    return best

def _apply_valid_crop(pred, target_shift, dy, dx):
    """
    Recorta márgenes introducidos por el shift replicado: elimina |dy| del borde superior/inferior
    y |dx| de izquierdo/derecho, **en ambos tensores** para que la comparación sea 'válida'.
    """
    N,C,H,W = pred.shape
    top = max(dy, 0); bottom = max(-dy, 0)
    left = max(dx, 0); right = max(-dx, 0)
    y0, y1 = top, H - bottom
    x0, x1 = left, W - right
    return pred[:, :, y0:y1, x0:x1], target_shift[:, :, y0:y1, x0:x1]


# ----------------- Curriculum de pérdidas -----------------
def curriculum_multipliers(epoch_idx, total_epochs):
    """
    Tres fases:
      Fase A (0-20%): prioriza SSIM/LPIPS, HF muy suaves (0.25×).
      Fase B (20-70%): HF moderadas (0.75×).
      Fase C (70-100%): HF fuertes pero controladas (1.00×).
    """
    t = (epoch_idx + 1) / max(1, total_epochs)
    if t <= 0.20:
        return 1.0, 0.25
    elif t <= 0.70:
        return 1.0, 0.75
    else:
        return 1.0, 1.00


# ----------------- Constructor de la LOSS TOTAL -----------------
def make_loss_fn(loss_type: str,
                 w_mse: float, w_ssim: float, w_lpips: float,
                 w_edge: float, w_lap: float, w_fft: float,
                 lpips_net,
                 max_shift: int = 0, shift_metric: str = "edge",
                 hf_gamma: float = 1.0,
                 total_epochs: int = 1):
    """
    L_total = [perceptual main] + α(t)*[edge/lap/fft], donde α(t) sube con el curriculum.
    Se usa mejor shift y luego **crop válido** para evitar castigar bordes replicados.
    """
    lt        = loss_type.lower()
    use_mse   = ("mse"   in lt) and (w_mse   > 0)
    use_ssim  = ("ssim"  in lt) and (w_ssim  > 0)
    use_lp    = ("lpips" in lt) and (w_lpips > 0)

    mse_fn = nn.MSELoss(reduction="mean") if use_mse else None

    # Parámetros por defecto de auxiliares
    pyr_scales  = 3
    pyr_weights = (0.25, 0.35, 0.40)                 # más peso a escalas finas

    def main_loss(pred, target):
        total = 0.0
        if use_mse: total = total + w_mse   * mse_fn(pred, target)
        if use_ssim: total = total + w_ssim * ssim_loss(pred, target, data_range=1.0, window_size=11, sigma=1.5)
        if use_lp:   total = total + w_lpips * lpips_loss(pred, target, lpips_net)
        return total

    def loss(pred, target, epoch_idx=0):
        # Selección de mejor shift sobre COPIAS (no grad), luego aplicamos a target real
        if max_shift and max_shift > 0:
            dy, dx = _pick_best_shift(pred.detach(), target.detach(),
                                      inner_metric=shift_metric, max_shift=int(max_shift))
            t_shift = _shift_tensor(target, dy, dx)
            # Crop válido
            p_use, t_use = _apply_valid_crop(pred, t_shift, dy, dx)
        else:
            p_use, t_use = pred, target

        # Pérdida principal
        L = main_loss(p_use, t_use)

        # Curriculum
        _, hf_mult = curriculum_multipliers(epoch_idx, total_epochs)

        if (w_edge > 0) or (w_lap > 0) or (w_fft > 0):
            G = hf_weight_map(t_use, gamma=hf_gamma)  # [N,1,H,W] en [0,1]
            if w_edge > 0:
                L = L + (hf_mult * w_edge) * (edge_loss(p_use, t_use) * G.mean())
            if w_lap  > 0:
                L = L + (hf_mult * w_lap)  * (laplacian_pyramid_loss(p_use, t_use,
                                                                     scales=pyr_scales, weights=pyr_weights) * G.mean())
            if w_fft  > 0:
                L = L + (hf_mult * w_fft)  * fft_multiband_loss(p_use, t_use)
        return L

    return loss


# ----------------- I/O visual y evaluación -----------------
def save_triptych_png(save_path: Path, L, P, H):
    L = np.clip(L, 0, 1); P = np.clip(P, 0, 1); H = np.clip(H, 0, 1)
    to_u16 = lambda x: (x * 65535.0 + 0.5).astype(np.uint16)
    trip = np.concatenate([to_u16(L), to_u16(P), to_u16(H)], axis=1)
    iio.imwrite(str(save_path), trip, extension=".png")

def run_eval(model, loader, device, out_dir: Path, split_name: str, max_triptychs: int, lpips_net):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    model.eval()
    with torch.no_grad():
        for bidx, (L, H) in enumerate(loader):
            L, H = L.to(device), H.to(device)
            P = model(L)
            m = mse(P, H); p = psnr(P, H); s = ssim_torch_metric(P, H); l = lpips_score_metric(P, H, lpips_net)

            if bidx < max_triptychs and L.shape[0] > 0:
                save_triptych_png(out_dir / f"trip_{bidx:06d}_psnr{p:.2f}_ssim{s:.4f}_lpips{l:.4f}.png",
                                  L[0,0].cpu().numpy(), P[0,0].cpu().numpy(), H[0,0].cpu().numpy())
            rows.append({"batch_idx": bidx, "MSE": m, "PSNR": p, "SSIM": s, "LPIPS": l})

    df = pd.DataFrame(rows)
    out_csv = out_dir.parent / f"{split_name}_metrics.csv"
    df.to_csv(out_csv, index=False)
    summary = {k: float(df[k].mean()) for k in ["MSE","PSNR","SSIM","LPIPS"] if k in df}
    (out_dir.parent / f"{split_name}_metrics_summary.json").write_text(json.dumps(summary, indent=2))
    if split_name.lower() == "test":
        df.to_csv(out_dir.parent / "test_metrics.csv", index=False)
    return summary


# ----------------- Optimizador / Scheduler / EMA -----------------
class CosineWithWarmup:
    """
    Scheduler simple: warmup lineal (warmup_steps) y luego coseno hasta lr_min = lr * cosine_min_lr_frac.
    """
    def __init__(self, optimizer, base_lr, total_steps, warmup_steps=0, cosine_min_lr_frac=0.2):
        self.opt = optimizer
        self.base_lr = base_lr
        self.total = max(1, total_steps)
        self.warm = max(0, warmup_steps)
        self.min_frac = float(cosine_min_lr_frac)
        self.step_idx = 0

    def step(self):
        self.step_idx += 1
        t = self.step_idx
        if t <= self.warm:
            lr = self.base_lr * (t / max(1, self.warm))
        else:
            tt = (t - self.warm) / max(1, (self.total - self.warm))
            cos = 0.5 * (1.0 + math.cos(math.pi * tt))
            lr = self.base_lr * (self.min_frac + (1.0 - self.min_frac) * cos)
        for pg in self.opt.param_groups:
            pg["lr"] = lr

def maybe_update_ema(ema, model, ema_decay=0.0):
    """Copia exponencial de parámetros a 'ema' si ema_decay>0 (por defecto 0 ⇒ desactivado)."""
    if ema is None or ema_decay <= 0.0: 
        return
    with torch.no_grad():
        for p_ema, p in zip(ema.parameters(), model.parameters()):
            p_ema.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)


# ----------------- Bucle de entrenamiento -----------------
def train_one_epoch(model, loader, device, optim, loss_fn, epoch_idx, total_epochs,
                    scheduler=None, clip_grad=None, ema_model=None, ema_decay=0.0):
    model.train()
    t0 = time.time()
    losses = []
    for L, H in loader:
        L, H = L.to(device), H.to(device)
        optim.zero_grad(set_to_none=True)
        P = model(L)
        loss = loss_fn(P, H, epoch_idx=epoch_idx)
        loss.backward()
        if clip_grad and clip_grad > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(clip_grad))
        optim.step()
        if scheduler is not None:
            scheduler.step()
        maybe_update_ema(ema_model, model, ema_decay=ema_decay)
        losses.append(float(loss.item()))
    return float(np.mean(losses)), time.time() - t0


# ----------------- Main -----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default=None, help="Carpeta del dataset o ruta absoluta.")
    ap.add_argument("--split_csv", type=str, default=None, help="CSV con pair_id,low_patch,high_patch,split.")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--verify", action="store_true", help="1 batch train + 1 batch eval + 3 triptychs, exporta TorchScript.")
    ap.add_argument("--glob", type=str, default=None, help="Entrena todos los datasets que matcheen el patrón (si omites --dataset).")
    ap.add_argument("--max_triptychs", type=int, default=48)

    # Optimizador / normalización
    ap.add_argument("--lr", type=float, default=1e-3, help="Learning rate Adam.")
    ap.add_argument("--groups", type=int, default=8, help="#grupos para GroupNorm.")
    ap.add_argument("--wd", type=float, default=0.0, help="Weight decay (L2).")
    ap.add_argument("--clip_grad", type=float, default=1.0, help="Gradient clipping (norm).")
    ap.add_argument("--warmup_frac", type=float, default=0.1, help="Fracción de pasos para warmup lineal.")
    ap.add_argument("--cosine_min_lr_frac", type=float, default=0.2, help="LR mínimo (fracción de lr base).")
    ap.add_argument("--ema_decay", type=float, default=0.0, help="0=off; ej. 0.995 activa EMA para evaluación (CPU: opcional).")

    # Dropout / Modelo
    ap.add_argument("--drop_p_enc", type=float, default=0.10)
    ap.add_argument("--drop_p_bot", type=float, default=0.20)
    ap.add_argument("--drop_p_dec", type=float, default=0.10)
    ap.add_argument("--drop_spatial", action="store_true")
    ap.add_argument("--bot_mult", type=float, default=2.0)
    ap.add_argument("--bot_blocks", type=int, default=2)
    ap.add_argument("--final_act", type=str, default="none", choices=["none","sigmoid","tanh"])
    ap.add_argument("--residual_out", action="store_true", help="Si se activa, pred = clamp(L + out_act(...)).")

    # Inicialización
    ap.add_argument("--init_type", type=str, default="gauss", choices=["gauss","kaiming"])
    ap.add_argument("--init_mean", type=float, default=0.0)
    ap.add_argument("--init_std",  type=float, default=-1.0)

    # Pérdida principal
    ap.add_argument("--loss_type", type=str, default="ssim+lpips",
                    help="mse | ssim | lpips | mse+ssim | mse+lpips | ssim+lpips | mse+ssim+lpips")
    ap.add_argument("--w_mse",   type=float, default=0.0)
    ap.add_argument("--w_ssim",  type=float, default=0.80)
    ap.add_argument("--w_lpips", type=float, default=0.20)

    # Edge/Freq
    ap.add_argument("--w_edge", type=float, default=0.45)
    ap.add_argument("--w_lap",  type=float, default=0.30)
    ap.add_argument("--w_fft",  type=float, default=0.40)
    ap.add_argument("--hf_gamma", type=float, default=1.0, help="γ del gating HF (1.0 = suave).")

    # Tolerancia a desalineación
    ap.add_argument("--max_shift",    type=int, default=2)
    ap.add_argument("--shift_metric", type=str, default="edge", choices=["edge","mse","l1"])

    args = ap.parse_args()

    # Autotune + reproducibilidad
    best     = load_best_autotune()
    base_ch  = int(best.get("base_ch", 32))
    threads  = int(best.get("threads", 16))
    workers  = int(best.get("workers", 0))
    batch_sz = int(best.get("batch_size", 8))
    set_cpu_threads(threads)
    set_seed(1337)
    device = torch.device("cpu")

    def run_for_dataset(ds_root: Path, csv_path: Path):
        ds_name = ds_root.name
        run_dir = Path("runs") / "train_TOPN_fix10v3_0" / f"{ds_name}_{time.strftime('%Y%m%d-%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)

        # Logger
        log_txt = (run_dir / "train_log.txt").open("w", buffering=1)
        def log(s): print(s); print(s, file=log_txt, flush=True)

        # Config persistida
        cfg = {
            "dataset_root": str(ds_root.resolve()),
            "split_csv": str(Path(csv_path).resolve()),
            "base_ch": base_ch, "threads": threads, "workers": workers, "batch_size": batch_sz,
            "epochs": args.epochs, "verify": args.verify, "max_triptychs": args.max_triptychs,
            "lpips": HAS_LPIPS, "lr": args.lr, "groups": args.groups, "weight_decay": args.wd,
            "drop_p_enc": args.drop_p_enc, "drop_p_bot": args.drop_p_bot, "drop_p_dec": args.drop_p_dec,
            "drop_spatial": bool(args.drop_spatial),
            "bot_mult": args.bot_mult, "bot_blocks": args.bot_blocks,
            "final_act": args.final_act, "residual_out": bool(args.residual_out),
            "init_type": args.init_type, "init_mean": args.init_mean, "init_std": args.init_std,
            "loss_type": args.loss_type, "w_mse": args.w_mse, "w_ssim": args.w_ssim, "w_lpips": args.w_lpips,
            "w_edge": args.w_edge, "w_lap": args.w_lap, "w_fft": args.w_fft,
            "hf_gamma": args.hf_gamma,
            "max_shift": args.max_shift, "shift_metric": args.shift_metric,
            "clip_grad": args.clip_grad, "warmup_frac": args.warmup_frac,
            "cosine_min_lr_frac": args.cosine_min_lr_frac, "ema_decay": args.ema_decay
        }
        (run_dir / "cfg_used.json").write_text(json.dumps(cfg, indent=2))

        # Data
        try:
            ds_train = PairsFromCSV(csv_path, ds_root, split="train", mmap=True)
        except Exception as e:
            raise RuntimeError(f"Error preparando split 'train' para {ds_name}: {e}")
        try:
            ds_eval  = PairsFromCSV(csv_path, ds_root, split="eval",  mmap=True)
        except Exception:
            try:
                ds_eval = PairsFromCSV(csv_path, ds_root, split="test", mmap=True)
            except Exception:
                ds_eval = ds_train

        loader_kwargs = dict(batch_size=batch_sz, shuffle=True, num_workers=workers,
                             pin_memory=False, persistent_workers=(workers>0))
        train_loader = DataLoader(ds_train, **loader_kwargs)
        eval_loader  = DataLoader(ds_eval,  batch_size=batch_sz, shuffle=False,
                                  num_workers=workers, pin_memory=False, persistent_workers=(workers>0))

        # Modelo + init
        model = ResUNetDropExp(base_ch=base_ch, groups=args.groups,
                               drop_p_enc=args.drop_p_enc, drop_p_bot=args.drop_p_bot, drop_p_dec=args.drop_p_dec,
                               drop_spatial=bool(args.drop_spatial),
                               bot_mult=args.bot_mult, bot_blocks=args.bot_blocks,
                               final_act=args.final_act, residual_out=bool(args.residual_out)).to(device)
        model.apply_init_from_args(args.init_type, args.init_mean, args.init_std)

        # EMA (opcional)
        ema_model = None
        if args.ema_decay > 0.0:
            ema_model = ResUNetDropExp(base_ch=base_ch, groups=args.groups,
                                       drop_p_enc=args.drop_p_enc, drop_p_bot=args.drop_p_bot, drop_p_dec=args.drop_p_dec,
                                       drop_spatial=bool(args.drop_spatial),
                                       bot_mult=args.bot_mult, bot_blocks=args.bot_blocks,
                                       final_act=args.final_act, residual_out=bool(args.residual_out)).to(device)
            ema_model.load_state_dict(model.state_dict())
            ema_model.eval()

        # LPIPS
        lpips_net = None
        if HAS_LPIPS:
            lpips_net = lpips.LPIPS(net='vgg').to(device).eval()

        # Loss total
        loss_fn = make_loss_fn(args.loss_type,
                               args.w_mse, args.w_ssim, args.w_lpips,
                               args.w_edge, args.w_lap, args.w_fft,
                               lpips_net,
                               max_shift=args.max_shift, shift_metric=args.shift_metric,
                               hf_gamma=args.hf_gamma,
                               total_epochs=args.epochs)

        # Optimizador + scheduler
        optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        total_steps = max(1, args.epochs * max(1, len(train_loader)))
        warm_steps  = int(args.warmup_frac * total_steps)
        scheduler   = CosineWithWarmup(optim, base_lr=args.lr, total_steps=total_steps,
                                       warmup_steps=warm_steps, cosine_min_lr_frac=args.cosine_min_lr_frac)

        # Info
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"[INFO] Parámetros entrenables: {n_params:,}")
        log(f"[INFO] Loss: {args.loss_type} | w_mse={args.w_mse} w_ssim={args.w_ssim} w_lpips={args.w_lpips} | "
            f"w_edge={args.w_edge} w_lap={args.w_lap} w_fft={args.w_fft} | max_shift={args.max_shift} ({args.shift_metric})")
        log(f"[INFO] Gating HF γ={args.hf_gamma} | Curriculum activo (A/B/C = 0-20/20-70/70-100%)")
        log(f"[INFO] Drop(enc/bot/dec)={args.drop_p_enc}/{args.drop_p_bot}/{args.drop_p_dec} | spatial={bool(args.drop_spatial)} | wd={args.wd}")
        log(f"[INFO] Bottleneck mult={args.bot_mult} | blocks={args.bot_blocks} | init={args.init_type} (mean={args.init_mean}, std={args.init_std})")
        log(f"[INFO] FinalAct={args.final_act} | residual_out={bool(args.residual_out)}")
        log(f"[INFO] LR={args.lr} | warmup_frac={args.warmup_frac} | cosine_min_lr_frac={args.cosine_min_lr_frac} | clip_grad={args.clip_grad} | EMA={args.ema_decay}")

        # Verificación corta
        if args.verify:
            log(f"[VERIFY] dataset={ds_name}")
            model.train()
            L, H = next(iter(train_loader)); L, H = L.to(device), H.to(device)
            P = model(L)
            loss = float(loss_fn(P, H, epoch_idx=0).item())
            p = psnr(P,H); s = ssim_torch_metric(P,H); l = lpips_score_metric(P,H, lpips_net)
            log(f"  train: LOSS={loss:.6f} | PSNR={p:.2f} SSIM={s:.4f} LPIPS={l:.4f}")

            trip_dir = run_dir / "triptychs_verify"; trip_dir.mkdir(exist_ok=True, parents=True)
            with torch.no_grad():
                L2, H2 = next(iter(eval_loader)); L2, H2 = L2.to(device), H2.to(device)
                P2 = model(L2)
                loss2 = float(loss_fn(P2, H2, epoch_idx=0).item())
                p2 = psnr(P2,H2); s2 = ssim_torch_metric(P2,H2); l2 = lpips_score_metric(P2,H2, lpips_net)
                log(f"  eval : LOSS={loss2:.6f} | PSNR={p2:.2f} SSIM={s2:.4f} LPIPS={l2:.4f}")
                for k in range(min(3, L2.shape[0])):
                    save_triptych_png(trip_dir / f"verify_{k:02d}.png",
                                      L2[k,0].cpu().numpy(), P2[k,0].cpu().numpy(), H2[k,0].cpu().numpy())
            traced = torch.jit.trace(model, L2[:1])
            traced.save(str(run_dir / "model_script.pt"))
            log("  ✓ Verificación completada y TorchScript guardado.")
            log_txt.close()
            return

        # Entrenamiento completo
        log_csv = (run_dir / "log.csv").open("w", newline="")
        logw = csv.DictWriter(log_csv, fieldnames=[
            "epoch","train_LOSS","val_MSE","val_PSNR","val_SSIM","val_LPIPS","epoch_time_s"
        ])
        logw.writeheader()

        best_psnr = -1.0
        best_path = run_dir / "best.pt"

        for epoch in range(1, args.epochs+1):
            t_loss, t_sec = train_one_epoch(model, train_loader, device, optim, loss_fn,
                                            epoch_idx=epoch-1, total_epochs=args.epochs,
                                            scheduler=scheduler, clip_grad=args.clip_grad,
                                            ema_model=ema_model, ema_decay=args.ema_decay)

            # Eval por época (métricas no-diff) con modelo EMA si está activo
            model_to_eval = ema_model if (ema_model is not None) else model
            model_to_eval.eval()

            ev_losses, ev_psnrs, ev_ssims, ev_lpips = [], [], [], []
            with torch.no_grad():
                for L, H in eval_loader:
                    L, H = L.to(device), H.to(device)
                    P = model_to_eval(L)
                    ev_losses.append(mse(P,H))
                    ev_psnrs.append(psnr(P,H))
                    ev_ssims.append(ssim_torch_metric(P,H))
                    ev_lpips.append(lpips_score_metric(P,H, lpips_net))
            val_mse  = float(np.mean(ev_losses))
            val_psnr = float(np.mean(ev_psnrs))
            val_ssim = float(np.mean(ev_ssims))
            val_lp   = float(np.nanmean(ev_lpips)) if any([not math.isnan(x) for x in ev_lpips]) else float("nan")

            log_line = {"epoch": epoch, "train_LOSS": t_loss,
                        "val_MSE": val_mse, "val_PSNR": val_psnr, "val_SSIM": val_ssim, "val_LPIPS": val_lp,
                        "epoch_time_s": t_sec}
            log(f"[{epoch:02d}/{args.epochs}] LOSS={t_loss:.6f} | "
                f"val_MSE={val_mse:.6f} val_PSNR={val_psnr:.2f} val_SSIM={val_ssim:.4f} val_LPIPS={val_lp:.4f} "
                f"({t_sec:.1f}s)")
            logw.writerow(log_line); log_csv.flush()

            torch.save({"model": model.state_dict(), "cfg": cfg}, run_dir / "last.pt")
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                torch.save({"model": model.state_dict(), "cfg": cfg, "best_psnr": best_psnr}, best_path)

        # Export final (triptychs + métricas)
        model.load_state_dict(torch.load(best_path, map_location=device)["model"])
        uniq = pd.read_csv(csv_path)["split"].str.lower().unique().tolist()
        split_name = "test" if "test" in uniq else ("eval" if "eval" in uniq else "train")
        out_im_dir = run_dir / f"triptychs_{split_name}"
        summary = run_eval(model, eval_loader, device, out_im_dir, split_name, args.max_triptychs, lpips_net)

        (run_dir / "final_summary.json").write_text(json.dumps({
            "best_psnr": best_psnr, "final_metrics": summary
        }, indent=2))

        # TorchScript final
        dummy = torch.randn(1,1,256,256)
        traced = torch.jit.trace(model, dummy)
        traced.save(str(run_dir / "model_script.pt"))

        log("✓ Entrenamiento finalizado.")
        log_txt.close(); log_csv.close()

    # ------ Selección de datasets ------
    ds_list = []
    if args.dataset:
        root = Path(args.dataset)
        if not root.exists(): root = Path.cwd() / args.dataset
        ds_list = [root]
    elif args.glob:
        for d in sorted(Path.cwd().glob(args.glob)):
            if d.is_dir(): ds_list.append(d)
    else:
        raise SystemExit("Debes pasar --dataset <carpeta_dataset> o --glob 'patron'.")

    for ds_root in ds_list:
        if args.split_csv:
            csv_path = Path(args.split_csv)
        else:
            prefer = list(ds_root.glob("*.csv"))
            if not prefer:
                raise SystemExit(f"No se pasó --split_csv y no hay CSV en {ds_root}.")
            csv_path = prefer[0]
        print(f"==> Ejecutando con dataset_root={ds_root} | split_csv={csv_path}")
        run_for_dataset(ds_root, csv_path)


if __name__ == "__main__":
    main()
