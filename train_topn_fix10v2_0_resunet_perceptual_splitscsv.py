# train_topn_fix10v2_0_resunet_perceptual_splitscsv.py
# =============================================================================
# CPU-only. Entrena una ResU-Net con:
#   - Pérdidas perceptuales: SSIM / LPIPS / (opcional) MSE
#   - Pérdidas "edge & freq" reforzadas:
#       * Gradiente (Sobel) con Charbonnier
#       * Pirámide Laplaciana multi-escala
#       * Fourier multibanda + término de FASE (cosine distance)
#   - Tolerancia a desalineación: elige el mejor shift entero ±k antes de la pérdida
#   - Salida residual y activación final opcionales (mejor recuperación de detalle fino)
#   - MS-SSIM opcional (multiescala) para estabilidad estructural
#   - Warm-up de términos de alta frecuencia (arranque más estable)
#   - Dropout (espacial u ordinario), bottleneck expandible, e init gaussiana (He-like)
#
# Carpetas de salida por run: runs/train_TOPN_fix10v2_0/<dataset_YYYYmmdd-HHMMSS>/
#   - train_log.txt, log.csv, cfg_used.json
#   - best.pt / last.pt, model_script.pt (TorchScript I/O 1×1×256×256)
#   - triptychs_<split>/trip_*.png (LOW|PRED|HIGH en 16-bit)
#   - <split>_metrics.csv, <split>_metrics_summary.json
#
# INSTALACIONES (solo si usas LPIPS):
#   pip install lpips
#
# EJEMPLOS
# ---------
# Verificación rápida (1 batch train + 1 batch eval + 3 triptychs):
#   python train_topn_fix10v2_0_resunet_perceptual_splitscsv.py \
#     --dataset patches_256_TOPN_581_NORM \
#     --split_csv patches_256_TOPN_581_NORM/splits.csv \
#     --verify \
#     --loss_type ssim+lpips --w_ssim 0.84 --w_lpips 0.16 \
#     --w_edge 0.50 --w_lap 0.25 --w_fft 0.25 \
#     --max_shift 2 --shift_metric edge \
#     --drop_p_enc 0.10 --drop_p_bot 0.20 --drop_p_dec 0.10 --drop_spatial \
#     --bot_mult 2.0 --bot_blocks 2 \
#     --init_type gauss --init_mean 0.0 --init_std -1 \
#     --final_act sigmoid --residual_out --use_ms_ssim --hf_warmup 5
#
# Perfil HF suave y estable (recomendado para empezar):
#   python train_topn_fix10v2_0_resunet_perceptual_splitscsv.py \
#     --dataset patches_256_TOPN_581_NORM \
#     --split_csv patches_256_TOPN_581_NORM/splits.csv \
#     --epochs 20 \
#     --loss_type ssim+lpips --w_ssim 0.90 --w_lpips 0.10 --w_mse 0.05 \
#     --w_edge 0.05 --w_lap 0.02 --w_fft 0.02 \
#     --max_shift 1 --shift_metric edge \
#     --drop_p_enc 0.10 --drop_p_bot 0.20 --drop_p_dec 0.05 --drop_spatial \
#     --bot_mult 2.0 --bot_blocks 2 \
#     --init_type gauss --init_mean 0.0 --init_std -1 --wd 1e-5 \
#     --final_act sigmoid --residual_out --use_ms_ssim --hf_warmup 5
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

# ==== LPIPS opcional (si está instalado) ====
HAS_LPIPS = False
try:
    import lpips  # pip install lpips
    HAS_LPIPS = True
except Exception:
    HAS_LPIPS = False  # El entrenamiento puede usar SSIM+edges+freq sin LPIPS


# ----------------- Utilidades básicas -----------------
def set_cpu_threads(n_threads: int):
    """Limita paralelismo de BLAS/OMP y PyTorch para estabilidad/reproducibilidad en CPU."""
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
    """Lee el best.json más reciente (autotune). Si no existe, usa defaults seguros para CPU."""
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
    Hace robusta la resolución de rutas que vienen del CSV:
      - Acepta absolutas y relativas.
      - Corrige prefijos duplicados del dataset.
      - Si falla, busca por nombre de archivo dentro de dataset_root y su padre.
    """
    p = p.strip()
    if _exists(p) and os.path.isabs(p):
        return str(Path(p).resolve())

    ds_root = dataset_root.resolve()
    ds_name = ds_root.name
    parent  = ds_root.parent

    # CSV con rutas relativas que arrancan por el nombre del dataset
    if p.startswith(ds_name + "/") or p.startswith(ds_name + os.sep):
        p_try = parent / p
        if _exists(p_try): return str(p_try.resolve())
        p2     = p[len(ds_name)+1:]
        p_try2 = ds_root / p2
        if _exists(p_try2): return str(p_try2.resolve())

    # Relativo estándar
    p_try = ds_root / p
    if _exists(p_try): return str(p_try.resolve())

    # Un nivel arriba
    p_try = parent / p
    if _exists(p_try): return str(p_try.resolve())

    # Búsqueda por nombre (LOW/HIGH)
    fname = os.path.basename(p)
    for base in (ds_root, parent):
        hits = list(base.rglob(fname))
        if hits:
            return str(hits[0].resolve())

    # Último recurso
    return str((ds_root / p).resolve())


# ----------------- Dataset desde CSV único -----------------
class PairsFromCSV(Dataset):
    """
    CSV con columnas:
      - pair_id (opcional), low_patch, high_patch, split ∈ {train, eval, test}
    Devuelve tensores float32 en [0,1] con shape [1,H,W] (usa npy memmap para ahorrar RAM).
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
        if L.ndim == 2: L = L[None, ...]  # a [1,H,W]
        if H.ndim == 2: H = H[None, ...]
        return torch.from_numpy(L), torch.from_numpy(H)


# ----------------- Dropout helper -----------------
def _make_dropout(p: float, spatial: bool) -> nn.Module:
    """
    p <= 0  → Identity
    spatial → Dropout2d (apaga canales/patches completos; suele ir mejor en visión)
    """
    if p is None or p <= 0.0:
        return nn.Identity()
    return nn.Dropout2d(p) if spatial else nn.Dropout(p)


# ----------------- Bloques / ResU-Net -----------------
class ResidualBlock(nn.Module):
    """
    Bloque residual: Conv3x3 → GroupNorm → ReLU → (Dropout) → Conv3x3 → GroupNorm → +identity → ReLU
    - Si cambian los canales, proyecta con 1×1 (rama identidad).
    - El Dropout tras la primera activación rompe co-adaptaciones sin dañar la rama identidad.
    """
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8,
                 drop_p: float = 0.0, drop_spatial: bool = True):
        super().__init__()
        g1 = min(groups, out_ch)
        g2 = min(groups, out_ch)

        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1   = nn.GroupNorm(g1, out_ch)
        self.relu1 = nn.ReLU(inplace=True)
        self.drop  = _make_dropout(drop_p, spatial=drop_spatial)

        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2   = nn.GroupNorm(g2, out_ch)

        self.proj     = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.relu_out = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.proj(x)
        out = self.conv1(x); out = self.gn1(out); out = self.relu1(out); out = self.drop(out)
        out = self.conv2(out); out = self.gn2(out)
        out = out + identity
        return self.relu_out(out)


class ResUNetDropExp(nn.Module):
    """
    U-Net residual con Dropout y bottleneck expandible:
      Encoder: enc1 → pool → enc2 → pool → enc3 → pool
      Bottleneck: [4b → ch_bot] + (bot_blocks-1)×[ch_bot → ch_bot]
      Decoder: up3→cat(e3)→dec3 → up2→cat(e2)→dec2 → up1→cat(e1)→dec1 → out(1×1)
    + Opcional: activación final y salida residual (y = clamp(L + y, [0,1])).
    """
    def __init__(self, base_ch=32, groups=8,
                 drop_p_enc: float = 0.0, drop_p_bot: float = 0.0, drop_p_dec: float = 0.0,
                 drop_spatial: bool = True, bot_mult: float = 2.0, bot_blocks: int = 2,
                 final_act: str = "none", residual_out: bool = False):
        super().__init__()
        b = base_ch

        # --- Encoder ---
        self.enc1  = ResidualBlock(1,   b,   groups=groups, drop_p=drop_p_enc, drop_spatial=drop_spatial)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2  = ResidualBlock(b,   b*2, groups=groups, drop_p=drop_p_enc, drop_spatial=drop_spatial)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3  = ResidualBlock(b*2, b*4, groups=groups, drop_p=drop_p_enc, drop_spatial=drop_spatial)
        self.pool3 = nn.MaxPool2d(2)

        # --- Bottleneck expandido ---
        ch_bot = max(1, int(round(8 * b * float(bot_mult))))
        blocks = [ResidualBlock(b*4, ch_bot, groups=groups, drop_p=drop_p_bot, drop_spatial=drop_spatial)]
        for _ in range(max(0, bot_blocks - 1)):
            blocks.append(ResidualBlock(ch_bot, ch_bot, groups=groups, drop_p=drop_p_bot, drop_spatial=drop_spatial))
        self.bottleneck = nn.Sequential(*blocks)

        # --- Decoder ---
        self.up3  = nn.ConvTranspose2d(ch_bot, b*4, kernel_size=2, stride=2)
        self.dec3 = ResidualBlock(b*8, b*4, groups=groups, drop_p=drop_p_dec, drop_spatial=drop_spatial)

        self.up2  = nn.ConvTranspose2d(b*4, b*2, kernel_size=2, stride=2)
        self.dec2 = ResidualBlock(b*4, b*2, groups=groups, drop_p=drop_p_dec, drop_spatial=drop_spatial)

        self.up1  = nn.ConvTranspose2d(b*2, b,   kernel_size=2, stride=2)
        self.dec1 = ResidualBlock(b*2, b,   groups=groups, drop_p=drop_p_dec, drop_spatial=drop_spatial)

        self.out  = nn.Conv2d(b, 1, kernel_size=1)

        # Inicialización (se aplica con apply_init_from_args)
        self._init_type = "gauss"; self._init_mean = 0.0; self._init_std = -1.0

        # Mejoras de salida
        self.final_act = final_act
        self.residual_out = residual_out

    # ---- Inicialización gaussiana o Kaiming (He) ----
    def init_weights(self, init_type: str = "gauss", mean: float = 0.0, std: float = -1.0):
        """
        init_type = 'gauss':
          - std >= 0 → normal_(mean, std)
          - std <  0 → 'He-like': std = sqrt(2 / fan_in) (recomendado con ReLU)
        init_type = 'kaiming':
          - nn.init.kaiming_normal_(..., nonlinearity='relu')
        GroupNorm: gamma=1, beta=0; Bias: 0
        """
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
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def apply_init_from_args(self, init_type: str, mean: float, std: float):
        self.init_weights(init_type=init_type, mean=mean, std=std)

    def _apply_final(self, y):
        return torch.sigmoid(y) if self.final_act == "sigmoid" else y

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        bt = self.bottleneck(self.pool3(e3))

        d3 = self.up3(bt); d3 = torch.cat([d3, e3], dim=1); d3 = self.dec3(d3)
        d2 = self.up2(d3); d2 = torch.cat([d2, e2], dim=1); d2 = self.dec2(d2)
        d1 = self.up1(d2); d1 = torch.cat([d1, e1], dim=1); d1 = self.dec1(d1)
        y  = self.out(d1)
        y  = self._apply_final(y)
        if self.residual_out:
            # Aprende residuo: salida final = L + residuo, clamp en [0,1]
            y = torch.clamp(x + y, 0.0, 1.0)
        return y


# ----------------- Métricas de validación (no-diff) -----------------
def mse(a, b): return float(torch.mean((a - b) ** 2).item())

def psnr(a, b, data_range=1.0):
    m = torch.mean((a - b) ** 2).item()
    if m <= 1e-12: return 99.0
    return 10.0 * math.log10((data_range ** 2) / m)

def ssim_torch_metric(a, b, data_range=1.0):
    """SSIM de skimage (no-diferenciable) para logging/validación."""
    a_np = a.detach().cpu().numpy(); b_np = b.detach().cpu().numpy()
    if a_np.ndim == 4:
        vals = [ssim_skm(a_np[i,0], b_np[i,0], data_range=data_range) for i in range(a_np.shape[0])]
        return float(np.mean(vals))
    return float(ssim_skm(a_np[0], b_np[0], data_range=data_range))

def lpips_score_metric(a, b, net):
    """LPIPS como MÉTRICA (no grad). Si no hay lpips, devuelve NaN."""
    if not HAS_LPIPS or net is None: return float("nan")
    with torch.no_grad():
        A = a.repeat(1,3,1,1) * 2.0 - 1.0
        B = b.repeat(1,3,1,1) * 2.0 - 1.0
        v = net(A, B)
        return float(v.mean().item())


# ----------------- SSIM diferenciable (para loss) -----------------
def _gaussian_window(window_size: int, sigma: float, channels: int, device):
    """Crea un kernel gaussiano 2D separable normalizado para conv2d grouped."""
    coords  = torch.arange(window_size, dtype=torch.float32, device=device) - (window_size - 1)/2
    g1d     = torch.exp(-(coords**2) / (2*sigma*sigma))
    g1d     = (g1d / g1d.sum()).unsqueeze(1)                  # [ws,1]
    kernel2d = (g1d @ g1d.t())                                # [ws,ws]
    kernel2d = kernel2d / kernel2d.sum()
    kernel2d = kernel2d.view(1,1,window_size,window_size).repeat(channels,1,1,1)  # [C,1,ws,ws]
    return kernel2d

def ssim_loss(pred: torch.Tensor, target: torch.Tensor,
              data_range: float = 1.0, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Loss = 1 - SSIM_mean  (diferenciable). pred/target: [N,1,H,W] en [0,1]."""
    N, C, H, W = pred.shape
    device = pred.device
    ws = int(min(window_size, H, W))
    if ws % 2 == 0: ws -= 1
    if ws < 3: ws = 3
    window  = _gaussian_window(ws, sigma, C, device)
    pad     = ws // 2
    mu1     = F.conv2d(pred,   window, padding=pad, groups=C)
    mu2     = F.conv2d(target, window, padding=pad, groups=C)
    mu1_sq  = mu1 * mu1
    mu2_sq  = mu2 * mu2
    mu12    = mu1 * mu2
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

def ms_ssim_loss(pred, target, data_range=1.0, levels=3):
    """
    MS-SSIM muy ligero: promedia pérdidas SSIM a diferentes escalas (más peso al detalle fino).
    """
    weights = [0.5, 0.3, 0.2][:levels]
    loss = 0.0
    x, y = pred, target
    for w in weights:
        loss = loss + w * ssim_loss(x, y, data_range=data_range, window_size=11, sigma=1.5)
        if min(x.shape[-2:]) < 16:
            break
        x = F.avg_pool2d(x, 2, stride=2)
        y = F.avg_pool2d(y, 2, stride=2)
    return loss


# ----------------- LPIPS diferenciable (para loss) -----------------
def lpips_loss(pred: torch.Tensor, target: torch.Tensor, net) -> torch.Tensor:
    """LPIPS como LOSS (diferenciable vía 'pred')."""
    if not HAS_LPIPS or net is None:
        raise RuntimeError("LPIPS no disponible. Instala 'lpips' o ajusta --loss_type.")
    A = pred.repeat(1,3,1,1) * 2.0 - 1.0
    B = target.repeat(1,3,1,1) * 2.0 - 1.0
    v = net(A, B)  # [N,1,1,1]
    return v.mean()


# ----------------- Edge & Frequency reforzados -----------------
def charbonnier(x, eps=1e-6):
    """Norma Charbonnier: sqrt(x^2 + eps). Más robusta que L2, más estable que L1 pura."""
    return torch.sqrt(x * x + eps)

def _sobel_kernels(device):
    """Kernels Sobel fijos (normalizados) para gradiente en x/y."""
    kx = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32, device=device) / 8.0
    ky = torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=torch.float32, device=device) / 8.0
    return kx.view(1,1,3,3), ky.view(1,1,3,3)

def grad_mag(x):
    """Magnitud de gradiente √(gx²+gy²) con conv Sobel (x: [N,1,H,W])."""
    kx, ky = _sobel_kernels(x.device)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.sqrt(gx*gx + gy*gy + 1e-12)

def edge_loss(pred, target, eps=1e-6):
    """Edge loss con Charbonnier sobre diferencia de magnitudes de gradiente."""
    gp = grad_mag(pred)
    gt = grad_mag(target)
    return charbonnier(gp - gt, eps=eps).mean()

# Pirámide Laplaciana multi-escala
def _gauss5_kernel(device):
    k = torch.tensor([1,4,6,4,1], dtype=torch.float32, device=device)
    k = (k[:,None] @ k[None,:])  # 5x5
    k = (k / k.sum()).view(1,1,5,5)
    return k

def _blur(x):
    k = _gauss5_kernel(x.device)
    return F.conv2d(x, k, padding=2, groups=1)

def laplacian_pyramid_loss(pred, target, scales=3, weights=(0.25,0.35,0.40), eps=1e-6):
    """
    A cada escala: high = x - blur(x). Compara con Charbonnier y pondera más las escalas finas.
    """
    assert scales == len(weights), "weights debe tener 'scales' elementos"
    L = 0.0
    P, T = pred, target
    for s in range(scales):
        high_P = P - _blur(P)
        high_T = T - _blur(T)
        L = L + float(weights[s]) * charbonnier(high_P - high_T, eps=eps).mean()
        # Baja de escala (anti-alias): blur + subsampling 2x
        P = F.avg_pool2d(_blur(P), 2, stride=2, ceil_mode=False)
        T = F.avg_pool2d(_blur(T), 2, stride=2, ceil_mode=False)
    return L

# Fourier multibanda + FASE
def _fft_mag_phase(x):
    """Devuelve magnitud y parte compleja normalizada (para fase) en rfft2."""
    X = torch.fft.rfft2(x.squeeze(1), norm="ortho")        # [N,H,W2], complejo
    mag = X.abs()
    phase_unit = X / (mag + 1e-12)                         # unitario complejo (fase)
    return mag, phase_unit

def _make_annular_masks_like(mag, bands):
    """
    bands: lista de (low_frac, high_frac) en radio normalizado (0..1).
    Devuelve máscaras [len(bands), H, W2].
    """
    N, H, W2 = mag.shape
    yy = torch.linspace(-1, 1, H,  device=mag.device).view(H,1).expand(H,W2)
    xx = torch.linspace( 0, 1, W2, device=mag.device).view(1,W2).expand(H,W2)
    rr = torch.sqrt(xx*xx + yy*yy)   # radio aproximado en rfft
    masks = []
    for lo, hi in bands:
        m = ((rr >= lo) & (rr < hi)).float()
        masks.append(m)
    return torch.stack(masks, dim=0)   # [B,H,W2]

def fft_multiband_loss(pred, target,
                       bands=((0.25,0.50),(0.50,0.75),(0.75,1.01)),
                       band_weights=(0.20, 0.30, 0.50),
                       phase_weight=0.10):
    """
    Pérdida en magnitud FFT por anillos + término de fase (cosine distance) por anillos.
    Pesa más el anillo externo. phase_weight controla el peso relativo de la fase por banda.
    """
    Pm, Pu = _fft_mag_phase(pred)     # mag y compleja unitaria
    Tm, Tu = _fft_mag_phase(target)

    masks = _make_annular_masks_like(Pm, bands)   # [B,H,W2]
    loss = 0.0
    for w, m in zip(band_weights, masks):
        if w <= 0:
            continue
        m = m.unsqueeze(0)            # [1,H,W2] → broadcast con batch
        # Magnitud (L1 en HF)
        l_mag = ( (Pm - Tm).abs() * m ).sum() / (m.sum() + 1e-12)
        # Fase: 1 - cos_sim real (dot de complejos unitarios)
        cos = (Pu.real*Tu.real + Pu.imag*Tu.imag)
        l_phase = ( (1.0 - cos) * m ).sum() / (m.sum() + 1e-12)
        loss = loss + w * (l_mag + phase_weight * l_phase)
    return loss


# ----------------- Tolerancia a desalineación -----------------
def _shift_tensor(x, dy, dx):
    """
    Aplica un desplazamiento entero (dy, dx) a x replicando bordes,
    devolviendo SIEMPRE [N,1,H,W] con el mismo tamaño.
      dy>0 → abajo; dx>0 → derecha.
    """
    N,C,H,W = x.shape
    pad_t, pad_b = max(dy,0), max(-dy,0)
    pad_l, pad_r = max(dx,0), max(-dx,0)
    xpad = F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode="replicate")
    start_y = max(-dy, 0)
    start_x = max(-dx, 0)
    return xpad[:, :, start_y:start_y+H, start_x:start_x+W]

@torch.no_grad()
def _pick_best_shift(pred, target, inner_metric="edge", max_shift=2):
    """
    Explora desplazamientos enteros en [-max_shift, max_shift]² para TARGET,
    y elige el (dy,dx) que MINIMIZA una métrica simple (edge/mse/l1).
    Se hace en no_grad (selección discreta), luego se aplica ese shift a target
    para computar la pérdida con gradiente respecto a 'pred'.
    """
    best = None; best_val = 1e9
    for dy in range(-max_shift, max_shift+1):
        for dx in range(-max_shift, max_shift+1):
            t = _shift_tensor(target, dy, dx)
            if   inner_metric == "mse":  val = F.mse_loss(pred, t, reduction="mean").item()
            elif inner_metric == "l1":   val = F.l1_loss(pred,  t, reduction="mean").item()
            else:                        val = edge_loss(pred,  t).item()  # "edge" por defecto
            if val < best_val:
                best_val = val; best = (dy, dx)
    return best  # (dy, dx)


# ----------------- Constructor de la LOSS TOTAL -----------------
def make_loss_fn(loss_type: str,
                 w_mse: float, w_ssim: float, w_lpips: float,
                 w_edge: float, w_lap: float, w_fft: float,
                 lpips_net,
                 max_shift: int = 0, shift_metric: str = "edge",
                 use_ms: bool = False, hf_warmup: int = 5):
    """
    Ensambla la pérdida total:
      L_total =  [w_mse*MSE + w_ssim*(MS-)SSIM + w_lpips*LPIPS]  (main perceptual)
                + ramp * ( w_edge*L_edge + w_lap*L_pyr + w_fft*L_fft )
    Donde ramp ∈ [0,1] es una rampa lineal de warm-up durante 'hf_warmup' épocas.
    Además, si max_shift>0, se evalúa primero el mejor shift para el TARGET.
    """
    lt        = loss_type.lower()
    use_mse   = ("mse"   in lt) and (w_mse   > 0)
    use_ssim  = ("ssim"  in lt) and (w_ssim  > 0)
    use_lp    = ("lpips" in lt) and (w_lpips > 0)

    mse_fn = nn.MSELoss(reduction="mean") if use_mse else None

    # Parámetros por defecto de las pérdidas auxiliares
    fft_bands    = ((0.25,0.50),(0.50,0.75),(0.75,1.01))
    fft_bw       = (0.20, 0.30, 0.50)     # pesa más lo fino
    fft_phase_w  = 0.10                   # peso relativo de fase por banda
    pyr_scales   = 3
    pyr_weights  = (0.25,0.35,0.40)       # último nivel (más fino) pesa más

    # Estado interno para el warm-up
    state = {"epoch": 1, "warmup": max(1, int(hf_warmup))}
    def ramp():
        return min(1.0, state["epoch"] / state["warmup"]) if (w_edge>0 or w_lap>0 or w_fft>0) else 1.0

    def main_loss(pred, target):
        total = 0.0
        if use_mse: total += w_mse   * mse_fn(pred, target)
        if use_ssim:
            if use_ms:
                total += w_ssim * ms_ssim_loss(pred, target, data_range=1.0, levels=3)
            else:
                total += w_ssim * ssim_loss(pred, target, data_range=1.0, window_size=11, sigma=1.5)
        if use_lp:   total += w_lpips * lpips_loss(pred, target, lpips_net)
        return total

    def loss(pred, target):
        # 1) Mejor shift entero para el TARGET (si procede)
        if max_shift and max_shift > 0:
            dy, dx = _pick_best_shift(pred.detach(), target.detach(),
                                      inner_metric=shift_metric, max_shift=int(max_shift))
            target_shift = _shift_tensor(target, dy, dx)
        else:
            target_shift = target

        # 2) Pérdida perceptual principal
        L = main_loss(pred, target_shift)

        # 3) Términos edge/frecuencia con warm-up
        r = ramp()
        if w_edge > 0:
            L = L + (r * w_edge) * edge_loss(pred, target_shift)
        if w_lap  > 0:
            L = L + (r * w_lap)  * laplacian_pyramid_loss(pred, target_shift,
                                                          scales=pyr_scales, weights=pyr_weights)
        if w_fft  > 0:
            L = L + (r * w_fft)  * fft_multiband_loss(pred, target_shift,
                                                      bands=fft_bands, band_weights=fft_bw,
                                                      phase_weight=fft_phase_w)
        return L

    # Método para actualizar la época desde el bucle externo
    def set_epoch(e: int):
        state["epoch"] = max(1, int(e))
    loss.set_epoch = set_epoch  # atributo del closure

    return loss


# ----------------- I/O visual y evaluación -----------------
def save_triptych_png(save_path: Path, L, P, H):
    """Guarda [L|P|H] en 16-bit concatenado horizontalmente (útil para inspección rápida)."""
    L = np.clip(L, 0, 1); P = np.clip(P, 0, 1); H = np.clip(H, 0, 1)
    to_u16 = lambda x: (x * 65535.0 + 0.5).astype(np.uint16)
    trip = np.concatenate([to_u16(L), to_u16(P), to_u16(H)], axis=1)
    iio.imwrite(str(save_path), trip, extension=".png")

def run_eval(model, loader, device, out_dir: Path, split_name: str, max_triptychs: int, lpips_net):
    """Evalúa y guarda triptychs + CSV/JSON de métricas promedio."""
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


# ----------------- Bucle de entrenamiento -----------------
def train_one_epoch(model, loader, device, optim, loss_fn):
    model.train()
    t0 = time.time()
    losses = []
    for L, H in loader:
        L, H = L.to(device), H.to(device)
        optim.zero_grad(set_to_none=True)
        P = model(L)
        loss = loss_fn(P, H)
        loss.backward()
        optim.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)), time.time() - t0


# ----------------- Main -----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default=None, help="Carpeta del dataset o ruta absoluta.")
    ap.add_argument("--split_csv", type=str, default=None, help="CSV con pair_id,low_patch,high_patch,split.")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--verify", action="store_true", help="1 batch train + 1 batch eval + 3 triptychs y TorchScript.")
    ap.add_argument("--glob", type=str, default=None, help="Entrena todos los datasets que matcheen el patrón.")
    ap.add_argument("--max_triptychs", type=int, default=48)

    # Optimizador / normalización
    ap.add_argument("--lr", type=float, default=1e-3, help="Learning rate Adam.")
    ap.add_argument("--groups", type=int, default=8, help="#grupos para GroupNorm (robusto a batch pequeño).")
    ap.add_argument("--wd", type=float, default=0.0, help="Weight decay (L2). Sugerido: 1e-5 en datasets pequeños.")

    # Dropout
    ap.add_argument("--drop_p_enc", type=float, default=0.10, help="Dropout encoder (0.05–0.15 típico).")
    ap.add_argument("--drop_p_bot", type=float, default=0.20, help="Dropout bottleneck (0.15–0.30 típico).")
    ap.add_argument("--drop_p_dec", type=float, default=0.10, help="Dropout decoder (0.05–0.15 típico).")
    ap.add_argument("--drop_spatial", action="store_true", help="Usa Dropout2d (espacial).")

    # Bottleneck expansion
    ap.add_argument("--bot_mult", type=float, default=2.0, help="Multiplicador de canales en bottleneck (1.5–2.0 recomendado).")
    ap.add_argument("--bot_blocks", type=int, default=2, help="Bloques residuales en bottleneck (1–3 recomendado).")

    # Inicialización
    ap.add_argument("--init_type", type=str, default="gauss", choices=["gauss","kaiming"], help="Gauss controlada o Kaiming.")
    ap.add_argument("--init_mean", type=float, default=0.0, help="Media de inicialización gaussiana.")
    ap.add_argument("--init_std",  type=float, default=-1.0, help="STD; <0 → He-like: sqrt(2/fan_in).")

    # -------- Pérdida principal perceptual --------
    ap.add_argument("--loss_type", type=str, default="ssim+lpips",
                    help="mse | ssim | lpips | mse+ssim | mse+lpips | ssim+lpips | mse+ssim+lpips")
    ap.add_argument("--w_mse",   type=float, default=0.0,  help="Peso MSE (p.ej., 0.05 si quieres un término suave).")
    ap.add_argument("--w_ssim",  type=float, default=0.84, help="Peso SSIM (sugerido si usas ssim+lpips).")
    ap.add_argument("--w_lpips", type=float, default=0.16, help="Peso LPIPS (sugerido si usas ssim+lpips).")

    # -------- Edge/Freq extras --------
    ap.add_argument("--w_edge", type=float, default=0.50, help="Peso L_edge (gradiente Sobel + Charbonnier).")
    ap.add_argument("--w_lap",  type=float, default=0.25, help="Peso L_pyrLaplacian (multi-escala).")
    ap.add_argument("--w_fft",  type=float, default=0.25, help="Peso L_fft (Fourier multibanda + fase).")

    # -------- Tolerancia a desalineación --------
    ap.add_argument("--max_shift",    type=int, default=2, help="Shift entero tolerado ±k px (0=off).")
    ap.add_argument("--shift_metric", type=str, default="edge", choices=["edge","mse","l1"],
                    help="Métrica para escoger el mejor shift (solo selección, no grad).")

    # -------- Mejoras solicitadas --------
    ap.add_argument("--final_act", type=str, default="none", choices=["none","sigmoid"],
                    help="Activación final. 'sigmoid' asegura [0,1] y estabiliza el arranque.")
    ap.add_argument("--residual_out", action="store_true",
                    help="Salida = clamp(L + y, [0,1]) para aprender detalle fino como residuo.")
    ap.add_argument("--use_ms_ssim", action="store_true",
                    help="Usa MS-SSIM (3 escalas) en la pérdida en lugar de SSIM simple.")
    ap.add_argument("--hf_warmup", type=int, default=5,
                    help="Épocas de warm-up (rampa 0→1) para w_edge/w_lap/w_fft.")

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
        # *** IMPORTANTE: nueva carpeta de runs para fix10v2.0 ***
        run_dir = Path("runs") / "train_TOPN_fix10v2_0" / f"{ds_name}_{time.strftime('%Y%m%d-%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)

        # Logger humano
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
            "init_type": args.init_type, "init_mean": args.init_mean, "init_std": args.init_std,
            "loss_type": args.loss_type, "w_mse": args.w_mse, "w_ssim": args.w_ssim, "w_lpips": args.w_lpips,
            "w_edge": args.w_edge, "w_lap": args.w_lap, "w_fft": args.w_fft,
            "max_shift": args.max_shift, "shift_metric": args.shift_metric,
            "final_act": args.final_act, "residual_out": bool(args.residual_out),
            "use_ms_ssim": bool(args.use_ms_ssim), "hf_warmup": args.hf_warmup
        }
        (run_dir / "cfg_used.json").write_text(json.dumps(cfg, indent=2))

        # DataLoaders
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
                ds_eval = ds_train  # fallback

        loader_kwargs = dict(batch_size=batch_sz, shuffle=True, num_workers=workers,
                             pin_memory=False, persistent_workers=(workers>0))
        train_loader = DataLoader(ds_train, **loader_kwargs)
        eval_loader  = DataLoader(ds_eval,  batch_size=batch_sz, shuffle=False,
                                  num_workers=workers, pin_memory=False, persistent_workers=(workers>0))

        # Modelo + init (con mejoras de salida)
        model = ResUNetDropExp(base_ch=base_ch, groups=args.groups,
                               drop_p_enc=args.drop_p_enc, drop_p_bot=args.drop_p_bot, drop_p_dec=args.drop_p_dec,
                               drop_spatial=bool(args.drop_spatial),
                               bot_mult=args.bot_mult, bot_blocks=args.bot_blocks,
                               final_act=args.final_act, residual_out=bool(args.residual_out)).to(device)
        model.apply_init_from_args(args.init_type, args.init_mean, args.init_std)

        # LPIPS (si disponible)
        lpips_net = None
        if HAS_LPIPS:
            lpips_net = lpips.LPIPS(net='vgg').to(device).eval()

        # Loss total (perceptual + edge/freq + shift + warm-up + MS-SSIM opcional)
        loss_fn = make_loss_fn(args.loss_type,
                               args.w_mse, args.w_ssim, args.w_lpips,
                               args.w_edge, args.w_lap, args.w_fft,
                               lpips_net,
                               max_shift=args.max_shift, shift_metric=args.shift_metric,
                               use_ms=args.use_ms_ssim, hf_warmup=args.hf_warmup)

        # Optimizador
        optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

        # Info modelo
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"[INFO] Parámetros entrenables: {n_params:,}")
        log(f"[INFO] Loss: {args.loss_type} | w_mse={args.w_mse} w_ssim={args.w_ssim} w_lpips={args.w_lpips} | "
            f"w_edge={args.w_edge} w_lap={args.w_lap} w_fft={args.w_fft} | max_shift={args.max_shift} ({args.shift_metric})")
        log(f"[INFO] Drop(enc/bot/dec)={args.drop_p_enc}/{args.drop_p_bot}/{args.drop_p_dec} | spatial={bool(args.drop_spatial)} | wd={args.wd}")
        log(f"[INFO] Bottleneck mult={args.bot_mult} | blocks={args.bot_blocks} | init={args.init_type} (mean={args.init_mean}, std={args.init_std})")
        log(f"[INFO] FinalAct={args.final_act} | residual_out={bool(args.residual_out)} | use_ms_ssim={bool(args.use_ms_ssim)} | hf_warmup={args.hf_warmup}")

        # Verificación corta
        if args.verify:
            log(f"[VERIFY] dataset={ds_name}")
            model.train()
            L, H = next(iter(train_loader)); L, H = L.to(device), H.to(device)
            if hasattr(loss_fn, "set_epoch"): loss_fn.set_epoch(1)
            P = model(L)
            loss = float(loss_fn(P, H).item())
            p = psnr(P,H); s = ssim_torch_metric(P,H); l = lpips_score_metric(P,H, lpips_net)
            log(f"  train: LOSS={loss:.6f} | PSNR={p:.2f} SSIM={s:.4f} LPIPS={l:.4f}")

            trip_dir = run_dir / "triptychs_verify"; trip_dir.mkdir(exist_ok=True, parents=True)
            with torch.no_grad():
                L2, H2 = next(iter(eval_loader)); L2, H2 = L2.to(device), H2.to(device)
                P2 = model(L2)
                loss2 = float(loss_fn(P2, H2).item())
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
            if hasattr(loss_fn, "set_epoch"): loss_fn.set_epoch(epoch)
            t_loss, t_sec = train_one_epoch(model, train_loader, device, optim, loss_fn)

            # Eval por época (métricas no-diff)
            model.eval()
            ev_losses, ev_psnrs, ev_ssims, ev_lpips = [], [], [], []
            with torch.no_grad():
                for L, H in eval_loader:
                    L, H = L.to(device), H.to(device)
                    P = model(L)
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

            # Guardados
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

        # TorchScript final (dummy de 256×256)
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
