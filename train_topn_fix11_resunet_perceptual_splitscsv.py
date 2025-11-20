# train_topn_fix11_resunet_perceptual_splitscsv.py
# =============================================================================
# CPU-only. Entrena una ResU-Net con agresivo énfasis en detalles de ALTA FRECUENCIA.
# Este fix11 incrementa la "exigencia HF" sobre fix10 mediante:
#   - Fourier MULTIBANDA centrada en zonas muy altas (0.60–1.0) + término de FASE por banda.
#   - Pirámide Laplaciana multi-escala (3 niveles) con pesos más altos a las escalas finas.
#   - Gradiente con Charbonnier + Dirección de gradiente (cosine) en bordes marcados.
#   - Foco en bordes: pérdida ponderada por magnitud de gradiente del TARGET (penaliza más falsos NEGATIVOS).
#   - SSIM de ALTA-PASO (HP-SSIM): SSIM sobre componentes high-pass (x - blur(x)).
#   - Espectro radial 1D (pendiente/slope): iguala tendencia de potencia en la cola HF.
#   - Programa de RAMP-UP: aumenta pesos HF a lo largo del entrenamiento.
#   - Tolerancia a desalineación: búsqueda de mejor shift entero ±k antes de computar la pérdida.
#
# Carpetas de salida por run: runs/train_TOPN_fix11/<dataset_YYYYmmdd-HHMMSS>/
#   - train_log.txt, log.csv, cfg_used.json
#   - best.pt / last.pt, model_script.pt (TorchScript I/O 1×1×256×256)
#   - triptychs_<split>/trip_*.png (LOW|PRED|HIGH en 16-bit)
#   - <split>_metrics.csv, <split>_metrics_summary.json
#
# INSTALACIONES (solo si usas LPIPS):
#   pip install lpips
#
# PERFILES SUGERIDOS
# ------------------
# Verificación rápida (1 batch train + 1 batch eval + 3 triptychs):
#   python train_topn_fix11_resunet_perceptual_splitscsv.py \
#     --dataset patches_256_TOPN_581_NORM \
#     --split_csv patches_256_TOPN_581_NORM/splits.csv \
#     --verify \
#     --loss_type ssim+lpips --w_ssim 0.70 --w_lpips 0.30 \
#     --w_edge 0.60 --w_lap 0.50 --w_fft 0.80 \
#     --w_gdir 0.30 --w_edge_focus 0.30 --w_hpssim 0.30 --w_specslope 0.20 \
#     --max_shift 2 --shift_metric edge --hf_ramp --hf_ramp_start_pct 0.10 --hf_ramp_end_pct 0.70 \
#     --drop_p_enc 0.10 --drop_p_bot 0.20 --drop_p_dec 0.05 --drop_spatial \
#     --bot_mult 2.0 --bot_blocks 2 --init_type gauss --init_std -1
#
# Entrenamiento estricto HF (20 épocas):
#   python train_topn_fix11_resunet_perceptual_splitscsv.py \
#     --dataset patches_256_TOPN_581_NORM \
#     --split_csv patches_256_TOPN_581_NORM/splits.csv \
#     --epochs 20 \
#     --loss_type ssim+lpips --w_ssim 0.65 --w_lpips 0.35 \
#     --w_edge 0.70 --w_lap 0.55 --w_fft 0.95 \
#     --w_gdir 0.40 --w_edge_focus 0.35 --w_hpssim 0.35 --w_specslope 0.25 \
#     --max_shift 2 --shift_metric edge --hf_ramp --hf_ramp_start_pct 0.10 --hf_ramp_end_pct 0.80 \
#     --drop_p_enc 0.10 --drop_p_bot 0.20 --drop_p_dec 0.05 --drop_spatial \
#     --bot_mult 2.0 --bot_blocks 2 --init_type gauss --init_std -1 --wd 1e-5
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
    HAS_LPIPS = False

# ----------------- Utilidades básicas -----------------
def set_cpu_threads(n_threads: int):
    """Limita paralelismo de BLAS/OMP y PyTorch para estabilidad en CPU."""
    os.environ["OMP_NUM_THREADS"]        = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"]   = str(n_threads)
    os.environ["MKL_NUM_THREADS"]        = str(n_threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(n_threads)
    os.environ["NUMEXPR_NUM_THREADS"]    = str(n_threads)
    torch.set_num_threads(n_threads)

def set_seed(seed: int = 1337):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def load_best_autotune():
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
    """Resuelve rutas del CSV con lógica robusta (absolutas/relativas/prefijos repetidos/búsqueda por nombre)."""
    p = p.strip()
    if _exists(p) and os.path.isabs(p):
        return str(Path(p).resolve())
    ds_root = dataset_root.resolve(); ds_name = ds_root.name; parent = ds_root.parent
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
        if hits: return str(hits[0].resolve())
    return str((ds_root / p).resolve())

# ----------------- Dataset desde CSV único -----------------
class PairsFromCSV(Dataset):
    """Lee CSV con columnas low_patch/high_patch/split. Devuelve tensores [1,H,W] float32 en [0,1]."""
    def __init__(self, csv_path: Path, dataset_root: Path, split: str, mmap: bool = True):
        self.csv_path = Path(csv_path); self.dataset_root = Path(dataset_root); self.split = split; self.mmap = mmap
        df = pd.read_csv(self.csv_path)
        for col in ["low_patch","high_patch","split"]:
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
            msg = "\n".join([f"pair_id={pid} low='{l}' high='{h}'" for pid,l,h in missing[:10]])
            raise FileNotFoundError(f"[{split}] Faltan {len(missing)} archivos. Ejemplos:\n{msg}\nRevisa dataset_root: {self.dataset_root}")
        self.low, self.high = lows, highs
    def __len__(self): return len(self.low)
    def _load(self, p: str):
        return np.load(p, mmap_mode="r").astype(np.float32) if self.mmap else np.load(p).astype(np.float32)
    def __getitem__(self, idx):
        L = self._load(self.low[idx]); H = self._load(self.high[idx])
        if L.ndim == 2: L = L[None, ...]
        if H.ndim == 2: H = H[None, ...]
        return torch.from_numpy(L), torch.from_numpy(H)

# ----------------- Dropout helper -----------------
def _make_dropout(p: float, spatial: bool) -> nn.Module:
    if p is None or p <= 0.0: return nn.Identity()
    return nn.Dropout2d(p) if spatial else nn.Dropout(p)

# ----------------- Red: ResU-Net -----------------
class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8, drop_p: float = 0.0, drop_spatial: bool = True):
        super().__init__()
        g1 = min(groups, out_ch); g2 = min(groups, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g1, out_ch)
        self.relu1 = nn.ReLU(inplace=True)
        self.drop = _make_dropout(drop_p, spatial=drop_spatial)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g2, out_ch)
        self.proj = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.relu_out = nn.ReLU(inplace=True)
    def forward(self, x):
        identity = self.proj(x)
        out = self.conv1(x); out = self.gn1(out); out = self.relu1(out); out = self.drop(out)
        out = self.conv2(out); out = self.gn2(out)
        out = out + identity
        return self.relu_out(out)

class ResUNetDropExp(nn.Module):
    def __init__(self, base_ch=32, groups=8, drop_p_enc=0.0, drop_p_bot=0.0, drop_p_dec=0.0,
                 drop_spatial=True, bot_mult=2.0, bot_blocks=2):
        super().__init__(); b = base_ch
        self.enc1 = ResidualBlock(1, b, groups, drop_p_enc, drop_spatial); self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ResidualBlock(b, b*2, groups, drop_p_enc, drop_spatial); self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ResidualBlock(b*2, b*4, groups, drop_p_enc, drop_spatial); self.pool3 = nn.MaxPool2d(2)
        ch_bot = max(1, int(round(8*b*float(bot_mult))))
        blocks = [ResidualBlock(b*4, ch_bot, groups, drop_p_bot, drop_spatial)]
        for _ in range(max(0, bot_blocks-1)):
            blocks.append(ResidualBlock(ch_bot, ch_bot, groups, drop_p_bot, drop_spatial))
        self.bottleneck = nn.Sequential(*blocks)
        self.up3 = nn.ConvTranspose2d(ch_bot, b*4, 2, 2); self.dec3 = ResidualBlock(b*8, b*4, groups, drop_p_dec, drop_spatial)
        self.up2 = nn.ConvTranspose2d(b*4, b*2, 2, 2);   self.dec2 = ResidualBlock(b*4, b*2, groups, drop_p_dec, drop_spatial)
        self.up1 = nn.ConvTranspose2d(b*2, b, 2, 2);     self.dec1 = ResidualBlock(b*2, b, groups, drop_p_dec, drop_spatial)
        self.out = nn.Conv2d(b, 1, kernel_size=1)
        self._init_type = "gauss"; self._init_mean = 0.0; self._init_std = -1.0
    def init_weights(self, init_type="gauss", mean=0.0, std=-1.0):
        self._init_type=init_type; self._init_mean=float(mean); self._init_std=float(std)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                if init_type == "kaiming": nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                else:
                    if std is not None and std >= 0.0: nn.init.normal_(m.weight, mean=mean, std=std)
                    else:
                        fan_in = nn.init._calculate_correct_fan(m.weight, mode='fan_in')
                        he_std = math.sqrt(2.0/max(1.0,fan_in)); nn.init.normal_(m.weight, mean=mean, std=he_std)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm): nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
    def apply_init_from_args(self, init_type, mean, std): self.init_weights(init_type, mean, std)
    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool1(e1)); e3 = self.enc3(self.pool2(e2)); bt = self.bottleneck(self.pool3(e3))
        d3 = self.up3(bt); d3 = torch.cat([d3, e3], dim=1); d3 = self.dec3(d3)
        d2 = self.up2(d3); d2 = torch.cat([d2, e2], dim=1); d2 = self.dec2(d2)
        d1 = self.up1(d2); d1 = torch.cat([d1, e1], dim=1); d1 = self.dec1(d1)
        return self.out(d1)

# ----------------- Métricas de validación -----------------
def mse(a,b): return float(torch.mean((a-b)**2).item())

def psnr(a,b,data_range=1.0):
    m = torch.mean((a-b)**2).item();
    if m <= 1e-12: return 99.0
    return 10.0*math.log10((data_range**2)/m)

def ssim_torch_metric(a,b,data_range=1.0):
    a_np=a.detach().cpu().numpy(); b_np=b.detach().cpu().numpy()
    if a_np.ndim==4:
        vals=[ssim_skm(a_np[i,0], b_np[i,0], data_range=data_range) for i in range(a_np.shape[0])]
        return float(np.mean(vals))
    return float(ssim_skm(a_np[0], b_np[0], data_range=data_range))

def lpips_score_metric(a,b,net):
    if not HAS_LPIPS or net is None: return float("nan")
    with torch.no_grad():
        A=a.repeat(1,3,1,1)*2.0-1.0; B=b.repeat(1,3,1,1)*2.0-1.0; v=net(A,B)
        return float(v.mean().item())

# ----------------- SSIM diferenciable -----------------
def _gaussian_window(window_size:int, sigma:float, channels:int, device):
    coords=torch.arange(window_size, dtype=torch.float32, device=device)-(window_size-1)/2
    g1d=torch.exp(-(coords**2)/(2*sigma*sigma)); g1d=(g1d/g1d.sum()).unsqueeze(1)
    k=(g1d @ g1d.t()); k=k/k.sum(); k=k.view(1,1,window_size,window_size).repeat(channels,1,1,1)
    return k

def ssim_loss(pred,target,data_range=1.0,window_size=11,sigma=1.5):
    N,C,H,W=pred.shape; device=pred.device
    ws=int(min(window_size,H,W)); ws=ws-1 if ws%2==0 else ws; ws=max(ws,3)
    k=_gaussian_window(ws,sigma,C,device); pad=ws//2
    mu1=F.conv2d(pred,k,padding=pad,groups=C); mu2=F.conv2d(target,k,padding=pad,groups=C)
    mu1_sq=mu1*mu1; mu2_sq=mu2*mu2; mu12=mu1*mu2
    s1=F.conv2d(pred*pred,k,padding=pad,groups=C)-mu1_sq
    s2=F.conv2d(target*target,k,padding=pad,groups=C)-mu2_sq
    s12=F.conv2d(pred*target,k,padding=pad,groups=C)-mu12
    C1=(0.01*data_range)**2; C2=(0.03*data_range)**2
    num=(2*mu12+C1)*(2*s12+C2); den=(mu1_sq+mu2_sq+C1)*(s1+s2+C2)
    ssim_map=num/(den+1e-12); return 1.0-ssim_map.mean().clamp(0.0,1.0)

# ----------------- LPIPS diferenciable -----------------
def lpips_loss(pred,target,net):
    if not HAS_LPIPS or net is None: raise RuntimeError("LPIPS no disponible; ajusta --loss_type.")
    A=pred.repeat(1,3,1,1)*2.0-1.0; B=target.repeat(1,3,1,1)*2.0-1.0
    return net(A,B).mean()

# ----------------- Pérdidas HF reforzadas -----------------

def charbonnier(x, eps=1e-6): return torch.sqrt(x*x + eps)

def _sobel_kernels(device):
    kx=torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]],dtype=torch.float32,device=device)/8.0
    ky=torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]],dtype=torch.float32,device=device)/8.0
    return kx.view(1,1,3,3), ky.view(1,1,3,3)

def grad_components(x):
    kx,ky=_sobel_kernels(x.device); gx=F.conv2d(x,kx,padding=1); gy=F.conv2d(x,ky,padding=1); return gx,gy

def grad_mag(x):
    gx,gy=grad_components(x); return torch.sqrt(gx*gx + gy*gy + 1e-12)

def edge_loss(pred,target,eps=1e-6):
    gp=grad_mag(pred); gt=grad_mag(target); return charbonnier(gp-gt, eps=eps).mean()

# Foco en bordes: pondera el error por magnitud de gradiente del TARGET

def edge_focus_l1(pred,target,alpha=1.0,eps=1e-6):
    """alpha controla el realce de bordes (>=1)."""
    w=grad_mag(target)  # [N,1,H,W]
    # normaliza a [0,1] por batch
    w=(w - w.amin(dim=(2,3),keepdim=True)) / (w.amax(dim=(2,3),keepdim=True)-w.amin(dim=(2,3),keepdim=True)+1e-12)
    w = w.pow(alpha)  # realce
    return charbonnier((pred-target)*w, eps=eps).mean()

# Dirección de gradiente: 1 - cos(∠∇P, ∠∇H), solo donde hay borde en TARGET

def grad_dir_loss(pred,target,thr_q=0.7):
    gx_p,gy_p=grad_components(pred); gx_t,gy_t=grad_components(target)
    mag_t=torch.sqrt(gx_t*gx_t+gy_t*gy_t+1e-12)
    # umbral por cuantíl (por batch)
    with torch.no_grad():
        q=torch.quantile(mag_t.flatten(start_dim=2), thr_q, dim=2, keepdim=True)
    mask=(mag_t>=q).float()
    dot=gx_p*gx_t + gy_p*gy_t
    mag_p=torch.sqrt(gx_p*gx_p+gy_p*gy_p+1e-12)
    cos=dot/(mag_p*mag_t)
    return ((1.0-cos)*mask).sum()/ (mask.sum()+1e-12)

# Pirámide Laplaciana multi-escala

def _gauss5_kernel(device):
    k=torch.tensor([1,4,6,4,1],dtype=torch.float32,device=device); k=(k[:,None]@k[None,:])
    k=(k/k.sum()).view(1,1,5,5); return k

def _blur(x):
    k=_gauss5_kernel(x.device); return F.conv2d(x,k,padding=2,groups=1)

def laplacian_pyramid_loss(pred,target,scales=3,weights=(0.20,0.30,0.50),eps=1e-6):
    assert scales==len(weights), "weights debe tener 'scales' elementos"
    L=0.0; P=pred; T=target
    for s in range(scales):
        high_P=P-_blur(P); high_T=T-_blur(T)
        L=L+float(weights[s])*charbonnier(high_P-high_T, eps=eps).mean()
        P=F.avg_pool2d(_blur(P),2); T=F.avg_pool2d(_blur(T),2)
    return L

# HP-SSIM: SSIM sobre componentes high-pass

def hp_ssim_loss(pred,target,window_size=7,sigma=1.0):
    hp_p=pred-_blur(pred); hp_t=target-_blur(target)
    return ssim_loss(hp_p, hp_t, window_size=window_size, sigma=sigma)

# FFT multibanda MUY alta + fase

def _fft_mag_phase(x):
    X=torch.fft.rfft2(x.squeeze(1), norm="ortho")
    mag=X.abs(); phase_unit = X/(mag+1e-12)
    return mag, phase_unit

def _make_annular_masks_like(mag,bands):
    N,H,W2=mag.shape; yy=torch.linspace(-1,1,H,device=mag.device).view(H,1).expand(H,W2)
    xx=torch.linspace(0,1,W2,device=mag.device).view(1,W2).expand(H,W2)
    rr=torch.sqrt(xx*xx+yy*yy)
    masks=[]
    for lo,hi in bands:
        m=((rr>=lo)&(rr<hi)).float(); masks.append(m)
    return torch.stack(masks,dim=0)

def fft_multiband_loss(pred,target,
                       bands=((0.60,0.80),(0.80,0.95),(0.95,1.01)),
                       band_weights=(0.25,0.35,0.40),
                       phase_weight=0.15):
    Pm,Pu=_fft_mag_phase(pred); Tm,Tu=_fft_mag_phase(target)
    masks=_make_annular_masks_like(Pm,bands)
    loss=0.0
    for w,m in zip(band_weights,masks):
        if w<=0: continue
        m=m.unsqueeze(0)
        l_mag=((Pm-Tm).abs()*m).sum()/(m.sum()+1e-12)
        cos=(Pu.real*Tu.real + Pu.imag*Tu.imag)
        l_phase=((1.0-cos)*m).sum()/(m.sum()+1e-12)
        loss=loss + w*(l_mag + phase_weight*l_phase)
    return loss

# Espectro radial 1D (slope en log-potencia)

def spectral_slope_loss(pred,target,n_bins=16,hi_start=0.60):
    Pm,_=_fft_mag_phase(pred); Tm,_=_fft_mag_phase(target)
    N,H,W2=Pm.shape
    yy=torch.linspace(-1,1,H,device=Pm.device).view(H,1).expand(H,W2)
    xx=torch.linspace(0,1,W2,device=Pm.device).view(1,W2).expand(H,W2)
    rr=torch.sqrt(xx*xx+yy*yy)
    bins=torch.linspace(hi_start,1.01,n_bins+1,device=Pm.device)
    loss=0.0; count=0
    for i in range(n_bins):
        lo,hi=bins[i].item(), bins[i+1].item()
        m=((rr>=lo)&(rr<hi)).float()
        denom=m.sum()
        if denom<=0: continue
        # log-potencia media por anillo
        p_mean=((torch.log(Pm+1e-9))*m).sum()/denom
        t_mean=((torch.log(Tm+1e-9))*m).sum()/denom
        loss = loss + (p_mean - t_mean).abs()
        count += 1
    return loss/(count+1e-12)

# ----------------- Tolerancia a desalineación -----------------

def _shift_tensor(x, dy, dx):
    N,C,H,W=x.shape
    pad_t,pad_b=max(dy,0),max(-dy,0); pad_l,pad_r=max(dx,0),max(-dx,0)
    xpad=F.pad(x,(pad_l,pad_r,pad_t,pad_b),mode="replicate")
    sy=max(-dy,0); sx=max(-dx,0)
    return xpad[:,:,sy:sy+H, sx:sx+W]

@torch.no_grad()
def _pick_best_shift(pred,target,inner_metric="edge",max_shift=2):
    best=None; best_val=1e9
    for dy in range(-max_shift,max_shift+1):
        for dx in range(-max_shift,max_shift+1):
            t=_shift_tensor(target,dy,dx)
            if inner_metric=="mse": val=F.mse_loss(pred,t).item()
            elif inner_metric=="l1": val=F.l1_loss(pred,t).item()
            else: val=edge_loss(pred,t).item()
            if val<best_val: best_val=val; best=(dy,dx)
    return best

# ----------------- Pérdida TOTAL con RAMP-UP HF -----------------
class StrictHFLoss:
    """Agrupa términos perceptuales + HF y permite ramp-up de pesos HF durante el entrenamiento."""
    def __init__(self, loss_type,
                 w_mse,w_ssim,w_lpips,
                 w_edge,w_lap,w_fft,
                 w_gdir,w_edge_focus,w_hpssim,w_specslope,
                 lpips_net,
                 max_shift=0, shift_metric="edge",
                 hf_ramp=False, hf_ramp_start_pct=0.2, hf_ramp_end_pct=0.8, hf_boost_max=1.7):
        lt=loss_type.lower()
        self.use_mse=("mse" in lt) and (w_mse>0); self.use_ssim=("ssim" in lt) and (w_ssim>0)
        self.use_lp=("lpips" in lt) and (w_lpips>0)
        self.mse_fn = nn.MSELoss(reduction="mean") if self.use_mse else None
        self.w_mse=w_mse; self.w_ssim=w_ssim; self.w_lpips=w_lpips
        self.w_edge=w_edge; self.w_lap=w_lap; self.w_fft=w_fft
        self.w_gdir=w_gdir; self.w_edge_focus=w_edge_focus; self.w_hpssim=w_hpssim; self.w_specslope=w_specslope
        self.lpips_net=lpips_net
        self.max_shift=int(max_shift); self.shift_metric=shift_metric
        # ramp params
        self.hf_ramp=hf_ramp; self.ramp_s=hf_ramp_start_pct; self.ramp_e=hf_ramp_end_pct; self.boost_max=hf_boost_max
        self._boost=1.0  # valor actual (se actualiza vía set_epoch)
    def set_epoch(self, epoch:int, total_epochs:int):
        if not self.hf_ramp or total_epochs<=1: self._boost=1.0; return
        t=epoch/float(max(1,total_epochs-1))  # 0..1
        if t<=self.ramp_s: self._boost=1.0
        elif t>=self.ramp_e: self._boost=self.boost_max
        else:
            u=(t-self.ramp_s)/(self.ramp_e-self.ramp_s)  # 0..1
            self._boost = 1.0 + u*(self.boost_max-1.0)
    def _main_loss(self, pred,target):
        total=0.0
        if self.use_mse:  total+= self.w_mse  * self.mse_fn(pred,target)
        if self.use_ssim: total+= self.w_ssim * ssim_loss(pred,target, data_range=1.0, window_size=11, sigma=1.5)
        if self.use_lp:   total+= self.w_lpips* lpips_loss(pred,target,self.lpips_net)
        return total
    def __call__(self, pred,target):
        # 1) Mejor shift (si aplica)
        if self.max_shift>0:
            dy,dx=_pick_best_shift(pred.detach(), target.detach(), inner_metric=self.shift_metric, max_shift=self.max_shift)
            target=_shift_tensor(target,dy,dx)
        # 2) Pérdida principal
        L=self._main_loss(pred,target)
        # 3) Términos HF con boost
        b=self._boost
        if self.w_edge>0:        L=L + (self.w_edge*b)        * edge_loss(pred,target)
        if self.w_lap>0:         L=L + (self.w_lap*b)         * laplacian_pyramid_loss(pred,target, scales=3, weights=(0.20,0.30,0.50))
        if self.w_fft>0:         L=L + (self.w_fft*b)         * fft_multiband_loss(pred,target, bands=((0.60,0.80),(0.80,0.95),(0.95,1.01)), band_weights=(0.25,0.35,0.40), phase_weight=0.15)
        if self.w_gdir>0:        L=L + (self.w_gdir*b)        * grad_dir_loss(pred,target,thr_q=0.7)
        if self.w_edge_focus>0:  L=L + (self.w_edge_focus*b)  * edge_focus_l1(pred,target,alpha=1.2)
        if self.w_hpssim>0:      L=L + (self.w_hpssim*b)      * hp_ssim_loss(pred,target,window_size=7,sigma=1.0)
        if self.w_specslope>0:   L=L + (self.w_specslope*b)   * spectral_slope_loss(pred,target,n_bins=16,hi_start=0.60)
        return L

# ----------------- I/O visual y evaluación -----------------

def save_triptych_png(save_path: Path, L, P, H):
    L=np.clip(L,0,1); P=np.clip(P,0,1); H=np.clip(H,0,1)
    to_u16=lambda x: (x*65535.0+0.5).astype(np.uint16)
    trip=np.concatenate([to_u16(L),to_u16(P),to_u16(H)],axis=1)
    iio.imwrite(str(save_path), trip, extension=".png")

def run_eval(model, loader, device, out_dir: Path, split_name: str, max_triptychs: int, lpips_net):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows=[]; model.eval()
    with torch.no_grad():
        for bidx,(L,H) in enumerate(loader):
            L,H=L.to(device),H.to(device); P=model(L)
            m=mse(P,H); p=psnr(P,H); s=ssim_torch_metric(P,H); l=lpips_score_metric(P,H,lpips_net)
            if bidx<max_triptychs and L.shape[0]>0:
                save_triptych_png(out_dir/f"trip_{bidx:06d}_psnr{p:.2f}_ssim{s:.4f}_lpips{l:.4f}.png",
                                  L[0,0].cpu().numpy(), P[0,0].cpu().numpy(), H[0,0].cpu().numpy())
            rows.append({"batch_idx":bidx,"MSE":m,"PSNR":p,"SSIM":s,"LPIPS":l})
    df=pd.DataFrame(rows); out_csv=out_dir.parent/f"{split_name}_metrics.csv"; df.to_csv(out_csv,index=False)
    summary={k:float(df[k].mean()) for k in ["MSE","PSNR","SSIM","LPIPS"] if k in df}
    (out_dir.parent/f"{split_name}_metrics_summary.json").write_text(json.dumps(summary,indent=2))
    if split_name.lower()=="test": df.to_csv(out_dir.parent/"test_metrics.csv",index=False)
    return summary

# ----------------- Entrenamiento -----------------

def train_one_epoch(model, loader, device, optim, loss_obj, epoch=None, total_epochs=None):
    model.train(); t0=time.time(); losses=[]
    if hasattr(loss_obj, 'set_epoch') and (epoch is not None) and (total_epochs is not None):
        loss_obj.set_epoch(epoch, total_epochs)
    for L,H in loader:
        L,H=L.to(device),H.to(device)
        optim.zero_grad(set_to_none=True)
        P=model(L)
        loss=loss_obj(P,H)
        loss.backward(); optim.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)), time.time()-t0

# ----------------- Main -----------------

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default=None)
    ap.add_argument("--split_csv", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--glob", type=str, default=None)
    ap.add_argument("--max_triptychs", type=int, default=48)

    # Optimizador
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--groups", type=int, default=8)
    ap.add_argument("--wd", type=float, default=0.0)

    # Dropout
    ap.add_argument("--drop_p_enc", type=float, default=0.10)
    ap.add_argument("--drop_p_bot", type=float, default=0.20)
    ap.add_argument("--drop_p_dec", type=float, default=0.10)
    ap.add_argument("--drop_spatial", action="store_true")

    # Bottleneck expansion
    ap.add_argument("--bot_mult", type=float, default=2.0)
    ap.add_argument("--bot_blocks", type=int, default=2)

    # Inicialización
    ap.add_argument("--init_type", type=str, default="gauss", choices=["gauss","kaiming"])
    ap.add_argument("--init_mean", type=float, default=0.0)
    ap.add_argument("--init_std", type=float, default=-1.0)

    # Pérdida principal perceptual
    ap.add_argument("--loss_type", type=str, default="ssim+lpips")
    ap.add_argument("--w_mse", type=float, default=0.0)
    ap.add_argument("--w_ssim", type=float, default=0.70)
    ap.add_argument("--w_lpips", type=float, default=0.30)

    # HF reforzado (por defecto más agresivo que fix10)
    ap.add_argument("--w_edge", type=float, default=0.60)
    ap.add_argument("--w_lap", type=float, default=0.50)
    ap.add_argument("--w_fft", type=float, default=0.80)
    ap.add_argument("--w_gdir", type=float, default=0.30)
    ap.add_argument("--w_edge_focus", type=float, default=0.30)
    ap.add_argument("--w_hpssim", type=float, default=0.30)
    ap.add_argument("--w_specslope", type=float, default=0.20)

    # Tolerancia a desalineación
    ap.add_argument("--max_shift", type=int, default=2)
    ap.add_argument("--shift_metric", type=str, default="edge", choices=["edge","mse","l1"])

    # Ramp-up de pesos HF
    ap.add_argument("--hf_ramp", action="store_true", help="Activa boost progresivo de términos HF")
    ap.add_argument("--hf_ramp_start_pct", type=float, default=0.20)
    ap.add_argument("--hf_ramp_end_pct", type=float, default=0.80)
    ap.add_argument("--hf_boost_max", type=float, default=1.7)

    args=ap.parse_args()

    # Autotune + reproducibilidad
    best=load_best_autotune()
    base_ch=int(best.get("base_ch",32)); threads=int(best.get("threads",16))
    workers=int(best.get("workers",0)); batch_sz=int(best.get("batch_size",8))
    set_cpu_threads(threads); set_seed(1337); device=torch.device("cpu")

    def run_for_dataset(ds_root:Path, csv_path:Path):
        ds_name=ds_root.name
        run_dir=Path("runs")/"train_TOPN_fix11"/f"{ds_name}_{time.strftime('%Y%m%d-%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)
        log_txt=(run_dir/"train_log.txt").open("w", buffering=1)
        def log(s): print(s); print(s, file=log_txt, flush=True)
        cfg={
            "dataset_root":str(ds_root.resolve()),
            "split_csv":str(Path(csv_path).resolve()),
            "base_ch":base_ch, "threads":threads, "workers":workers, "batch_size":batch_sz,
            "epochs":args.epochs, "verify":args.verify, "max_triptychs":args.max_triptychs,
            "lpips":HAS_LPIPS, "lr":args.lr, "groups":args.groups, "weight_decay":args.wd,
            "drop_p_enc":args.drop_p_enc, "drop_p_bot":args.drop_p_bot, "drop_p_dec":args.drop_p_dec,
            "drop_spatial":bool(args.drop_spatial), "bot_mult":args.bot_mult, "bot_blocks":args.bot_blocks,
            "init_type":args.init_type, "init_mean":args.init_mean, "init_std":args.init_std,
            "loss_type":args.loss_type, "w_mse":args.w_mse, "w_ssim":args.w_ssim, "w_lpips":args.w_lpips,
            "w_edge":args.w_edge, "w_lap":args.w_lap, "w_fft":args.w_fft,
            "w_gdir":args.w_gdir, "w_edge_focus":args.w_edge_focus, "w_hpssim":args.w_hpssim, "w_specslope":args.w_specslope,
            "max_shift":args.max_shift, "shift_metric":args.shift_metric,
            "hf_ramp":bool(args.hf_ramp), "hf_ramp_start_pct":args.hf_ramp_start_pct,
            "hf_ramp_end_pct":args.hf_ramp_end_pct, "hf_boost_max":args.hf_boost_max
        }
        (run_dir/"cfg_used.json").write_text(json.dumps(cfg, indent=2))

        # Data
        try:
            ds_train=PairsFromCSV(csv_path, ds_root, split="train", mmap=True)
        except Exception as e:
            raise RuntimeError(f"Error preparando split 'train' para {ds_name}: {e}")
        try:
            ds_eval=PairsFromCSV(csv_path, ds_root, split="eval", mmap=True)
        except Exception:
            try:
                ds_eval=PairsFromCSV(csv_path, ds_root, split="test", mmap=True)
            except Exception:
                ds_eval=ds_train
        loader_kwargs=dict(batch_size=batch_sz, shuffle=True, num_workers=workers,
                           pin_memory=False, persistent_workers=(workers>0))
        train_loader=DataLoader(ds_train, **loader_kwargs)
        eval_loader=DataLoader(ds_eval, batch_size=batch_sz, shuffle=False,
                               num_workers=workers, pin_memory=False, persistent_workers=(workers>0))

        # Modelo
        model=ResUNetDropExp(base_ch=base_ch, groups=args.groups,
                             drop_p_enc=args.drop_p_enc, drop_p_bot=args.drop_p_bot, drop_p_dec=args.drop_p_dec,
                             drop_spatial=bool(args.drop_spatial), bot_mult=args.bot_mult, bot_blocks=args.bot_blocks).to(device)
        model.apply_init_from_args(args.init_type, args.init_mean, args.init_std)

        # LPIPS
        lpips_net=None
        if HAS_LPIPS: lpips_net=lpips.LPIPS(net='vgg').to(device).eval()

        # Pérdida total (con ramp-up HF opcional)
        loss_obj=StrictHFLoss(args.loss_type, args.w_mse,args.w_ssim,args.w_lpips,
                              args.w_edge,args.w_lap,args.w_fft,
                              args.w_gdir,args.w_edge_focus,args.w_hpssim,args.w_specslope,
                              lpips_net,
                              max_shift=args.max_shift, shift_metric=args.shift_metric,
                              hf_ramp=bool(args.hf_ramp), hf_ramp_start_pct=args.hf_ramp_start_pct,
                              hf_ramp_end_pct=args.hf_ramp_end_pct, hf_boost_max=args.hf_boost_max)

        optim=torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

        # Info
        n_params=sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"[INFO] Parámetros entrenables: {n_params:,}")
        log(f"[INFO] Loss: {args.loss_type} | w_mse={args.w_mse} w_ssim={args.w_ssim} w_lpips={args.w_lpips}")
        log(f"[INFO] HF: edge={args.w_edge} lap={args.w_lap} fft={args.w_fft} gdir={args.w_gdir} edge_focus={args.w_edge_focus} hpSSIM={args.w_hpssim} specslope={args.w_specslope}")
        log(f"[INFO] shift ±{args.max_shift} ({args.shift_metric}) | ramp={bool(args.hf_ramp)} [{args.hf_ramp_start_pct}→{args.hf_ramp_end_pct}] x{args.hf_boost_max}")
        log(f"[INFO] Drop(enc/bot/dec)={args.drop_p_enc}/{args.drop_p_bot}/{args.drop_p_dec} | spatial={bool(args.drop_spatial)} | wd={args.wd}")
        log(f"[INFO] Bottleneck mult={args.bot_mult} | blocks={args.bot_blocks} | init={args.init_type} (std={args.init_std})")

        if args.verify:
            log(f"[VERIFY] dataset={ds_name}")
            model.train(); L,H=next(iter(train_loader)); L,H=L.to(device),H.to(device)
            loss_obj.set_epoch(0,1)
            P=model(L); loss=float(loss_obj(P,H).item()); p=psnr(P,H); s=ssim_torch_metric(P,H); l=lpips_score_metric(P,H,lpips_net)
            log(f"  train: LOSS={loss:.6f} | PSNR={p:.2f} SSIM={s:.4f} LPIPS={l:.4f}")
            trip_dir=run_dir/"triptychs_verify"; trip_dir.mkdir(parents=True, exist_ok=True)
            with torch.no_grad():
                L2,H2=next(iter(eval_loader)); L2,H2=L2.to(device),H2.to(device)
                P2=model(L2); loss2=float(loss_obj(P2,H2).item()); p2=psnr(P2,H2); s2=ssim_torch_metric(P2,H2); l2=lpips_score_metric(P2,H2,lpips_net)
                log(f"  eval : LOSS={loss2:.6f} | PSNR={p2:.2f} SSIM={s2:.4f} LPIPS={l2:.4f}")
                for k in range(min(3,L2.shape[0])):
                    save_triptych_png(trip_dir/f"verify_{k:02d}.png", L2[k,0].cpu().numpy(), P2[k,0].cpu().numpy(), H2[k,0].cpu().numpy())
            traced=torch.jit.trace(model, L2[:1]); traced.save(str(run_dir/"model_script.pt"))
            log("  ✓ Verificación completada y TorchScript guardado.")
            log_txt.close(); return

        # Entrenamiento completo
        log_csv=(run_dir/"log.csv").open("w", newline="");
        logw=csv.DictWriter(log_csv, fieldnames=["epoch","train_LOSS","val_MSE","val_PSNR","val_SSIM","val_LPIPS","epoch_time_s"])
        logw.writeheader()
        best_psnr=-1.0; best_path=run_dir/"best.pt"
        for epoch in range(1, args.epochs+1):
            t_loss,t_sec = train_one_epoch(model, train_loader, device, optim, loss_obj, epoch=epoch-1, total_epochs=args.epochs)
            model.eval(); ev_losses,ev_psnrs,ev_ssims,ev_lpips=[],[],[],[]
            with torch.no_grad():
                for L,H in eval_loader:
                    L,H=L.to(device),H.to(device); P=model(L)
                    ev_losses.append(mse(P,H)); ev_psnrs.append(psnr(P,H)); ev_ssims.append(ssim_torch_metric(P,H)); ev_lpips.append(lpips_score_metric(P,H,lpips_net))
            val_mse=float(np.mean(ev_losses)); val_psnr=float(np.mean(ev_psnrs)); val_ssim=float(np.mean(ev_ssims));
            val_lp=float(np.nanmean(ev_lpips)) if any([not math.isnan(x) for x in ev_lpips]) else float("nan")
            log_line={"epoch":epoch, "train_LOSS":t_loss, "val_MSE":val_mse, "val_PSNR":val_psnr, "val_SSIM":val_ssim, "val_LPIPS":val_lp, "epoch_time_s":t_sec}
            log(f"[{epoch:02d}/{args.epochs}] LOSS={t_loss:.6f} | val_MSE={val_mse:.6f} val_PSNR={val_psnr:.2f} val_SSIM={val_ssim:.4f} val_LPIPS={val_lp:.4f} ({t_sec:.1f}s)")
            logw.writerow(log_line); log_csv.flush()
            torch.save({"model":model.state_dict(), "cfg":cfg}, run_dir/"last.pt")
            if val_psnr>best_psnr:
                best_psnr=val_psnr; torch.save({"model":model.state_dict(), "cfg":cfg, "best_psnr":best_psnr}, best_path)
        # Export final
        model.load_state_dict(torch.load(best_path, map_location=device)["model"])
        uniq=pd.read_csv(csv_path)["split"].str.lower().unique().tolist()
        split_name="test" if "test" in uniq else ("eval" if "eval" in uniq else "train")
        out_im_dir=run_dir/f"triptychs_{split_name}"
        summary=run_eval(model, eval_loader, device, out_im_dir, split_name, args.max_triptychs, lpips_net)
        (run_dir/"final_summary.json").write_text(json.dumps({"best_psnr":best_psnr, "final_metrics":summary}, indent=2))
        # TorchScript final
        dummy=torch.randn(1,1,256,256); traced=torch.jit.trace(model, dummy); traced.save(str(run_dir/"model_script.pt"))
        log("✓ Entrenamiento finalizado."); log_txt.close(); log_csv.close()

    # ------ Selección de datasets ------
    ds_list=[]
    if args.dataset:
        root=Path(args.dataset); 
        if not root.exists(): root=Path.cwd()/args.dataset
        ds_list=[root]
    elif args.glob:
        for d in sorted(Path.cwd().glob(args.glob)):
            if d.is_dir(): ds_list.append(d)
    else:
        raise SystemExit("Debes pasar --dataset <carpeta_dataset> o --glob 'patron'.")

    for ds_root in ds_list:
        if args.split_csv: csv_path=Path(args.split_csv)
        else:
            prefer=list(ds_root.glob("*.csv"))
            if not prefer: raise SystemExit(f"No se pasó --split_csv y no hay CSV en {ds_root}.")
            csv_path=prefer[0]
        print(f"==> Ejecutando con dataset_root={ds_root} | split_csv={csv_path}")
        run_for_dataset(ds_root, csv_path)

if __name__ == "__main__":
    main()
