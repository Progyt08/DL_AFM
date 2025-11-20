# train_topn_fix6_resunet_splitscsv.py
# CPU-only. Lee un único CSV con columnas: pair_id,low_patch,high_patch,split (train/eval/test)
# Genera por run:
#   - runs/train_TOPN_fix6/<dataset_fecha-hora>/
#       - train_log.txt (humano)
#       - log.csv (métricas por época)
#       - cfg_used.json
#       - best.pt / last.pt
#       - model_script.pt (TorchScript)
#       - triptychs_<split>/trip_*.png  (LOW|PRED|HIGH en 16-bit)
#       - <split>_metrics.csv y <split>_metrics_summary.json
#
# Modelo: ResU-Net (U-Net con bloques residuales en encoder/decoder).
#   - "Skip connections" LARGAS: concatenan encoder(lvl k) -> decoder(lvl k).
#   - "Skips" CORTAS (residuales): dentro de cada bloque residual (entrada + f(entrada)).
#
# Uso típico:
#   python train_topn_fix6_resunet_splitscsv.py --dataset patches_256_TOPN_100_NORM --split_csv patches_256_TOPN_581_NORM/splits.csv --epochs 150
#   python train_topn_fix6_resunet_splitscsv.py --glob 'patches_256_TOPN_*_NORM' --split_csv patches_256_TOPN_581_NORM/splits.csv --epochs 10
# Verificación rápida (1 batch train + 1 batch eval + 3 triptychs):
#   python train_topn_fix6_resunet_splitscsv.py --dataset patches_256_TOPN_581_NORM --split_csv patches_256_TOPN_581_NORM/splits.csv --verify

import os, json, time, math, argparse, glob, csv, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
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

# ----------------- Utilidades -----------------
def set_cpu_threads(n_threads: int):
    """Limita el paralelismo de BLAS/OMP y de PyTorch en CPU para mejorar estabilidad/reproducibilidad."""
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(n_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(n_threads)
    torch.set_num_threads(n_threads)

def set_seed(seed: int = 1337):
    """Reproducibilidad razonable en CPU."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_best_autotune():
    """
    Busca el best.json más reciente en runs/autotune_B10_fix4/*/best.json.
    Si no hay, retorna defaults seguros para CPU.
    """
    cand = sorted(Path("runs/autotune_B10_fix4").glob("*/best.json"),
                  key=lambda p: p.stat().st_mtime if p.exists() else 0,
                  reverse=True)
    if cand:
        try:
            return json.loads(Path(cand[0]).read_text())
        except Exception:
            pass
    # Defaults (CPU)
    return {"base_ch": 32, "threads": 16, "workers": 0, "batch_size": 8}

def _exists(p):
    try:
        return Path(p).exists()
    except Exception:
        return False

def resolve_patch_path(p: str, dataset_root: Path):
    """
    Regresa una ruta existente para p corrigiendo:
    - prefijos duplicados (p.ej. patches_256_NORM/LOW/... unido a dataset_root)
    - absolutas vs relativas
    - búsqueda por nombre de archivo si la ruta directa falla
    """
    p = p.strip()
    if _exists(p) and os.path.isabs(p):
        return str(Path(p).resolve())

    ds_root = dataset_root.resolve()
    ds_name = ds_root.name
    parent = ds_root.parent

    # Caso: p relativo que ya incluye el nombre del dataset
    if p.startswith(ds_name + "/") or p.startswith(ds_name + os.sep):
        p_try = parent / p  # (carpeta padre) + p
        if _exists(p_try):
            return str(p_try.resolve())
        # strip ds_name/ y probar dentro del root
        p2 = p[len(ds_name)+1:]
        p_try2 = ds_root / p2
        if _exists(p_try2):
            return str(p_try2.resolve())

    # Caso: p relativo normal
    p_try = ds_root / p
    if _exists(p_try):
        return str(p_try.resolve())

    # Intento directo desde el padre (si el CSV fue generado desde la raíz del proyecto)
    p_try = parent / p
    if _exists(p_try):
        return str(p_try.resolve())

    # Intento LOW/HIGH por nombre de archivo
    fname = os.path.basename(p)
    for base in (ds_root, parent):
        hits = list(base.rglob(fname))
        if hits:
            return str(hits[0].resolve())

    # Si nada funcionó, devuelve lo mejor que podamos
    return str((ds_root / p).resolve())

# ----------------- Dataset desde CSV único -----------------
class PairsFromCSV(Dataset):
    """
    Lee el CSV único con columna 'split' y devuelve tensores [1,H,W] float32 en [0,1].
    """
    def __init__(self, csv_path: Path, dataset_root: Path, split: str, mmap: bool = True):
        self.csv_path = Path(csv_path)
        self.dataset_root = Path(dataset_root)
        self.split = split
        self.mmap = mmap

        df = pd.read_csv(self.csv_path)
        for col in ["low_patch", "high_patch", "split"]:
            if col not in df.columns:
                raise ValueError(f"CSV '{csv_path}' debe contener columnas: pair_id, low_patch, high_patch, split")

        df = df[df["split"].str.lower() == split.lower()].copy()
        if df.empty:
            raise ValueError(f"No hay filas con split='{split}' en {csv_path}")

        # Resolución robusta de rutas
        lows, highs = [], []
        missing = []
        for _, row in df.iterrows():
            lp = resolve_patch_path(str(row["low_patch"]), self.dataset_root)
            hp = resolve_patch_path(str(row["high_patch"]), self.dataset_root)
            if not _exists(lp) or not _exists(hp):
                missing.append((row.get("pair_id", None), row["low_patch"], row["high_patch"]))
            else:
                lows.append(lp); highs.append(hp)

        if missing:
            msg = "\n".join([f"pair_id={pid} low='{l}' high='{h}'" for pid, l, h in missing[:10]])
            raise FileNotFoundError(
                f"[{split}] No se encontraron {len(missing)} archivos indicados por el CSV. Ejemplos:\n{msg}\n"
                f"Revisa que 'dataset_root' sea correcto: {self.dataset_root}"
            )

        self.low = lows
        self.high = highs

    def __len__(self):
        return len(self.low)

    def _load(self, p: str):
        if self.mmap:
            return np.load(p, mmap_mode="r").astype(np.float32)
        return np.load(p).astype(np.float32)

    def __getitem__(self, idx):
        L = self._load(self.low[idx])
        H = self._load(self.high[idx])
        # Aseguramos shapes [1,H,W]
        if L.ndim == 2: L = L[None, ...]
        if H.ndim == 2: H = H[None, ...]
        return torch.from_numpy(L), torch.from_numpy(H)

# ----------------- Modelo (ResU-Net) -----------------
class ResidualBlock(nn.Module):
    """
    Bloque residual 2×Conv(3×3) con GroupNorm y ReLU.
    - Atajo (skip corto) identidad; si cambian canales, usa 1×1.
    - No realiza downsampling (stride=1); el escalado lo hace MaxPool o UpConv externo.
    """
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8):
        super().__init__()
        g1 = min(groups, out_ch)  # GroupNorm robusto para batch pequeño
        g2 = min(groups, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1   = nn.GroupNorm(g1, out_ch)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2   = nn.GroupNorm(g2, out_ch)

        # Proyección si cambia #canales
        self.proj = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.relu_out = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.proj(x)
        out = self.conv1(x)
        out = self.gn1(out)
        out = self.relu1(out)
        out = self.conv2(out)
        out = self.gn2(out)
        out = out + identity
        out = self.relu_out(out)
        return out

class ResUNet(nn.Module):
    """
    U-Net con bloques residuales (ResU-Net):
      Encoder:  enc1 -> pool -> enc2 -> pool -> enc3 -> pool -> bottleneck
      Decoder:  up3 -> cat(e3) -> dec3 -> up2 -> cat(e2) -> dec2 -> up1 -> cat(e1) -> dec1 -> out(1×1)
    'base_ch' controla el ancho en el primer nivel (b), y se multiplica por {1,2,4,8}.
    """
    def __init__(self, base_ch=32, groups=8):
        super().__init__()
        b = base_ch

        # Encoder (3 niveles + bottleneck)
        self.enc1 = ResidualBlock(1,   b,   groups=groups)  # [1] -> [b]
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ResidualBlock(b,   b*2, groups=groups)  # [b] -> [2b]
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ResidualBlock(b*2, b*4, groups=groups)  # [2b] -> [4b]
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = ResidualBlock(b*4, b*8, groups=groups)  # [4b] -> [8b]

        # Decoder (upsample + concat skip largo + bloque residual)
        self.up3  = nn.ConvTranspose2d(b*8, b*4, kernel_size=2, stride=2)
        self.dec3 = ResidualBlock(b*8, b*4, groups=groups)  # concat([up3, e3]) => canales = 8b

        self.up2  = nn.ConvTranspose2d(b*4, b*2, kernel_size=2, stride=2)
        self.dec2 = ResidualBlock(b*4, b*2, groups=groups)  # concat([up2, e2]) => canales = 4b

        self.up1  = nn.ConvTranspose2d(b*2, b,   kernel_size=2, stride=2)
        self.dec1 = ResidualBlock(b*2, b,   groups=groups)  # concat([up1, e1]) => canales = 2b

        self.out  = nn.Conv2d(b, 1, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        # Inicialización Kaiming para convs; GroupNorm y ReLU no requieren init especial
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # --- Encoder ---
        e1 = self.enc1(x)               # [B,  b, H,   W]
        e2 = self.enc2(self.pool1(e1))  # [B, 2b, H/2, W/2]
        e3 = self.enc3(self.pool2(e2))  # [B, 4b, H/4, W/4]
        bt = self.bottleneck(self.pool3(e3))  # [B, 8b, H/8, W/8]

        # --- Decoder con skips largos (concat) ---
        d3 = self.up3(bt)               # [B, 4b, H/4, W/4]
        d3 = torch.cat([d3, e3], dim=1) # [B, 8b, H/4, W/4]
        d3 = self.dec3(d3)              # [B, 4b, H/4, W/4]

        d2 = self.up2(d3)               # [B, 2b, H/2, W/2]
        d2 = torch.cat([d2, e2], dim=1) # [B, 4b, H/2, W/2]
        d2 = self.dec2(d2)              # [B, 2b, H/2, W/2]

        d1 = self.up1(d2)               # [B,  b, H,   W]
        d1 = torch.cat([d1, e1], dim=1) # [B, 2b, H,   W]
        d1 = self.dec1(d1)              # [B,  b, H,   W]

        return self.out(d1)             # [B,  1, H,   W]

# ----------------- Métricas -----------------
def mse(a, b):
    return float(torch.mean((a - b) ** 2).item())

def psnr(a, b, data_range=1.0):
    m = torch.mean((a - b) ** 2).item()
    if m <= 1e-12:
        return 99.0
    return 10.0 * math.log10((data_range ** 2) / m)

def ssim_torch(a, b, data_range=1.0):
    """
    SSIM vía skimage. Convierte batch [N,1,H,W] a numpy y promedia.
    """
    a_np = a.detach().cpu().numpy()
    b_np = b.detach().cpu().numpy()
    if a_np.ndim == 4:
        vals = []
        for i in range(a_np.shape[0]):
            vals.append(ssim_skm(a_np[i,0], b_np[i,0], data_range=data_range))
        return float(np.mean(vals))
    else:
        return float(ssim_skm(a_np[0], b_np[0], data_range=data_range))

def lpips_score(a, b, net):
    if not HAS_LPIPS or net is None:
        return float("nan")
    # LPIPS espera [N,3,H,W] con valores en [-1,1]; replicamos el canal único
    with torch.no_grad():
        A = a.repeat(1,3,1,1) * 2.0 - 1.0
        B = b.repeat(1,3,1,1) * 2.0 - 1.0
        v = net(A, B)
        return float(v.mean().item())

# ----------------- Entrenamiento / Evaluación -----------------
def save_triptych_png(save_path: Path, L, P, H):
    """
    Guarda PNG 16-bit concatenando horizontalmente: [L | P | H] asumiendo datos en [0,1].
    """
    L = np.clip(L, 0, 1)
    P = np.clip(P, 0, 1)
    H = np.clip(H, 0, 1)
    def to_u16(x): return (x * 65535.0 + 0.5).astype(np.uint16)
    trip = np.concatenate([to_u16(L), to_u16(P), to_u16(H)], axis=1)
    iio.imwrite(str(save_path), trip, extension=".png")

def run_eval(model, loader, device, out_dir: Path, split_name: str, max_triptychs: int, lpips_net):
    """
    Evalúa un loader completo, guarda hasta 'max_triptychs' triptychs y escribe CSV + summary.
    Si split_name == 'test', también crea alias 'test_metrics.csv' además de '<split>_metrics.csv'.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    model.eval()
    with torch.no_grad():
        for bidx, (L, H) in enumerate(loader):
            L, H = L.to(device), H.to(device)
            P = model(L)

            m = mse(P, H)
            p = psnr(P, H, data_range=1.0)
            s = ssim_torch(P, H, data_range=1.0)
            l = lpips_score(P, H, lpips_net)

            # guarda un PNG por batch (primer elemento) — suficiente para inspección rápida
            if bidx < max_triptychs and L.shape[0] > 0:
                save_name = f"trip_{bidx:06d}_psnr{p:.2f}_ssim{s:.4f}_lpips{l:.4f}.png"
                save_triptych_png(out_dir / save_name,
                                  L[0,0].cpu().numpy(), P[0,0].cpu().numpy(), H[0,0].cpu().numpy())

            rows.append({"batch_idx": bidx, "MSE": m, "PSNR": p, "SSIM": s, "LPIPS": l})

    df = pd.DataFrame(rows)
    # Guardar con nombre dependiente del split
    out_csv = out_dir.parent / f"{split_name}_metrics.csv"
    df.to_csv(out_csv, index=False)
    summary = {k: float(df[k].mean()) for k in ["MSE", "PSNR", "SSIM", "LPIPS"] if k in df}
    (out_dir.parent / f"{split_name}_metrics_summary.json").write_text(json.dumps(summary, indent=2))

    # Alias conveniente cuando el split es test
    if split_name.lower() == "test":
        df.to_csv(out_dir.parent / "test_metrics.csv", index=False)
    return summary

def train_one_epoch(model, loader, device, optim, criterion):
    model.train()
    t0 = time.time()
    losses = []
    for L, H in loader:
        L, H = L.to(device), H.to(device)
        optim.zero_grad(set_to_none=True)
        P = model(L)
        loss = criterion(P, H)
        loss.backward()
        optim.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)), time.time() - t0

# ----------------- Main -----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default=None,
                    help="Nombre de carpeta del dataset (p.ej. patches_256_NORM) o ruta al root del dataset.")
    ap.add_argument("--split_csv", type=str, default=None,
                    help="Ruta al CSV ÚNICO con columnas pair_id,low_patch,high_patch,split.")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--verify", action="store_true",
                    help="Hace una pasada corta (1 batch train + 1 batch eval) y genera 3 triptychs.")
    ap.add_argument("--glob", type=str, default=None,
                    help="Si se omite --dataset, entrena todos los datasets que coincidan con este patrón (p.ej. 'patches_256_TOPN_*_NORM').")
    ap.add_argument("--max_triptychs", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-3, help="Learning rate Adam.")
    ap.add_argument("--groups", type=int, default=8, help="#grupos para GroupNorm en ResidualBlock.")
    ap.add_argument("--wd", type=float, default=0.0, help="Weight decay Adam (L2).")
    args = ap.parse_args()

    # Config autotune + reproducibilidad
    best = load_best_autotune()
    base_ch   = int(best.get("base_ch", 32))
    threads   = int(best.get("threads", 16))
    workers   = int(best.get("workers", 0))
    batch_sz  = int(best.get("batch_size", 8))
    set_cpu_threads(threads)
    set_seed(1337)

    device = torch.device("cpu")

    def run_for_dataset(ds_root: Path, csv_path: Path):
        ds_name = ds_root.name
        run_dir = Path("runs") / "train_TOPN_fix6" / f"{ds_name}_{time.strftime('%Y%m%d-%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)

        # Logger txt
        log_txt = (run_dir / "train_log.txt").open("w", buffering=1)
        def log(s):
            print(s); print(s, file=log_txt, flush=True)

        cfg = {
            "dataset_root": str(ds_root.resolve()),
            "split_csv": str(Path(csv_path).resolve()),
            "base_ch": base_ch, "threads": threads, "workers": workers, "batch_size": batch_sz,
            "epochs": args.epochs, "verify": args.verify, "max_triptychs": args.max_triptychs,
            "lpips": HAS_LPIPS, "lr": args.lr, "groups": args.groups, "weight_decay": args.wd
        }
        (run_dir / "cfg_used.json").write_text(json.dumps(cfg, indent=2))

        # Data
        try:
            ds_train = PairsFromCSV(csv_path, ds_root, split="train", mmap=True)
        except Exception as e:
            raise RuntimeError(f"Error preparando split 'train' para {ds_name}: {e}")

        # Eval: usa 'eval' si existe; si no, usa 'test'; si no, reusa 'train' (no ideal, pero evita bloqueo)
        try:
            ds_eval = PairsFromCSV(csv_path, ds_root, split="eval", mmap=True)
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

        # Modelo + optim
        model = ResUNet(base_ch=base_ch, groups=args.groups).to(device)
        optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        criterion = nn.MSELoss()

        # LPIPS net (opcional)
        lpips_net = None
        if HAS_LPIPS:
            lpips_net = lpips.LPIPS(net='vgg')
            lpips_net = lpips_net.to(device).eval()

        # Verificación corta
        if args.verify:
            log(f"[VERIFY] dataset={ds_name} (train 1 batch + eval 1 batch)...")
            # 1 batch train
            model.train()
            L, H = next(iter(train_loader))
            L, H = L.to(device), H.to(device)
            P = model(L)
            loss = criterion(P, H).item()
            p = psnr(P, H); s = ssim_torch(P, H); l = lpips_score(P, H, lpips_net)
            log(f"  train: MSE={loss:.6f} PSNR={p:.2f} SSIM={s:.4f} LPIPS={l:.4f}")

            # 1 batch eval + 3 triptychs
            trip_dir = run_dir / "triptychs_verify"
            trip_dir.mkdir(exist_ok=True, parents=True)
            with torch.no_grad():
                L2, H2 = next(iter(eval_loader))
                L2, H2 = L2.to(device), H2.to(device)
                P2 = model(L2)
                loss2 = criterion(P2, H2).item()
                p2 = psnr(P2, H2); s2 = ssim_torch(P2, H2); l2 = lpips_score(P2, H2, lpips_net)
                log(f"  eval : MSE={loss2:.6f} PSNR={p2:.2f} SSIM={s2:.4f} LPIPS={l2:.4f}")
                for k in range(min(3, L2.shape[0])):
                    save_triptych_png(trip_dir / f"verify_{k:02d}.png",
                                      L2[k,0].cpu().numpy(), P2[k,0].cpu().numpy(), H2[k,0].cpu().numpy())
            # TorchScript para comprobar I/O
            traced = torch.jit.trace(model, L2[:1])
            traced.save(str(run_dir / "model_script.pt"))
            log("  ✓ Verificación completada y TorchScript guardado.")
            log_txt.close()
            return

        # Entrenamiento completo
        log_csv = (run_dir / "log.csv").open("w", newline="")
        logw = csv.DictWriter(log_csv, fieldnames=["epoch","train_MSE","train_PSNR","val_MSE","val_PSNR","val_SSIM","val_LPIPS","epoch_time_s"])
        logw.writeheader()

        best_psnr = -1.0
        best_path = run_dir / "best.pt"

        for epoch in range(1, args.epochs+1):
            t_loss, t_sec = train_one_epoch(model, train_loader, device, optim, criterion)

            # Eval por época (sin triptychs aún)
            model.eval()
            ev_losses, ev_psnrs, ev_ssims, ev_lpips = [], [], [], []
            with torch.no_grad():
                for L, H in eval_loader:
                    L, H = L.to(device), H.to(device)
                    P = model(L)
                    ev_losses.append(mse(P,H))
                    ev_psnrs.append(psnr(P,H))
                    ev_ssims.append(ssim_torch(P,H))
                    ev_lpips.append(lpips_score(P,H, lpips_net))
            val_mse  = float(np.mean(ev_losses))
            val_psnr = float(np.mean(ev_psnrs))
            val_ssim = float(np.mean(ev_ssims))
            val_lp   = float(np.nanmean(ev_lpips)) if any([not math.isnan(x) for x in ev_lpips]) else float("nan")

            log_line = {
                "epoch": epoch,
                "train_MSE": t_loss,
                "train_PSNR": 10.0*math.log10(1.0/max(t_loss,1e-12)),
                "val_MSE": val_mse,
                "val_PSNR": val_psnr,
                "val_SSIM": val_ssim,
                "val_LPIPS": val_lp,
                "epoch_time_s": t_sec
            }
            log(f"[{epoch:02d}/{args.epochs}] train_MSE={t_loss:.6f} train_PSNR={log_line['train_PSNR']:.2f} | "
                f"val_MSE={val_mse:.6f} val_PSNR={val_psnr:.2f} val_SSIM={val_ssim:.4f} val_LPIPS={val_lp:.4f} "
                f"({t_sec:.1f}s)")
            logw.writerow(log_line); log_csv.flush()

            # Guardados
            torch.save({"model": model.state_dict(), "cfg": cfg}, run_dir / "last.pt")
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                torch.save({"model": model.state_dict(), "cfg": cfg, "best_psnr": best_psnr}, best_path)

        # Export triptychs y métricas del split final
        model.load_state_dict(torch.load(best_path, map_location=device)["model"])
        # Preferimos 'test' si existe, de lo contrario 'eval'
        uniq = pd.read_csv(csv_path)["split"].str.lower().unique().tolist()
        split_name = "test" if "test" in uniq else ("eval" if "eval" in uniq else "train")
        out_im_dir = run_dir / f"triptychs_{split_name}"
        summary = run_eval(model, eval_loader, device, out_im_dir, split_name, args.max_triptychs, lpips_net)

        (run_dir / "final_summary.json").write_text(json.dumps({
            "best_psnr": best_psnr, "final_metrics": summary
        }, indent=2))

        # TorchScript final (dummy de 256×256 canal único)
        dummy = torch.randn(1,1,256,256)
        traced = torch.jit.trace(model, dummy)
        traced.save(str(run_dir / "model_script.pt"))

        log("✓ Entrenamiento finalizado.")
        log_txt.close(); log_csv.close()

    # ------ Resolución de datasets a correr ------
    ds_list = []
    if args.dataset:
        root = Path(args.dataset)
        if not root.exists():
            root = Path.cwd() / args.dataset
        ds_list = [root]
    elif args.glob:
        for d in sorted(Path.cwd().glob(args.glob)):
            if d.is_dir(): ds_list.append(d)
    else:
        raise SystemExit("Debes pasar --dataset <carpeta_dataset> o --glob 'patron'.")

    # CSV: si no se pasa, intentar detectar uno al lado del dataset
    for ds_root in ds_list:
        if args.split_csv:
            csv_path = Path(args.split_csv)
        else:
            prefer = list(ds_root.glob("*.csv"))
            if not prefer:
                raise SystemExit(f"No se pasó --split_csv y no hay CSV en {ds_root}.")
            csv_path = prefer[0]  # primer CSV hallado

        print(f"==> Ejecutando con dataset_root={ds_root} | split_csv={csv_path}")
        run_for_dataset(ds_root, csv_path)

if __name__ == "__main__":
    main()
