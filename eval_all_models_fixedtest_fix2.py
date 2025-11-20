# eval_all_models_fixedtest_fix2.py
# Evalúa TODOS los modelos entrenados (runs_glob) sobre un único CSV de splits
# (usa únicamente las filas split=='test' o, si no hay, 'eval').
# Guarda: test_metrics.csv, test_metrics_summary.json y triptychs PNG (16-bit) por modelo.

import os, json, time, math, argparse
from pathlib import Path
from typing import Optional, List, Dict
import numpy as np
import pandas as pd
import imageio.v3 as iio
from skimage.metrics import structural_similarity as ssim_skm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ===== LPIPS opcional =====
HAS_LPIPS = False
try:
    import lpips  # pip install lpips
    HAS_LPIPS = True
except Exception:
    HAS_LPIPS = False


# ----------------- Modelo (U-Net compacta, igual al entrenamiento) -----------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class UNetSmall(nn.Module):
    def __init__(self, base_ch=32):
        super().__init__()
        b = base_ch
        self.enc1 = ConvBlock(1, b)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(b, b*2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(b*2, b*4)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(b*4, b*8)

        self.up3 = nn.ConvTranspose2d(b*8, b*4, 2, stride=2)
        self.dec3 = ConvBlock(b*8, b*4)
        self.up2 = nn.ConvTranspose2d(b*4, b*2, 2, stride=2)
        self.dec2 = ConvBlock(b*4, b*2)
        self.up1 = nn.ConvTranspose2d(b*2, b, 2, stride=2)
        self.dec1 = ConvBlock(b*2, b)
        self.out = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        bt = self.bottleneck(self.pool3(e3))
        d3 = self.dec3(torch.cat([self.up3(bt), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


# ----------------- Utilidades -----------------
def set_cpu_threads(n_threads: int):
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(n_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(n_threads)
    torch.set_num_threads(n_threads)

def _exists(p: str) -> bool:
    try:
        return Path(p).exists()
    except Exception:
        return False

def resolve_patch_path(p: str, csv_file: Path) -> str:
    """
    Resuelve rutas del CSV de manera robusta (absolutas/relativas/duplicadas).
    Busca relativo a: csv_dir, csv_dir.parent, cwd, cwd.parent; si falla, rglob por nombre.
    """
    p = p.strip()
    if os.path.isabs(p) and _exists(p):
        return str(Path(p).resolve())

    roots = [csv_file.parent, csv_file.parent.parent, Path.cwd(), Path.cwd().parent]
    for r in roots:
        q = (r / p).resolve()
        if q.exists():
            return str(q)

    # buscar por nombre de archivo
    fname = os.path.basename(p)
    for r in roots:
        hits = list(r.rglob(fname))
        if hits:
            return str(hits[0].resolve())

    return str((csv_file.parent / p).resolve())  # mejor esfuerzo

def to_u16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)

def save_triptych_png(save_path: Path, L: np.ndarray, P: np.ndarray, H: np.ndarray):
    """
    Guarda PNG 16-bit concatenando horizontalmente: [L | P | H], datos en [0,1].
    """
    if L.ndim == 3: L = L[0]
    if P.ndim == 3: P = P[0]
    if H.ndim == 3: H = H[0]
    trip = np.concatenate([to_u16(L), to_u16(P), to_u16(H)], axis=1)
    iio.imwrite(str(save_path), trip, extension=".png")

def mse_np(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))

def psnr_np(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    m = mse_np(a, b)
    if m <= 1e-12:
        return 99.0
    return 10.0 * math.log10((data_range ** 2) / m)

def ssim_np(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    if a.ndim == 3: a = a[0]
    if b.ndim == 3: b = b[0]
    return float(ssim_skm(a, b, data_range=data_range))

def lpips_pair(a: np.ndarray, b: np.ndarray, net=None) -> float:
    """
    Calcula LPIPS entre a y b (valores en [0,1]).
    Acepta arrays (H,W) o (1,H,W). Devuelve NaN si LPIPS no está disponible.
    """
    if not (HAS_LPIPS and net is not None):
        return float("nan")

    ax = np.asarray(a, dtype=np.float32)
    bx = np.asarray(b, dtype=np.float32)

    # Si vienen como (1,H,W), exprime el canal
    if ax.ndim == 3 and ax.shape[0] == 1:
        ax = ax[0]
    if bx.ndim == 3 and bx.shape[0] == 1:
        bx = bx[0]

    if ax.ndim != 2 or bx.ndim != 2:
        # Formatos inesperados
        return float("nan")

    with torch.no_grad():
        A = torch.from_numpy(ax)[None, None, :, :]  # (1,1,H,W)
        B = torch.from_numpy(bx)[None, None, :, :]  # (1,1,H,W)
        # LPIPS espera 3 canales en [-1,1]
        A = (A.repeat(1, 3, 1, 1) * 2.0 - 1.0).to(next(net.parameters()).device)
        B = (B.repeat(1, 3, 1, 1) * 2.0 - 1.0).to(next(net.parameters()).device)
        v = net(A, B)
        return float(v.mean().item())



# ----------------- Dataset desde un único CSV -----------------
class PairsFromCSV(Dataset):
    def __init__(self, csv_path: Path, split_prefer: str = "test", mmap: bool = True):
        self.csv_path = Path(csv_path).resolve()
        df = pd.read_csv(self.csv_path)
        req = {"low_patch", "high_patch", "split"}
        if not req.issubset(set(df.columns)):
            raise ValueError(f"CSV '{csv_path}' debe contener columnas: pair_id, low_patch, high_patch, split")

        splits = df["split"].str.lower()
        if split_prefer in set(splits.unique()):
            df = df[splits == split_prefer].copy()
            self.split_used = split_prefer
        elif "eval" in set(splits.unique()):
            df = df[splits == "eval"].copy()
            self.split_used = "eval"
        else:
            df = df.copy()  # todo
            self.split_used = "all"

        lows, highs, pair_ids = [], [], []
        missing = 0
        for _, r in df.iterrows():
            lp = resolve_patch_path(str(r["low_patch"]), self.csv_path)
            hp = resolve_patch_path(str(r["high_patch"]), self.csv_path)
            if not _exists(lp) or not _exists(hp):
                missing += 1
                continue
            lows.append(lp); highs.append(hp)
            pair_ids.append(r.get("pair_id", None))

        if not lows:
            raise RuntimeError(f"No se resolvió ningún par LOW/HIGH a partir de {csv_path}")

        self.low = lows
        self.high = highs
        self.pair_ids = pair_ids
        self.mmap = mmap

    def __len__(self): return len(self.low)

    def _load(self, p: str) -> np.ndarray:
        if self.mmap:
            return np.load(p, mmap_mode="r").astype(np.float32)
        return np.load(p).astype(np.float32)

    def __getitem__(self, idx):
        L = self._load(self.low[idx])
        H = self._load(self.high[idx])
        if L.ndim == 2: L = L[None, ...]
        if H.ndim == 2: H = H[None, ...]
        return torch.from_numpy(L), torch.from_numpy(H), self.low[idx], self.high[idx], self.pair_ids[idx]


# ----------------- Carga de modelo entrenado -----------------
def load_trained_model(run_dir: Path, device: torch.device) -> Dict:
    """
    Devuelve dict con:
      model (nn.Module), base_ch (int), cfg (dict), tag (str)
    Prioriza best.pt; fallback a last.pt; si no, intenta TorchScript (solo inferencia).
    """
    cfg = {}
    base_ch = 32
    tag = run_dir.name

    cfg_path = run_dir / "cfg_used.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text())
            base_ch = int(cfg.get("base_ch", 32))
        except Exception:
            pass

    model = UNetSmall(base_ch=base_ch).to(device)
    state_loaded = False

    for ck in ["best.pt", "last.pt"]:
        p = run_dir / ck
        if p.exists():
            blob = torch.load(p, map_location=device)
            sd = blob.get("model", blob if isinstance(blob, dict) else None)
            if isinstance(sd, dict):
                model.load_state_dict(sd)
                state_loaded = True
                break

    if not state_loaded:
        # TorchScript (solo inferencia)
        ts = run_dir / "model_script.pt"
        if ts.exists():
            model = torch.jit.load(str(ts), map_location=device)
            tag += "_script"
            return {"model": model.eval(), "base_ch": base_ch, "cfg": cfg, "tag": tag, "is_script": True}

    return {"model": model.eval(), "base_ch": base_ch, "cfg": cfg, "tag": tag, "is_script": False}


# ----------------- Evaluación -----------------
def evaluate_model_on_dataset(model, loader, device, out_dir: Path, max_triptychs: int, lpips_net):
    out_dir.mkdir(parents=True, exist_ok=True)
    png_dir = out_dir / "triptychs"
    png_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    saved = 0

    with torch.no_grad():
        for idx, (L, H, lp, hp, pid) in enumerate(loader):
            L = L.to(device)
            H = H.to(device)
            P = model(L)

            # Pasar a numpy [0,1]
            Lnp = L[0, 0].detach().cpu().numpy()  # -> (H, W)
            Hnp = H[0, 0].detach().cpu().numpy()  # -> (H, W)
            Pnp = P[0, 0].detach().cpu().numpy()  # -> (H, W)


            # Métricas baseline y predicción
            mse_LH = mse_np(Lnp, Hnp)
            psnr_LH = psnr_np(Lnp, Hnp)
            ssim_LH = ssim_np(Lnp, Hnp)
            lpips_LH = lpips_pair(Lnp, Hnp, lpips_net)

            mse_PH = mse_np(Pnp, Hnp)
            psnr_PH = psnr_np(Pnp, Hnp)
            ssim_PH = ssim_np(Pnp, Hnp)
            lpips_PH = lpips_pair(Pnp, Hnp, lpips_net)

            rows.append({
                "idx": idx,
                "pair_id": pid if pid is not None else "",
                "low_patch": lp[0],
                "high_patch": hp[0],
                # baseline L vs H
                "MSE_LH": mse_LH, "PSNR_LH": psnr_LH, "SSIM_LH": ssim_LH, "LPIPS_LH": lpips_LH,
                # pred vs H
                "MSE_PH": mse_PH, "PSNR_PH": psnr_PH, "SSIM_PH": ssim_PH, "LPIPS_PH": lpips_PH,
                # mejoras
                "dMSE": mse_LH - mse_PH,
                "dPSNR": psnr_PH - psnr_LH,
                "dSSIM": ssim_PH - ssim_LH,
                "dLPIPS": (lpips_LH - lpips_PH) if (not np.isnan(lpips_LH) and not np.isnan(lpips_PH)) else np.nan,
            })

            # PNG
            if (max_triptychs < 0) or (saved < max_triptychs):
                save_triptych_png(
                    png_dir / f"trip_{idx:05d}_psnr{psnr_PH:.2f}_ssim{ssim_PH:.4f}.png",
                    Lnp, Pnp, Hnp
                )
                saved += 1

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "test_metrics.csv", index=False)

    # resumen
    summary = {
        "n_items": int(len(df)),
        "mean_MSE_LH": float(df["MSE_LH"].mean()),
        "mean_PSNR_LH": float(df["PSNR_LH"].mean()),
        "mean_SSIM_LH": float(df["SSIM_LH"].mean()),
        "mean_LPIPS_LH": float(df["LPIPS_LH"].mean()) if "LPIPS_LH" in df else float("nan"),
        "mean_MSE_PH": float(df["MSE_PH"].mean()),
        "mean_PSNR_PH": float(df["PSNR_PH"].mean()),
        "mean_SSIM_PH": float(df["SSIM_PH"].mean()),
        "mean_LPIPS_PH": float(df["LPIPS_PH"].mean()) if "LPIPS_PH" in df else float("nan"),
        "mean_dMSE": float(df["dMSE"].mean()),
        "mean_dPSNR": float(df["dPSNR"].mean()),
        "mean_dSSIM": float(df["dSSIM"].mean()),
        "mean_dLPIPS": float(df["dLPIPS"].mean()) if "dLPIPS" in df else float("nan"),
    }
    (out_dir / "test_metrics_summary.json").write_text(json.dumps(summary, indent=2))
    return df, summary


# ----------------- Main -----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_glob", type=str, required=True,
                    help="Glob de runs entrenados (ej. 'runs/train_TOPN_fix5/*').")
    ap.add_argument("--fixed_csv", type=str, required=True,
                    help="CSV con columnas pair_id,low_patch,high_patch,split (se usará test/ eval).")
    ap.add_argument("--eval_root", type=str, default="runs/eval_fixedtest",
                    help="Carpeta raíz para dejar resultados por modelo.")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max_triptychs", type=int, default=64,
                    help="PNG por modelo (usa -1 para guardar todos).")
    ap.add_argument("--no_lpips", action="store_true",
                    help="Desactiva LPIPS incluso si está instalado.")
    args = ap.parse_args()

    set_cpu_threads(args.threads)
    device = torch.device("cpu")
    eval_root = Path(args.eval_root); eval_root.mkdir(parents=True, exist_ok=True)

    # dataset fijo (test / eval)
    csv_path = Path(args.fixed_csv).resolve()
    ds = PairsFromCSV(csv_path, split_prefer="test", mmap=True)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    # LPIPS opcional
    lpips_net = None
    if HAS_LPIPS and (not args.no_lpips):
        lpips_net = lpips.LPIPS(net='vgg').to(device).eval()

    # recorre TODOS los runs
    found = sorted(Path().glob(args.runs_glob))
    if not found:
        raise SystemExit(f"No se encontraron runs con patrón: {args.runs_glob}")

    for run_dir in found:
        if not run_dir.is_dir():
            continue
        print(f"\n[INFO] Evaluando: {run_dir}")
        mdl = load_trained_model(run_dir, device=device)
        model = mdl["model"]

        out_dir = eval_root / run_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)

        df, summary = evaluate_model_on_dataset(
            model=model, loader=loader, device=device,
            out_dir=out_dir, max_triptychs=args.max_triptychs, lpips_net=lpips_net
        )

        print(f"[OK] {run_dir.name}: n={summary['n_items']}  "
              f"ΔPSNR={summary['mean_dPSNR']:.2f}  ΔSSIM={summary['mean_dSSIM']:.4f}  "
              f"ΔLPIPS={summary['mean_dLPIPS']:.4f}")

    print(f"\n✓ Listo. Revisa: {eval_root}/<run_name>/test_metrics.csv + triptychs/*.png")


if __name__ == "__main__":
    main()
