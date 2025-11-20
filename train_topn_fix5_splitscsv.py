# train_topn_fix5_splitscsv.py
# CPU-only, soporta un único CSV con columna 'split' (train/eval/test)
# Genera: logs (txt+csv), best.pt/last.pt, TorchScript, triptychs PNG y test_metrics.csv/summary.json

import os, json, time, math, argparse, glob, csv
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
    # Controla threads para BLAS/OMP y torch intra-op
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(n_threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(n_threads)
    torch.set_num_threads(n_threads)

def load_best_autotune():
    """
    Busca el best.json más reciente en runs/autotune_B10_fix4/*/best.json.
    Si no hay, retorna defaults seguros para CPU.
    """
    cand = sorted(Path("runs/autotune_B10_fix4").glob("*/best.json"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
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

    # Si nada funcionó, devuelve lo mejor que podamos (deja que el llamador lance)
    return str((ds_root / p).resolve())

# ----------------- Dataset desde CSV único -----------------
class PairsFromCSV(Dataset):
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
            # Mostrar algunos ejemplos para depurar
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

# ----------------- Modelo (U-Net compacta) -----------------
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

# ----------------- Métricas -----------------
def mse(a, b):
    return float(torch.mean((a - b) ** 2).item())

def psnr(a, b, data_range=1.0):
    m = torch.mean((a - b) ** 2).item()
    if m <= 1e-12:
        return 99.0
    return 10.0 * math.log10((data_range ** 2) / m)

def ssim_torch(a, b, data_range=1.0):
    # Convierte a numpy para usar skimage (2D)
    a_np = a.detach().cpu().numpy()
    b_np = b.detach().cpu().numpy()
    # Espera [N,1,H,W] o [1,H,W]; calculamos promedio por-batch
    if a_np.ndim == 4:
        vals = []
        for i in range(a_np.shape[0]):
            vals.append(ssim_skm(a_np[i,0], b_np[i,0], data_range=data_range))
        return float(np.mean(vals))
    else:
        return float(ssim_skm(a_np[0], b_np[0], data_range=data_range))

def lpips_score(a, b, net):
    if not HAS_LPIPS:
        return float("nan")
    # LPIPS espera [N,3,H,W] normalizado [-1,1]; replicamos canal
    with torch.no_grad():
        A = a.repeat(1,3,1,1) * 2.0 - 1.0
        B = b.repeat(1,3,1,1) * 2.0 - 1.0
        v = net(A, B)
        return float(v.mean().item())

# ----------------- Entrenamiento / Evaluación -----------------
def save_triptych_png(save_path: Path, L, P, H):
    """
    Guarda PNG 16-bit concatenando horizontalmente: [L | P | H]
    Escala asumiendo datos en [0,1].
    """
    L = np.clip(L, 0, 1)
    P = np.clip(P, 0, 1)
    H = np.clip(H, 0, 1)
    def to_u16(x): return (x * 65535.0 + 0.5).astype(np.uint16)
    trip = np.concatenate([to_u16(L), to_u16(P), to_u16(H)], axis=1)
    iio.imwrite(str(save_path), trip, extension=".png")

def run_eval(model, loader, device, out_dir: Path, split_name: str, max_triptychs: int, lpips_net):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    model.eval()
    with torch.no_grad():
        for idx, (L, H) in enumerate(loader):
            L, H = L.to(device), H.to(device)
            P = model(L)

            m = mse(P, H)
            p = psnr(P, H, data_range=1.0)
            s = ssim_torch(P, H, data_range=1.0)
            l = lpips_score(P, H, lpips_net) if lpips_net is not None else float("nan")

            # guarda PNG
            if idx < max_triptychs:
                save_name = f"trip_{idx:06d}_psnr{p:.2f}_ssim{s:.4f}_lpips{l:.4f}.png"
                save_triptych_png(out_dir / save_name,
                                  L[0,0].cpu().numpy(), P[0,0].cpu().numpy(), H[0,0].cpu().numpy())

            rows.append({"idx": idx, "MSE": m, "PSNR": p, "SSIM": s, "LPIPS": l})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir.parent / f"{split_name}_metrics.csv", index=False)
    summary = {k: float(df[k].mean()) for k in ["MSE", "PSNR", "SSIM", "LPIPS"] if k in df}
    (out_dir.parent / f"{split_name}_metrics_summary.json").write_text(json.dumps(summary, indent=2))
    return summary

def train_one_epoch(model, loader, device, optim, criterion):
    model.train()
    t0 = time.time()
    losses = []
    with torch.no_grad():
        pass
    for L, H in loader:
        L, H = L.to(device), H.to(device)
        optim.zero_grad(set_to_none=True)
        P = model(L)
        loss = criterion(P, H)
        loss.backward()
        optim.step()
        losses.append(float(loss.item()))
    return np.mean(losses), time.time() - t0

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
    args = ap.parse_args()

    # Config autotune
    best = load_best_autotune()
    base_ch   = int(best.get("base_ch", 32))
    threads   = int(best.get("threads", 16))
    workers   = int(best.get("workers", 0))
    batch_sz  = int(best.get("batch_size", 8))
    set_cpu_threads(threads)

    device = torch.device("cpu")

    def run_for_dataset(ds_root: Path, csv_path: Path):
        ds_name = ds_root.name
        run_dir = Path("runs") / "train_TOPN_fix5" / f"{ds_name}_{time.strftime('%Y%m%d-%H%M%S')}"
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
            "lpips": HAS_LPIPS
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

        # Modelo
        model = UNetSmall(base_ch=base_ch).to(device)
        optim = torch.optim.Adam(model.parameters(), lr=1e-3)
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
            # Exporta TorchScript básico para comprobar
            traced = torch.jit.trace(model, L2[:1])
            traced.save(str(run_dir / "model_script.pt"))
            log("  ✓ Verificación completada y TorchScript guardado.")
            return

        # Entrenamiento completo
        log_csv = (run_dir / "log.csv").open("w", newline="")
        logw = csv.DictWriter(log_csv, fieldnames=["epoch","train_MSE","train_PSNR","val_MSE","val_PSNR","val_SSIM","val_LPIPS","epoch_time_s"])
        logw.writeheader()

        best_psnr = -1.0
        best_path = run_dir / "best.pt"

        for epoch in range(1, args.epochs+1):
            t_loss, t_sec = train_one_epoch(model, train_loader, device, optim, criterion)
            # Eval rápida por época (sin triptychs aún)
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
            val_mse = float(np.mean(ev_losses))
            val_psnr = float(np.mean(ev_psnrs))
            val_ssim = float(np.mean(ev_ssims))
            val_lp = float(np.nanmean(ev_lpips)) if any([not math.isnan(x) for x in ev_lpips]) else float("nan")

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

        # Export triptychs y métricas split final
        model.load_state_dict(torch.load(best_path, map_location=device)["model"])
        split_name = "test" if "test" in pd.read_csv(csv_path)["split"].str.lower().unique() else "eval"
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

    # ------ Resolución de datasets a correr ------
    ds_list = []
    if args.dataset:
        root = Path(args.dataset)
        if not root.exists():
            # si dieron nombre, asumimos que está en cwd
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
            # heurística: buscar cualquier CSV con columna 'split'
            prefer = list(ds_root.glob("*.csv"))
            prefer = list(ds_root.glob("*.csv"))
            if not prefer:
                raise SystemExit(f"No se pasó --split_csv y no hay CSV en {ds_root}.")
            csv_path = prefer[0]  # primer CSV hallado

        print(f"==> Ejecutando con dataset_root={ds_root} | split_csv={csv_path}")
        run_for_dataset(ds_root, csv_path)

if __name__ == "__main__":
    main()
