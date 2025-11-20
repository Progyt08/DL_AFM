
import os, sys, time, json, math
from pathlib import Path
import argparse

def smart_resolve(ds_dir: Path, p_str: str, expected_sub: str) -> Path:
    """
    Intenta resolver una ruta potencialmente mal formateada a un path existente.
    Preferimos rutas relativas al dataset (LOW/.. o HIGH/..).
    """
    expected_sub = "LOW" if expected_sub.upper().startswith("LOW") else "HIGH"
    p = Path(p_str)

    # 1) si es absoluta y existe → ok
    if p.is_absolute() and p.exists():
        return p

    # 2) si es relativa tipo 'LOW/x.npy' → ds_dir/LOW/x.npy
    cand = ds_dir / p
    if cand.exists(): return cand

    # 3) si venía con prefijo duplicado 'dataset/LOW/x.npy'
    parts = p.parts
    if len(parts)>0 and parts[0] == ds_dir.name:
        cand = ds_dir.parent / p
        if cand.exists(): return cand

    # 4) si solo viene el nombre
    cand = ds_dir / expected_sub / p.name
    if cand.exists(): return cand

    # 5) si vino 'x.npy' pero está en la otra subcarpeta (raro, pero por si acaso)
    other = "HIGH" if expected_sub == "LOW" else "LOW"
    cand = ds_dir / other / p.name
    if cand.exists(): return cand

    # 6) último recurso: búsqueda por nombre dentro del dataset (rápida)
    for found in ds_dir.rglob(p.name):
        return found

    raise FileNotFoundError(f"No pude resolver '{p_str}' bajo '{ds_dir}'.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", type=str, required=True)
    ap.add_argument("--split_csv",   type=str, required=True)  # CSV ya normalizado (relativo al dataset)
    ap.add_argument("--base_ch",     type=int, required=True)
    ap.add_argument("--batch_size",  type=int, required=True)
    ap.add_argument("--workers",     type=int, required=True)
    ap.add_argument("--threads",     type=int, required=True)
    ap.add_argument("--early_stop_sec", type=float, default=float("inf"))
    ap.add_argument("--result_json", type=str, required=True)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    # ---- fija hilos ANTES de importar torch ----
    t = str(args.threads)
    os.environ["OMP_NUM_THREADS"] = t
    os.environ["MKL_NUM_THREADS"] = t
    os.environ["OPENBLAS_NUM_THREADS"] = t
    os.environ["NUMEXPR_NUM_THREADS"] = t
    os.environ["VECLIB_MAXIMUM_THREADS"] = t
    os.environ["BLIS_NUM_THREADS"] = t

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader

    torch.set_num_threads(args.threads)
    try: torch.set_num_interop_threads(1)
    except Exception: pass

    ds_dir = Path(args.dataset_dir).resolve()
    df = pd.read_csv(args.split_csv)

    class PairsNpyDataset(Dataset):
        def __init__(self, df):
            self.df = df.reset_index(drop=True)
        def __len__(self): return len(self.df)
        def __getitem__(self, i):
            r = self.df.iloc[i]
            lp = smart_resolve(ds_dir, r["low_patch"], "LOW")
            hp = smart_resolve(ds_dir, r["high_patch"], "HIGH")
            L = np.load(lp, mmap_mode="r")
            H = np.load(hp, mmap_mode="r")
            L = np.asarray(L, dtype=np.float32); H = np.asarray(H, dtype=np.float32)
            L = np.clip(L,0,1); H = np.clip(H,0,1)
            return torch.from_numpy(L)[None,...], torch.from_numpy(H)[None,...]

    def double_conv(in_ch, out_ch):
        return nn.Sequential(nn.Conv2d(in_ch,out_ch,3,padding=1), nn.ReLU(inplace=True),
                             nn.Conv2d(out_ch,out_ch,3,padding=1), nn.ReLU(inplace=True))
    class UNet(nn.Module):
        def __init__(self, in_ch=1, out_ch=1, base_ch=32):
            super().__init__()
            self.ec1 = double_conv(in_ch, base_ch)
            self.p1  = nn.MaxPool2d(2)
            self.ec2 = double_conv(base_ch, base_ch*2)
            self.p2  = nn.MaxPool2d(2)
            self.ec3 = double_conv(base_ch*2, base_ch*4)
            self.p3  = nn.MaxPool2d(2)
            self.ec4 = double_conv(base_ch*4, base_ch*8)
            self.p4  = nn.MaxPool2d(2)
            self.bn  = double_conv(base_ch*8, base_ch*16)
            self.u4  = nn.ConvTranspose2d(base_ch*16, base_ch*8, 2, stride=2)
            self.dc4 = double_conv(base_ch*16, base_ch*8)
            self.u3  = nn.ConvTranspose2d(base_ch*8, base_ch*4, 2, stride=2)
            self.dc3 = double_conv(base_ch*8,  base_ch*4)
            self.u2  = nn.ConvTranspose2d(base_ch*4, base_ch*2, 2, stride=2)
            self.dc2 = double_conv(base_ch*4,  base_ch*2)
            self.u1  = nn.ConvTranspose2d(base_ch*2, base_ch, 2, stride=2)
            self.dc1 = double_conv(base_ch*2,  base_ch)
            self.out = nn.Conv2d(base_ch, out_ch, 1)
        def forward(self, x):
            e1 = self.ec1(x); e2 = self.ec2(self.p1(e1))
            e3 = self.ec3(self.p2(e2)); e4 = self.ec4(self.p3(e3))
            b  = self.bn(self.p4(e4))
            d4 = self.u4(b); d4 = torch.cat([d4,e4],1); d4 = self.dc4(d4)
            d3 = self.u3(d4); d3 = torch.cat([d3,e3],1); d3 = self.dc3(d3)
            d2 = self.u2(d3); d2 = torch.cat([d2,e2],1); d2 = self.dc2(d2)
            d1 = self.u1(d2); d1 = torch.cat([d1,e1],1); d1 = self.dc1(d1)
            return self.out(d1)

    dataset = PairsNpyDataset(df)
    prefetch = 2 if args.workers>0 else None
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=False,
                        prefetch_factor=prefetch, persistent_workers=False,
                        drop_last=False)

    model = UNet(1,1, base_ch=args.base_ch)
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit  = nn.MSELoss()

    n_batches = math.ceil(len(dataset)/args.batch_size) if len(dataset)>0 else 0
    start = time.perf_counter()
    pruned = False
    batches_done = 0

    for i,(L,H) in enumerate(loader):
        opt.zero_grad(set_to_none=True)
        y = model(L); loss = crit(y,H)
        loss.backward(); opt.step()
        batches_done += 1
        if (time.perf_counter() - start) > args.early_stop_sec:
            pruned = True
            break

    elapsed = time.perf_counter() - start
    samples = batches_done * args.batch_size
    out = {
        "epoch_time_sec": float(elapsed),
        "batches_done": int(batches_done),
        "batches_total": int(n_batches),
        "samples_per_sec": float(samples/elapsed) if elapsed>0 else 0.0,
        "batches_per_sec": float(batches_done/elapsed) if elapsed>0 else 0.0,
        "pruned": bool(pruned)
    }
    Path(args.result_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.result_json, "w") as f:
        json.dump(out, f)

if __name__ == "__main__":
    main()
