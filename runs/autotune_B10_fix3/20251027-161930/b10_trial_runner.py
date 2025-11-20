
import os, sys, time, json, math, random
from pathlib import Path

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", type=str, required=True)
    ap.add_argument("--split_csv",   type=str, required=True)
    ap.add_argument("--base_ch",     type=int, required=True)
    ap.add_argument("--batch_size",  type=int, required=True)
    ap.add_argument("--workers",     type=int, required=True)
    ap.add_argument("--threads",     type=int, required=True)
    ap.add_argument("--early_stop_sec", type=float, default=float("inf"))
    ap.add_argument("--result_json", type=str, required=True)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    # --------- fija variables de entorno de hilos ANTES de importar torch -------
    t = str(args.threads)
    os.environ["OMP_NUM_THREADS"] = t
    os.environ["MKL_NUM_THREADS"] = t
    os.environ["OPENBLAS_NUM_THREADS"] = t
    os.environ["NUMEXPR_NUM_THREADS"] = t
    os.environ["VECLIB_MAXIMUM_THREADS"] = t
    os.environ["BLIS_NUM_THREADS"] = t

    # --------- ahora podemos importar torch/np/pd sin romper ----------
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader

    torch.set_num_threads(args.threads)
    # mantener interop=1 en CPU (recomendado) — hay que setearlo antes de cualquier paralelismo
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    # ---------------- Dataset ----------------
    class PairsNpyDataset(Dataset):
        def __init__(self, df, mmap=True):
            self.df = df.reset_index(drop=True)
            self.mmap = mmap
        def __len__(self): return len(self.df)
        def _load(self, p):
            a = np.load(p, mmap_mode="r") if self.mmap else np.load(p)
            return np.asarray(a, dtype=np.float32)  # permite copia si hace falta
        def __getitem__(self, i):
            r = self.df.iloc[i]
            L = self._load(r["low_patch"]);  H = self._load(r["high_patch"])
            L = np.clip(L,0,1); H = np.clip(H,0,1)
            return torch.from_numpy(L)[None,...], torch.from_numpy(H)[None,...]

    # ---------------- Modelo (U-Net compacto) ----------------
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

    # ---------------- Carga split ----------------
    ds_dir = Path(args.dataset_dir)
    df = pd.read_csv(args.split_csv)
    # asegurar rutas absolutas por robustez
    def _fix(p): 
        p = Path(p)
        return str(p if p.is_absolute() else (ds_dir / p))
    df["low_patch"]  = df["low_patch"].apply(_fix)
    df["high_patch"] = df["high_patch"].apply(_fix)

    dataset = PairsNpyDataset(df, mmap=True)
    prefetch = 2 if args.workers>0 else None
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=False,
                        prefetch_factor=prefetch, persistent_workers=False,
                        drop_last=False)

    # ---------------- 1 época con early-prune ----------------
    model = UNet(1,1, base_ch=args.base_ch)
    opt   = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit  = nn.MSELoss()

    n_batches = math.ceil(len(dataset)/args.batch_size) if len(dataset)>0 else 0
    start = time.perf_counter()
    pruned = False
    batches_done = 0

    for i,(L,H) in enumerate(loader):
        opt.zero_grad(set_to_none=True)
        y = model(L)
        loss = crit(y,H)
        loss.backward()
        opt.step()
        batches_done += 1
        # early stop por tiempo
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
