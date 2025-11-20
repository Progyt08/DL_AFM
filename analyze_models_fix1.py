# analyze_models_fix1.py
# Agrega fallback para .to_markdown (sin 'tabulate'), maneja rutas robustas, y agrega tolerancia
# al formato de las métricas de evaluación. Compatible con Python 3.11+ y 3.13.

import os, json, math, argparse, time
from pathlib import Path
from typing import Tuple, Optional, List, Dict
import numpy as np
import pandas as pd

# ---- métricas ----
from skimage.metrics import structural_similarity as ssim_skm

HAS_TORCH = True
try:
    import torch
except Exception:
    HAS_TORCH = False

HAS_LPIPS = False
try:
    import lpips  # pip install lpips
    HAS_LPIPS = True
except Exception:
    HAS_LPIPS = False


def mse_np(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def psnr_np(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    m = mse_np(a, b)
    if m <= 1e-12:
        return 99.0
    return 10.0 * math.log10((data_range ** 2) / m)


def ssim_np(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    return float(ssim_skm(a, b, data_range=data_range))


def lpips_pair(a: np.ndarray, b: np.ndarray, net=None) -> float:
    if not (HAS_TORCH and HAS_LPIPS and net is not None):
        return float("nan")
    with torch.no_grad():
        A = torch.from_numpy(a).float()[None, None]  # [1,1,H,W]
        B = torch.from_numpy(b).float()[None, None]
        # LPIPS espera [N,3,H,W] en [-1,1]
        A3 = (A.repeat(1, 3, 1, 1) * 2.0) - 1.0
        B3 = (B.repeat(1, 3, 1, 1) * 2.0) - 1.0
        v = net(A3, B3)
        return float(v.mean().item())


# ---- utils ----
def safe_read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def safe_to_markdown(df: pd.DataFrame) -> str:
    """
    Fallback para cuando falta 'tabulate'. Si falla .to_markdown,
    devuelve un bloque de texto preformateado con .to_string().
    """
    try:
        return df.to_markdown(index=False)  # requiere 'tabulate'
    except Exception:
        return "```\n" + df.to_string(index=False) + "\n```"


def resolve_patch_path(p: str, csv_file: Path) -> str:
    """
    Resuelve rutas relativas del CSV:
    - Si es absoluta y existe -> return
    - Prueba relativo a: csv_dir, csv_dir.parent, cwd, cwd.parent
    - Si sigue sin existir, busca por nombre de archivo (rglob)
    """
    p = p.strip()
    try:
        if os.path.isabs(p) and Path(p).exists():
            return str(Path(p).resolve())
    except Exception:
        pass

    cand_roots = [
        csv_file.parent,               # .../patches_256_TOPN_581_NORM
        csv_file.parent.parent,        # .../Virtual_machine
        Path.cwd(),
        Path.cwd().parent,
    ]

    for root in cand_roots:
        q = (root / p).resolve()
        if q.exists():
            return str(q)

    # última opción: buscar por nombre
    fname = os.path.basename(p)
    for root in cand_roots:
        hits = list(root.rglob(fname))
        if hits:
            return str(hits[0].resolve())

    # Devolver lo más razonable aunque no exista (para mensajes claros río arriba)
    return str((csv_file.parent / p).resolve())


# ---- análisis de runs (entrenamientos) ----
def analyze_train_runs(runs_glob: str) -> pd.DataFrame:
    rows = []
    for d in sorted(Path().glob(runs_glob)):
        if not d.is_dir():
            continue
        cfg = safe_read_json(d / "cfg_used.json", default={})
        final = safe_read_json(d / "final_summary.json", default={})
        best_pt = d / "best.pt"
        log_csv = d / "log.csv"

        row = {
            "run_dir": str(d),
            "dataset_root": cfg.get("dataset_root", ""),
            "split_csv": cfg.get("split_csv", ""),
            "base_ch": cfg.get("base_ch", None),
            "threads": cfg.get("threads", None),
            "workers": cfg.get("workers", None),
            "batch_size": cfg.get("batch_size", None),
            "epochs": cfg.get("epochs", None),
            "best_psnr_reported": final.get("best_psnr", None),
            "final_MSE": (final.get("final_metrics", {}) or {}).get("MSE", None),
            "final_PSNR": (final.get("final_metrics", {}) or {}).get("PSNR", None),
            "final_SSIM": (final.get("final_metrics", {}) or {}).get("SSIM", None),
            "final_LPIPS": (final.get("final_metrics", {}) or {}).get("LPIPS", None),
            "has_best_pt": best_pt.exists(),
            "has_log_csv": log_csv.exists(),
        }

        # Si no hay final_summary, intenta leer el mejor de log.csv
        if row["final_PSNR"] is None and log_csv.exists():
            try:
                df = pd.read_csv(log_csv)
                if "val_PSNR" in df.columns:
                    row["final_PSNR"] = float(df["val_PSNR"].max())
                if "val_SSIM" in df.columns:
                    row["final_SSIM"] = float(df.loc[df["val_PSNR"].idxmax(), "val_SSIM"])
                if "val_MSE" in df.columns:
                    row["final_MSE"] = float(df.loc[df["val_PSNR"].idxmax(), "val_MSE"])
            except Exception:
                pass

        rows.append(row)

    return pd.DataFrame(rows)


# ---- análisis de evaluaciones fixedtest ----
def read_any_metrics_csv(dir_path: Path) -> Optional[pd.DataFrame]:
    """
    Busca archivos típicos de métricas en una carpeta de evaluación.
    Retorna el primero válido.
    """
    candidates = []
    # nombres comunes
    for pat in ("*metrics.csv", "test_metrics.csv", "eval_metrics.csv", "metrics.csv"):
        candidates.extend(dir_path.glob(pat))
    for c in candidates:
        try:
            df = pd.read_csv(c)
            if {"MSE", "PSNR", "SSIM"}.issubset(set(df.columns)):
                df["_metrics_file"] = str(c)
                return df
        except Exception:
            continue
    return None


def analyze_eval_root(eval_root: str) -> pd.DataFrame:
    root = Path(eval_root)
    rows = []
    if not root.exists():
        return pd.DataFrame(rows)

    # Escanea subcarpetas
    for sub in sorted(root.rglob("*")):
        if not sub.is_dir():
            continue
        dfm = read_any_metrics_csv(sub)
        if dfm is None or dfm.empty:
            continue

        row = {
            "eval_dir": str(sub),
            "metrics_file": dfm["_metrics_file"].iloc[0],
            "n_items": int(len(dfm)),
            "mean_MSE": float(dfm["MSE"].mean()),
            "mean_PSNR": float(dfm["PSNR"].mean()),
            "mean_SSIM": float(dfm["SSIM"].mean()),
            "mean_LPIPS": float(dfm["LPIPS"].mean()) if "LPIPS" in dfm.columns else float("nan"),
        }
        rows.append(row)

    return pd.DataFrame(rows)


# ---- baseline LOW vs HIGH usando un único splits.csv ----
def compute_fixed_baseline(
    fixed_csv: str,
    dataset_root_hint: Optional[str] = None
) -> Tuple[pd.DataFrame, str]:
    """
    Lee el CSV (con columnas: pair_id,low_patch,high_patch,split) y calcula
    métricas LOW vs HIGH para las filas split=='test' (o 'eval' si no hay 'test').

    Devuelve (DataFrame, etiqueta_dataset_detectado)
    """
    csv_path = Path(fixed_csv).resolve()
    if not csv_path.exists():
        # permite path relativo al cwd por compat
        raise FileNotFoundError(f"No existe el CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    req = {"low_patch", "high_patch", "split"}
    if not req.issubset(set(df.columns)):
        raise ValueError(f"CSV debe contener columnas: {sorted(req)}")

    # split preferido
    splits_lower = df["split"].str.lower()
    if "test" in set(splits_lower.unique()):
        df = df[splits_lower == "test"].copy()
        split_used = "test"
    elif "eval" in set(splits_lower.unique()):
        df = df[splits_lower == "eval"].copy()
        split_used = "eval"
    else:
        # si no hay test/eval, usa todo (no ideal, pero evita bloqueo)
        split_used = "all"

    if df.empty:
        raise RuntimeError(f"No hay filas con split='{split_used}' en {csv_path}")

    # dataset label (p.ej. patches_256_TOPN_581_NORM)
    dataset_label = csv_path.parent.name

    # LPIPS opcional
    lpips_net = None
    if HAS_TORCH and HAS_LPIPS:
        lpips_net = lpips.LPIPS(net='vgg')
        lpips_net.eval()

    rows = []
    for _, r in df.iterrows():
        pL = resolve_patch_path(str(r["low_patch"]), csv_path)
        pH = resolve_patch_path(str(r["high_patch"]), csv_path)

        if not Path(pL).exists() or not Path(pH).exists():
            # salta pares inexistentes, pero deja registro mínimo
            continue

        a = np.load(pL).astype(np.float32)
        b = np.load(pH).astype(np.float32)
        # [H,W] -> [0,1] asumido
        if a.ndim == 3:  # [1,H,W]
            a = a[0]
        if b.ndim == 3:
            b = b[0]

        m = mse_np(a, b)
        p = psnr_np(a, b, data_range=1.0)
        s = ssim_np(a, b, data_range=1.0)
        l = lpips_pair(a, b, lpips_net)

        rows.append({
            "low_patch": pL,
            "high_patch": pH,
            "split_used": split_used,
            "MSE": m, "PSNR": p, "SSIM": s, "LPIPS": l
        })

    return pd.DataFrame(rows), dataset_label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_glob", type=str, required=True,
                    help="Glob de runs de entrenamiento, ej: runs/train_TOPN_fix5/*")
    ap.add_argument("--eval_root", type=str, required=True,
                    help="Carpeta raíz con evaluaciones (ejecutadas previamente)")
    ap.add_argument("--fixed_csv", type=str, required=True,
                    help="CSV único (con 'split') para baseline LOW vs HIGH")
    args = ap.parse_args()

    out_root = Path("runs/analysis_models")
    out_root.mkdir(parents=True, exist_ok=True)

    # ---- 1) runs de entrenamiento
    print(f"[INFO] Analizando runs: {args.runs_glob}")
    df_runs = analyze_train_runs(args.runs_glob)
    runs_csv = out_root / "analysis_train_runs.csv"
    df_runs.to_csv(runs_csv, index=False)
    print(f"[OK] Guardado: {runs_csv} (n={len(df_runs)})")

    # ---- 2) evaluaciones fixedtest
    print(f"[INFO] Analizando evaluaciones en: {args.eval_root}")
    df_eval = analyze_eval_root(args.eval_root)
    eval_csv = out_root / "analysis_eval_fixedtest.csv"
    df_eval.to_csv(eval_csv, index=False)
    print(f"[OK] Guardado: {eval_csv} (n={len(df_eval)})")

    # ---- 3) baseline desde splits.csv
    print(f"[INFO] Calculando baseline desde: {args.fixed_csv}")
    df_base, ds_label = compute_fixed_baseline(args.fixed_csv)
    base_csv = out_root / f"baseline_fixedtest_{ds_label}.csv"
    df_base.to_csv(base_csv, index=False)
    print(f"[OK] Guardado baseline: {base_csv} (n={len(df_base)})")

    # ---- 4) reporte markdown (sin depender de 'tabulate')
    md = []
    md.append("# Analysis Summary\n")
    md.append("## Train runs (primeras filas)\n")
    if not df_runs.empty:
        show_cols = [c for c in [
            "run_dir", "dataset_root", "split_csv", "base_ch", "batch_size",
            "epochs", "best_psnr_reported", "final_PSNR", "final_SSIM"
        ] if c in df_runs.columns]
        md.append(safe_to_markdown(df_runs[show_cols].head(10)))
    else:
        md.append("_No se encontraron runs._")

    md.append("\n## Evaluaciones fixedtest (promedios)\n")
    if not df_eval.empty:
        show_cols = [c for c in [
            "eval_dir", "n_items", "mean_MSE", "mean_PSNR", "mean_SSIM", "mean_LPIPS"
        ] if c in df_eval.columns]
        md.append(safe_to_markdown(df_eval[show_cols].sort_values("mean_PSNR", ascending=False)))
    else:
        md.append("_No se encontraron evaluaciones en la carpeta indicada._")

    md.append(f"\n## Baseline LOW vs HIGH en `{ds_label}`\n")
    if not df_base.empty:
        md.append(safe_to_markdown(
            df_base[["MSE", "PSNR", "SSIM", "LPIPS"]].describe().round(4)
        ))
        md.append("\n_Nota:_ El número de filas del baseline es el número de pares con "
                  "`split=='test'` (o `eval` si no había `test`) que fueron resueltos correctamente.")
    else:
        md.append("_Baseline vacío (¿no hay filas con `test`/`eval` o rutas inválidas?)._")

    (out_root / "README.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[OK] Resumen en: {out_root/'README.md'}")


if __name__ == "__main__":
    main()
