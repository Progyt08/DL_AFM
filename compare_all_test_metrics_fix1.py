# compare_all_test_metrics_fix1.py
# Recorre runs/eval_fixedtest/*, consolida métricas (PH y LH), calcula mejoras y ranking.
# Genera:
#  - runs/analysis_models/comparative_test_metrics.csv
#  - runs/analysis_models/best_models_by_metric.json
#  - (opcional) runs/analysis_models/comparative_test_metrics.md  (si 'tabulate' está instalado)

import os, json, argparse
from pathlib import Path
import pandas as pd
import numpy as np

def safe_mean(x):
    return float(np.nanmean(x)) if len(x) else float("nan")

def read_metrics_csv_or_summary(run_dir: Path):
    """
    Intenta leer test_metrics.csv (preferido). Si no existe, usa test_metrics_summary.json.
    Devuelve: dict con promedios y n_imagenes, y bandera 'from_csv'.
    Espera columnas *_PH / *_LH cuando hay CSV generado por eval_all_models_fixedtest_fix2.py.
    Si el CSV solo contiene MSE/PSNR/SSIM/LPIPS (sin sufijos), asume que son PH.
    """
    csv_path = run_dir / "test_metrics.csv"
    summ_path = run_dir / "test_metrics_summary.json"

    result = {
        "MSE_PH": np.nan, "PSNR_PH": np.nan, "SSIM_PH": np.nan, "LPIPS_PH": np.nan,
        "MSE_LH": np.nan, "PSNR_LH": np.nan, "SSIM_LH": np.nan, "LPIPS_LH": np.nan,
        "n_images": 0, "from_csv": False
    }

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        cols = df.columns.str.lower().tolist()

        # Detecta esquema con sufijos (_ph/_lh)
        has_ph = any(c.endswith("_ph") for c in cols)
        has_lh = any(c.endswith("_lh") for c in cols)

        if has_ph:
            for k in ["MSE","PSNR","SSIM","LPIPS"]:
                col = f"{k}_PH"
                if col in df.columns:
                    result[col] = safe_mean(df[col].values)
            if has_lh:
                for k in ["MSE","PSNR","SSIM","LPIPS"]:
                    col = f"{k}_LH"
                    if col in df.columns:
                        result[col] = safe_mean(df[col].values)
        else:
            # CSV minimalista: asume métricas son PH
            for k in ["MSE","PSNR","SSIM","LPIPS"]:
                if k in df.columns:
                    result[f"{k}_PH"] = safe_mean(df[k].values)

        result["n_images"] = int(len(df))
        result["from_csv"] = True
        return result

    # Fallback: summary JSON (puede tener solo PH)
    if summ_path.exists():
        try:
            summ = json.loads(summ_path.read_text())
        except Exception:
            return result
        # Intentar claves comunes
        for k in ["MSE","PSNR","SSIM","LPIPS"]:
            if k in summ:
                result[f"{k}_PH"] = float(summ[k])
        # Algunos scripts guardan "MSE_PH" etc.
        for k in ["MSE_PH","PSNR_PH","SSIM_PH","LPIPS_PH","MSE_LH","PSNR_LH","SSIM_LH","LPIPS_LH","n_images"]:
            if k in summ:
                result[k] = float(summ[k]) if k!="n_images" else int(summ[k])
        return result

    return result

def compute_improvements(row):
    """Añade mejoras: positivo es mejor (↑PSNR, ↑SSIM, ↓MSE, ↓LPIPS)."""
    r = dict(row)
    # Si no hay baseline LH, dejar como NaN
    if not np.isnan(r.get("PSNR_LH", np.nan)):
        r["IMP_PSNR"]  = r["PSNR_PH"]  - r["PSNR_LH"]
        r["IMP_SSIM"]  = r["SSIM_PH"]  - r["SSIM_LH"]
        r["IMP_MSE"]   = r["MSE_LH"]   - r["MSE_PH"]
        r["IMP_LPIPS"] = r["LPIPS_LH"] - r["LPIPS_PH"]
    else:
        r["IMP_PSNR"] = r["IMP_SSIM"] = r["IMP_MSE"] = r["IMP_LPIPS"] = np.nan
    return r

def rank_models(df):
    """Crea ranking por métrica y ranking agregado (menor mejor para MSE/LPIPS, mayor mejor para PSNR/SSIM)."""
    out = df.copy()
    # Ranks individuales (NaN -> peor rank)
    out["rank_PSNR"]  = out["PSNR_PH"].rank(ascending=False, method="min", na_option="bottom")
    out["rank_SSIM"]  = out["SSIM_PH"].rank(ascending=False, method="min", na_option="bottom")
    out["rank_MSE"]   = out["MSE_PH"].rank(ascending=True,  method="min", na_option="bottom")
    out["rank_LPIPS"] = out["LPIPS_PH"].rank(ascending=True,  method="min", na_option="bottom")
    # Suma de ranks (ignorando NaN -> rellena con peor rank+1)
    max_rank = int(np.nanmax([out["rank_PSNR"].max(), out["rank_SSIM"].max(), out["rank_MSE"].max(), out["rank_LPIPS"].max()]))
    for c in ["rank_PSNR","rank_SSIM","rank_MSE","rank_LPIPS"]:
        out[c] = out[c].fillna(max_rank + 1)
    out["rank_SUM"] = out[["rank_PSNR","rank_SSIM","rank_MSE","rank_LPIPS"]].sum(axis=1)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_root", type=str, default="runs/eval_fixedtest", help="Carpeta con subcarpetas por modelo.")
    ap.add_argument("--out_dir", type=str, default="runs/analysis_models", help="Salida para CSV/MD/JSON.")
    ap.add_argument("--sort_by", type=str, default="PSNR_PH", choices=["PSNR_PH","SSIM_PH","MSE_PH","LPIPS_PH","rank_SUM"], help="Orden principal de la tabla.")
    ap.add_argument("--write_md", action="store_true", help="Escribe tabla en Markdown (requiere 'tabulate').")
    args = ap.parse_args()

    eval_root = Path(args.eval_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = [d for d in eval_root.glob("*") if d.is_dir()]
    rows = []
    for d in sorted(run_dirs):
        # Identidad del modelo: nombre de carpeta
        model_name = d.name
        met = read_metrics_csv_or_summary(d)
        # Si no hay métricas PH, saltar
        if all(np.isnan([met.get("PSNR_PH", np.nan), met.get("SSIM_PH", np.nan), met.get("MSE_PH", np.nan)])):
            continue

        row = {
            "model": model_name,
            "n_images": met.get("n_images", 0),
            "MSE_PH": met["MSE_PH"], "PSNR_PH": met["PSNR_PH"], "SSIM_PH": met["SSIM_PH"], "LPIPS_PH": met["LPIPS_PH"],
            "MSE_LH": met["MSE_LH"], "PSNR_LH": met["PSNR_LH"], "SSIM_LH": met["SSIM_LH"], "LPIPS_LH": met["LPIPS_LH"],
        }
        row = compute_improvements(row)
        rows.append(row)

    if not rows:
        print(f"[WARN] No se encontraron métricas en {eval_root}.")
        return

    df = pd.DataFrame(rows)

    # Ranking y orden
    df_r = rank_models(df)
    order_col = args.sort_by
    if order_col == "rank_SUM":
        df_r = df_r.sort_values(["rank_SUM","PSNR_PH"], ascending=[True, False]).reset_index(drop=True)
    else:
        asc = order_col in ("MSE_PH", "LPIPS_PH")
        df_r = df_r.sort_values([order_col], ascending=asc).reset_index(drop=True)

    # Selección de columnas para la tabla final
    cols = [
        "model","n_images",
        "PSNR_PH","SSIM_PH","MSE_PH","LPIPS_PH",
        "PSNR_LH","SSIM_LH","MSE_LH","LPIPS_LH",
        "IMP_PSNR","IMP_SSIM","IMP_MSE","IMP_LPIPS",
        "rank_PSNR","rank_SSIM","rank_MSE","rank_LPIPS","rank_SUM"
    ]
    cols = [c for c in cols if c in df_r.columns]
    df_final = df_r[cols].copy()

    # Redondeo bonito
    for c in df_final.columns:
        if c.startswith(("PSNR","SSIM","LPIPS","IMP_")):
            df_final[c] = pd.to_numeric(df_final[c], errors="coerce").round(4)
        if c.startswith("MSE"):
            df_final[c] = pd.to_numeric(df_final[c], errors="coerce").round(6)

    # Ganadores por métrica
    winners = {}
    if "PSNR_PH" in df_final:
        winners["best_PSNR"]  = df_final.loc[df_final["PSNR_PH"].idxmax(), ["model","PSNR_PH"]].to_dict()
    if "SSIM_PH" in df_final:
        winners["best_SSIM"]  = df_final.loc[df_final["SSIM_PH"].idxmax(), ["model","SSIM_PH"]].to_dict()
    if "MSE_PH" in df_final:
        winners["best_MSE"]   = df_final.loc[df_final["MSE_PH"].idxmin(), ["model","MSE_PH"]].to_dict()
    if "LPIPS_PH" in df_final and not df_final["LPIPS_PH"].isna().all():
        winners["best_LPIPS"] = df_final.loc[df_final["LPIPS_PH"].idxmin(), ["model","LPIPS_PH"]].to_dict()
    if "rank_SUM" in df_r:
        winners["best_overall"] = df_r.loc[df_r["rank_SUM"].idxmin(), ["model","rank_SUM"]].to_dict()

    # Guardados
    out_csv = out_dir / "comparative_test_metrics.csv"
    df_final.to_csv(out_csv, index=False)
    print(f"[OK] Tabla comparativa: {out_csv} (n={len(df_final)})")

    out_json = out_dir / "best_models_by_metric.json"
    out_json.write_text(json.dumps(winners, indent=2))
    print(f"[OK] Mejores por métrica: {out_json}")

    if args.write_md:
        try:
            from tabulate import tabulate
            out_md = out_dir / "comparative_test_metrics.md"
            md = tabulate(df_final, headers="keys", tablefmt="github", showindex=False)
            out_md.write_text(md)
            print(f"[OK] Tabla Markdown: {out_md}")
        except Exception:
            print("[INFO] 'tabulate' no está instalado — omitiendo Markdown. (pip install tabulate)")

if __name__ == "__main__":
    main()
