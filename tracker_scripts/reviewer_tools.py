"""
reviewer_tools.py  -  menu-driven helper for the reviewer revisions (tracker experiments first).

HOW TO RUN (PyCharm): put this file in the SAME folder as Tracker_Pipeline.py, open it, check the PATHS block
below, press Shift+F10 and type a menu number in the Run window. Type h for the step-by-step guide.
Run the GPU options on the PC that produced the reported timing and memory numbers (the RTX 4070), not the 5080.

WHAT IT DOES
  * keeps the original two-stage procedure and the original grids (Stage 1: confidence/IoU, Stage 2: tracker
    parameters), but lets you choose the hyperparameters WITHOUT one held-out dataset (default: Avenue), then evaluates
    that dataset with the chosen settings, with the extra metrics the reviewers asked for (DetA, AssA, FP, FN, IDSW).
  * re-runs baseline and in-sample final settings with the same extra metrics and a clean memory protocol.
  * checks that HOTA/MOTA/IDF1 reproduce your original numbers before you trust anything new.

SAFETY: every new result goes to a NEW folder next to this file. Your original files (baseline_results.csv,
final_results_*.csv, tuning_*.csv, compression CSVs, eval JSONs) are only READ. The tool refuses to write inside
tracker_outputs and refuses to overwrite an existing run file.
"""
import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
except ImportError:          # the no-GPU options work without it
    torch = None

BASE = Path(__file__).resolve().parent

# =========================== PATHS TO CHECK ===========================
ORIGINAL_DIR = Path(r"C:\Users\USER\PycharmProjects\Multi-Object-Tracking-in-Surveillance-Videos\tracker_outputs")
# ^ holds baseline_results.csv, final_results_<tracker>.csv, tuning_<tracker>.csv  (READ ONLY)
COMPRESS_DIR = ORIGINAL_DIR / "compression"
ORIGINAL_COMPRESSION_CSV = COMPRESS_DIR / "compression_results_bytetrack_90s_break.csv"   # source of the compression table (READ ONLY)
GMOT_YAML = str(BASE / "gmot.yaml")                                    # only used by the optional detector option
GMOT_VAL_LABELS = Path(r"D:\datasets\gmot_yolo\val\labels")             # only used by the optional detector option
DETECTOR_CHECK_WEIGHTS = r"D:\runs_final\detect\all_datasets\weights\best.pt"
DEFAULT_OUT_FOLDER = "reviewer_revision_outputs"
# The tracker options take their sequences and gt.txt files from DATASETS inside Tracker_Pipeline.py.
# ======================================================================

TOLERANCE = 0.5      # HOTA/MOTA/IDF1 points; a re-run should reproduce the originals within this
DEFAULT_HOLDOUT = "avenue"

# Settings used for the ORIGINAL tables (verified from the tuning CSVs and Tracker_Pipeline.py)
FINAL = {   # in-sample: chosen using all four datasets
    "bytetrack": dict(conf=0.01, iou=0.5, params={"track_high_thresh": 0.4, "track_buffer": 20, "match_thresh": 0.8}),
    "ocsort":    dict(conf=0.2,  iou=0.5, params={"det_thresh": 0.3, "max_age": 20, "min_hits": 1, "iou_threshold": 0.6}),
    "deepsort":  dict(conf=0.3,  iou=0.5, params={"max_dist": 0.1, "max_age": 30, "n_init": 3, "max_iou_dist": 0.9}),
}
BASELINE = {   # published defaults, Def_conf 0.01 / Def_iou 0.6 as in Tracker_Pipeline.py
    "bytetrack": dict(conf=0.01, iou=0.6, params={"track_high_thresh": 0.5, "track_buffer": 30, "match_thresh": 0.8}),
    "ocsort":    dict(conf=0.01, iou=0.6, params={"det_thresh": 0.5, "max_age": 30, "min_hits": 3, "iou_threshold": 0.3}),
    "deepsort":  dict(conf=0.01, iou=0.6, params={"max_dist": 0.2, "max_age": 30, "n_init": 3, "max_iou_dist": 0.7}),
}
TUNING_FILES = {   # same grids as TrackerGrids in Tracker_Pipeline.py (results already stored in the tuning CSVs)
    "bytetrack": ("tuning_bytetrack.csv", ["track_high_thresh", "track_buffer", "match_thresh"]),
    "ocsort":    ("tuning_ocsort.csv",    ["det_thresh", "max_age", "min_hits", "iou_threshold"]),
    "deepsort":  ("tuning_deepsort.csv",  ["max_dist", "max_age", "n_init", "max_iou_dist"]),
}
INT_PARAMS = {"track_buffer", "max_age", "n_init", "min_hits"}
DATASET_ORDER = ["avenue", "UCSD", "shanghai", "gmot"]
VARIANTS = {   # compression variants -> weights file inside COMPRESS_DIR (names as created by Compression_Pipeline.py)
    "baseline": "baseline/model.pt",
    "prune20": "prune20/model.pt", "prune40": "prune40/model.pt", "prune60": "prune60/model.pt",
    "prune20_ft15ep": "prune20_ft15ep/model.pt", "prune40_ft15ep": "prune40_ft15ep/model.pt",
    "prune60_ft15ep": "prune60_ft15ep/model.pt",
    "fp16_only": "fp16_only/model_fp16.torchscript",
    "prune20_ft15ep_fp16": "prune20_ft15ep_fp16/model_fp16.torchscript",
    "prune40_ft15ep_fp16": "prune40_ft15ep_fp16/model_fp16.torchscript",
    "prune60_ft15ep_fp16": "prune60_ft15ep_fp16/model_fp16.torchscript",
}
TRACKER_BENCH = "tracker_benchmark"      # variant label for the normal detector weights (Tracker_Pipeline.DetectorWeights)

OUT_DIR = BASE / DEFAULT_OUT_FOLDER
_parts = {}
_tp = None


# ================================================================ helpers
def ask(prompt, default=None):
    s = input(f"{prompt}" + (f" [{default}]" if default is not None else "") + ": ").strip()
    return s if s else (str(default) if default is not None else "")


def choose(prompt, options, default=1):
    print(prompt)
    for i, o in enumerate(options, 1):
        print(f"  {i}. {o}")
    while True:
        s = ask("Selection", default)
        if s.isdigit() and 1 <= int(s) <= len(options):
            return int(s) - 1
        print("  not a valid choice")


def check_out_dir(path):
    """Refuse to write into the folder that holds the original results."""
    p = Path(path).resolve()
    orig = ORIGINAL_DIR.resolve()
    if p == orig or orig in p.parents:
        sys.exit(f"REFUSED: {p} is inside the original results folder {orig}. Choose another output folder.")
    p.mkdir(parents=True, exist_ok=True)


def unique_path(folder, name):
    p = Path(folder) / name
    stem, k = p.stem, 2
    while p.exists():
        p = Path(folder) / f"{stem}__v{k}{Path(name).suffix}"
        k += 1
    return p


def save_table(df, stem):
    """Write a table as CSV and JSON into the output folder, never over an existing file."""
    check_out_dir(OUT_DIR)
    csv_p = unique_path(OUT_DIR, f"{stem}.csv")
    df.to_csv(csv_p, index=False)
    df.to_json(csv_p.with_suffix(".json"), orient="records", indent=2)
    print(f"Saved {csv_p.name} (+ .json) in {OUT_DIR}")


def load_tp():
    """Import Tracker_Pipeline once and make it return DetA/AssA as well."""
    global _tp
    if _tp is not None:
        return _tp
    import Tracker_Pipeline as tp
    tp.compute_hota = hota_with_parts     # evaluate_sequence looks this up at call time
    _tp = tp
    return tp


def hota_parts(gt_df, pred_df, iou_threshold=0.5):
    """Same computation as compute_hota in Tracker_Pipeline.py, but also returns DetA and AssA."""
    import motmetrics as mm
    from trackeval.metrics import HOTA
    metric = HOTA({"THRESHOLD": iou_threshold})
    frames = sorted(set(gt_df["frame"]) | set(pred_df["frame"]))
    gt_ids_all = sorted(gt_df["id"].unique().tolist())
    pr_ids_all = sorted(pred_df["id"].unique().tolist())
    gmap = {v: i for i, v in enumerate(gt_ids_all)}
    pmap = {v: i for i, v in enumerate(pr_ids_all)}
    gt_ids, tr_ids, sims = [], [], []
    n_gt = n_tr = 0
    for f in frames:
        g = gt_df[gt_df["frame"] == f]
        p = pred_df[pred_df["frame"] == f]
        gi = np.array([gmap[i] for i in g["id"].tolist()], dtype=np.int32)
        pi = np.array([pmap[i] for i in p["id"].tolist()], dtype=np.int32)
        gb = g[["x", "y", "w", "h"]].to_numpy()
        pb = p[["x", "y", "w", "h"]].to_numpy()
        sim = 1.0 - mm.distances.iou_matrix(gb, pb) if len(gb) and len(pb) else np.zeros((len(gb), len(pb)))
        gt_ids.append(gi); tr_ids.append(pi); sims.append(sim)
        n_gt += len(gi); n_tr += len(pi)
    res = metric.eval_sequence({
        "num_timesteps": len(frames), "num_gt_dets": n_gt, "num_tracker_dets": n_tr,
        "num_gt_ids": len(gt_ids_all), "num_tracker_ids": len(pr_ids_all),
        "gt_ids": gt_ids, "tracker_ids": tr_ids, "similarity_scores": sims,
    })
    return {k: float(np.mean(res[k])) * 100 for k in ("HOTA", "DetA", "AssA")}


def hota_with_parts(gt_df, pred_df, iou_threshold=0.5):
    parts = hota_parts(gt_df, pred_df, iou_threshold)
    _parts.update(parts)
    return parts["HOTA"]


def clean():
    pass
    #gc.collect()
    #if torch is not None and torch.cuda.is_available():
     #   torch.cuda.synchronize()
    #   torch.cuda.empty_cache()
     #   torch.cuda.reset_peak_memory_stats()


def typed_params(row, cols):
    return {c: (int(row[c]) if c in INT_PARAMS else float(row[c])) for c in cols}


# ================================================================ hyperparameter selection WITHOUT a held-out dataset
def select_configs(holdout, show=True):
    """
    Same two stages as Tracker_Pipeline.py, but the choice uses only the datasets other than `holdout`
    (holdout=None uses all four, for comparison). Selection rule, identical in both stages: highest HOTA
    averaged over the tuning datasets, among the settings that were evaluated on all of them.
      Stage 1: confidence/IoU pair (grid results with the default tracker parameters)
      Stage 2: tracker parameters (grid results; each dataset's rows used that dataset's own best conf/IoU,
               exactly as in the original run)
    The grid values for the tuning datasets do not depend on the held-out dataset, so the stored results are
    what a re-run would give (option 2 spot-checks this).
    """
    chosen = {}
    for trk, (fname, cols) in TUNING_FILES.items():
        df = pd.read_csv(ORIGINAL_DIR / fname)
        tune = [d for d in DATASET_ORDER if d != holdout and d in set(df["dataset_name"])]
        p1 = (df[(df["stage"] == 1) & df["dataset_name"].isin(tune)]
              .pivot_table(index=["conf", "iou"], columns="dataset_name", values="HOTA (%)", aggfunc="first").dropna())
        m1 = p1.mean(axis=1).sort_values(ascending=False, kind="mergesort")
        conf, iou = (float(x) for x in m1.index[0])
        s2 = df[(df["stage"] == 2) & df["dataset_name"].isin(tune)].copy()
        s2["key"] = s2[cols].astype(str).agg("|".join, axis=1)
        p2 = s2.pivot_table(index="key", columns="dataset_name", values="HOTA (%)", aggfunc="first").dropna()
        m2 = p2.mean(axis=1).sort_values(ascending=False, kind="mergesort")
        rows = s2.drop_duplicates("key").set_index("key")
        params = typed_params(rows.loc[m2.index[0]], cols)
        same_iou = m1[[ix for ix in m1.index if ix[1] == iou]]
        conf_inert = bool(len(same_iou) > 1 and same_iou.max() - same_iou.min() < 1e-9)
        chosen[trk] = dict(conf=conf, iou=iou, params=params, tuned_on=tune, confidence_has_no_effect_on_accuracy=conf_inert,
                           stage1_mean_HOTA=round(float(m1.iloc[0]), 2), stage2_mean_HOTA=round(float(m2.iloc[0]), 2))
        if show:
            tag = f"held out: {holdout}" if holdout else "all four datasets (comparison only)"
            print(f"\n--- {trk.upper()} | {tag} | tuned on: {', '.join(tune)}")
            print("  Stage 1, top 3 confidence/IoU pairs by mean HOTA over the tuning datasets")
            for (c, i), v in m1.head(3).items():
                print(f"     conf {c:<5} iou {i:<4}  mean HOTA {v:6.2f}   per dataset: " +
                      ", ".join(f"{d} {p1.loc[(c, i), d]:.1f}" for d in tune))
            print("  Stage 2, top 3 tracker-parameter sets by mean HOTA over the tuning datasets")
            for k, v in m2.head(3).items():
                prm = typed_params(rows.loc[k], cols)
                print(f"     {prm}  mean HOTA {v:6.2f}")
            print(f"  CHOSEN -> conf {conf}, iou {iou}, params {params}")
            if conf_inert:
                print("  NOTE: every confidence value in the grid gives IDENTICAL accuracy for this tracker (it discards detections below\n"
                      "        its own threshold), so the confidence choice is a tie broken toward the lowest value. It only changes speed and memory.")
            if holdout:
                u = FINAL[trk]
                print(f"  (the in-sample table used conf {u['conf']}, iou {u['iou']}, params {u['params']})")
    return chosen


def fold_config_file(holdouts):
    """Select for each held-out dataset and save to a NEW json file (used by the 'lodo' runs)."""
    check_out_dir(OUT_DIR)
    fold = {h: select_configs(h, show=True) for h in holdouts}
    p = unique_path(OUT_DIR, "heldout_fold_configs.json")
    p.write_text(json.dumps(fold, indent=2))
    print(f"\nSaved {p.name} in {OUT_DIR}")
    print("\nPaste-ready, in the style of the TrackerDefaults block in Tracker_Pipeline.py:")
    for h in holdouts:
        print(f"# held out: {h}")
        print("TrackerDefaults_HeldOut = {")
        for trk, c in fold[h].items():
            print(f'    "{trk}": {c["params"]},   # conf={c["conf"]}, iou={c["iou"]}')
        print("}")
    return p


# ================================================================ worker (one fresh process = one run)
def worker(a):
    out = Path(a.out)
    check_out_dir(out)
    tp = load_tp()
    if out.resolve() == Path(tp.OutDir).resolve() or Path(tp.OutDir).resolve() in out.resolve().parents:
        sys.exit("REFUSED: output folder is inside Tracker_Pipeline.OutDir (original results).")
    if a.weights:
        tp.DetectorWeights = a.weights
    (out / "mot").mkdir(exist_ok=True)
    csv_path = out / f"remeasure_{a.config}_{a.variant}_run{a.run}.csv"
    if csv_path.exists():
        sys.exit(f"REFUSED: {csv_path.name} already exists in {out}. Use a new output folder name.")
    if a.config == "lodo":
        fold = json.loads(Path(a.fold_config).read_text())
        datasets = a.datasets or list(fold)
        cfg_for = lambda trk, ds: fold[ds][trk]
    else:
        settings = FINAL if a.config == "final" else BASELINE
        datasets = a.datasets or list(tp.DATASETS)
        cfg_for = lambda trk, ds: settings[trk]
    rows = []
    for trk in a.trackers:
        for di, ds in enumerate(datasets):
            cfg = cfg_for(trk, ds)
            for img_folder, gt_path in tp.DATASETS[ds]:
                seq = Path(img_folder).parent.name
                clean()
                out_file = out / "mot" / f"{a.config}_{a.variant}_run{a.run}_{ds}_{seq}_{trk}.txt"
                t = tp.tracker_on_sequence(img_folder, trk, cfg["params"], out_file, cfg["conf"], cfg["iou"])
                r = tp.evaluate_sequence(gt_path, str(out_file))
                gt_df, pr_df = tp.load_mot(gt_path), tp.load_mot(str(out_file))
                rows.append(dict(
                    config=a.config, variant=a.variant, run=a.run, tracker=trk, dataset=ds, sequence=seq,
                    conf=cfg["conf"], iou=cfg["iou"], params=json.dumps(cfg["params"]),
                    frames=t["frames"], fps=t["fps"], latency_ms=t["latency_mean_ms"], peak_vram_mb=t["peak_vram_mb"],
                    HOTA=r["hota_pct"], DetA=round(_parts["DetA"], 2), AssA=round(_parts["AssA"], 2),
                    MOTA=r["mota_pct"], IDF1=r["idf1_pct"],
                    GT=len(gt_df), PRED=len(pr_df), GT_IDS=gt_df["id"].nunique(), PRED_IDS=pr_df["id"].nunique(),
                    IDSW=int(r["num_switches"]), FN=int(r["num_misses"]), FP=int(r["num_false_positives"]),
                ))
                pd.DataFrame(rows).to_csv(csv_path, index=False)      # saved after every sequence
            if a.pause and di < len(datasets) - 1:
                print(f"[{trk}/{ds}] done, pausing {a.pause}s")
                time.sleep(a.pause)
    print(f"Saved {csv_path}")


def launch(config, trackers, datasets, runs, pause, weights=None, variant=TRACKER_BENCH, fold_config=None):
    """Start each run in its own Python process (so GPU memory cannot carry over between runs)."""
    check_out_dir(OUT_DIR)
    for run in range(1, runs + 1):
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--config", config,
               "--trackers", *trackers, "--run", str(run), "--pause", str(pause),
               "--variant", variant, "--out", str(OUT_DIR)]
        if datasets:
            cmd += ["--datasets", *datasets]
        if weights:
            cmd += ["--weights", str(weights)]
        if fold_config:
            cmd += ["--fold-config", str(fold_config)]
        print(f"\n=== {variant} | {config} | {', '.join(trackers)} | run {run}/{runs} ===")
        subprocess.run(cmd, check=False)


# ================================================================ menu actions
def menu_select():
    labels = ["avenue (recommended)", "UCSD", "shanghai", "gmot", "all four folds, one after another",
              "none: use all four datasets (comparison only, this is what the in-sample table did)"]
    i = choose("Held-out dataset (its results are NOT used for choosing the hyperparameters):", labels)
    holdouts = [DATASET_ORDER[i]] if i < 4 else (DATASET_ORDER if i == 4 else [None])
    if holdouts == [None]:
        select_configs(None, show=True)
    else:
        fold_config_file(holdouts)


def menu_verify_grid():
    tp = load_tp()
    trk = list(TUNING_FILES)[choose("Tracker:", ["ByteTrack", "OC-SORT", "DeepSORT"])]
    ds = DATASET_ORDER[choose("Tuning dataset to re-check (not the held-out one):",
                              ["avenue", "UCSD", "shanghai", "gmot"], default=2)]
    n = int(ask("How many random grid cells to re-run", 3))
    fname, cols = TUNING_FILES[trk]
    df = pd.read_csv(ORIGINAL_DIR / fname)
    cells = df[(df["stage"] == 2) & (df["dataset_name"] == ds)].sample(n, random_state=1)
    tmp = OUT_DIR / "spotcheck_mot" / ds
    tmp.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, r in cells.iterrows():
        clean()
        avg = tp.evaluate_dataset(ds, trk, typed_params(r, cols), tmp, float(r["conf"]), float(r["iou"]))
        d = dict(tracker=trk, dataset=ds, params=json.dumps(typed_params(r, cols)), conf=r["conf"], iou=r["iou"],
                 HOTA_stored=r["HOTA (%)"], HOTA_rerun=avg["hota_pct"], MOTA_stored=r["MOTA (%)"], MOTA_rerun=avg["mota_pct"],
                 IDF1_stored=r["IDF1 (%)"], IDF1_rerun=avg["idf1_pct"])
        d["max_abs_diff"] = round(max(abs(d["HOTA_stored"] - d["HOTA_rerun"]), abs(d["MOTA_stored"] - d["MOTA_rerun"]),
                                      abs(d["IDF1_stored"] - d["IDF1_rerun"])), 3)
        rows.append(d)
    res = pd.DataFrame(rows)
    print(res[["params", "HOTA_stored", "HOTA_rerun", "MOTA_stored", "MOTA_rerun", "IDF1_stored", "IDF1_rerun", "max_abs_diff"]].to_string(index=False))
    ok = (res["max_abs_diff"] <= TOLERANCE).all()
    print("\nRESULT:", "the stored grid values are reproduced, so the stored grid can be reused for selection." if ok else
          "DIFFERENCES FOUND: the stored grid does not reproduce. Check weights/paths before reusing it.")
    save_table(res, f"grid_spotcheck_{trk}_{ds}")


def menu_remeasure():
    config = ["final", "baseline", "lodo"][choose("Settings:", [
        "final, in-sample (chosen using all four datasets)  -> the tuned tracker table (Table 9) with extra metrics",
        "baseline (published defaults)                       -> the baseline tracker table with extra metrics",
        "held-out (hyperparameters chosen WITHOUT the dataset being evaluated) -> the new out-of-sample table"])]
    tr = choose("Trackers:", ["ByteTrack only (quick)", "ByteTrack, OC-SORT and DeepSORT (DeepSORT is slow)"])
    trackers = ["bytetrack"] if tr == 0 else ["bytetrack", "ocsort", "deepsort"]
    fold_config, datasets = None, None
    if config == "lodo":
        k = choose("Which dataset(s) to hold out and evaluate:", ["avenue only (recommended default)", "all four folds"])
        holdouts = [DEFAULT_HOLDOUT] if k == 0 else DATASET_ORDER
        fold_config = fold_config_file(holdouts)
        datasets = holdouts
        input("\nCheck the chosen hyperparameters above, then press Enter to start the runs (Ctrl+C to stop)...")
    else:
        tp = load_tp()
        ds = choose("Datasets:", ["all four"] + [f"only {d} (smoke test)" for d in tp.DATASETS])
        datasets = None if ds == 0 else [list(tp.DATASETS)[ds - 1]]
    runs = int(ask("Repeated runs (1 is enough for DetA/AssA/FP/FN; use 3 for the FPS/VRAM spread)", 1 if config == "lodo" else 3))
    pause = int(ask("Pause between datasets in seconds", 30))
    launch(config, trackers, datasets, runs, pause, fold_config=fold_config)
    print("\nNext: option 4 compares the new numbers with your original CSVs.")


def menu_compression():
    names = list(VARIANTS)
    mode = choose("Compression variants with ByteTrack. Which setting?", [
        "in-sample final settings, all datasets (as in the original compression table)",
        "held-out, Avenue only (about a quarter of the cost)",
        "held-out, all four folds (same cost as the original table; each dataset is evaluated with ByteTrack settings chosen WITHOUT it)"])
    print("\nLONG: every variant is a full evaluation. Start with a few variants (for example 1 and 8: baseline and fp16_only),")
    print("check that the conclusions hold, then run the rest. Held-out runs use the SAME fold settings as option 3 (the choice is deterministic).")
    for i, n in enumerate(names, 1):
        print(f"  {i:2d}. {n}")
    sel = ask("Variants (numbers separated by commas, or 'all')", "1")
    idx = range(len(names)) if sel.lower() == "all" else [int(x) - 1 for x in sel.split(",") if x.strip().isdigit()]
    runs = int(ask("Repeated runs per variant", 1))
    pause = int(ask("Pause between datasets in seconds", 30))
    fold_config, datasets = None, None
    if mode > 0:
        holdouts = [DEFAULT_HOLDOUT] if mode == 1 else DATASET_ORDER
        fold_config = fold_config_file(holdouts)
        datasets = holdouts
        input("\nCheck the chosen ByteTrack settings above (only the ByteTrack lines are used here), then press Enter to start (Ctrl+C to stop)...")
    for i in idx:
        n = names[i]
        w = COMPRESS_DIR / VARIANTS[n]
        if not w.exists():
            print(f"missing {w}, skipped")
            continue
        launch("lodo" if mode > 0 else "final", ["bytetrack"], datasets, runs, pause,
               weights=w, variant=n, fold_config=fold_config)
    print("\nNext: option 4 summarises. Held-out compression rows have no original to match; the in-sample rows are checked against the original compression CSV.")


def original_results(cfg, variant, tracker):
    """Read-only: the original per-dataset results to compare against, or None."""
    try:
        if cfg == "lodo":
            return None
        if cfg == "baseline" and variant == TRACKER_BENCH:
            d = pd.read_csv(ORIGINAL_DIR / "baseline_results.csv")
            d = d[d["tracker_name"] == tracker].rename(columns={"dataset_name": "dataset"})
        elif variant == TRACKER_BENCH:
            d = pd.read_csv(ORIGINAL_DIR / f"final_results_{tracker}.csv").rename(columns={"dataset_name": "dataset"})
        else:
            d = pd.read_csv(ORIGINAL_COMPRESSION_CSV)
            d = d[d["variant"] == variant]
        return d.set_index("dataset")
    except Exception as e:
        print(f"  (could not read the original file for {variant}/{tracker}: {type(e).__name__})")
        return None


def compare_with_originals(per_ds, cfg):
    rows = []
    for (variant, tracker), g in per_ds.groupby(["variant", "tracker"]):
        orig = original_results(cfg, variant, tracker)
        if orig is None:
            continue
        new = g.groupby("dataset")[["HOTA", "MOTA", "IDF1", "FPS", "VRAM"]].mean()
        for ds, r in new.iterrows():
            if ds not in orig.index:
                continue
            o = orig.loc[ds]
            d = {m: float(r[m]) - float(o[f"{m} (%)"]) for m in ("HOTA", "MOTA", "IDF1")}
            rows.append(dict(variant=variant, tracker=tracker, dataset=ds,
                             dHOTA=round(d["HOTA"], 2), dMOTA=round(d["MOTA"], 2), dIDF1=round(d["IDF1"], 2),
                             FPS_orig=round(float(o["FPS"]), 1), FPS_new=round(float(r["FPS"]), 1),
                             VRAM_orig=round(float(o["Peak VRAM (MB)"]), 1), VRAM_new=round(float(r["VRAM"]), 1),
                             accuracy=("OK" if max(abs(v) for v in d.values()) <= TOLERANCE else "CHECK")))
    return pd.DataFrame(rows)


def heldout_vs_insample(per_ds):
    """Held-out result (new) next to the in-sample result (original final_results_*.csv), per dataset."""
    rows = []
    h = per_ds[(per_ds["config"] == "lodo") & (per_ds["variant"] == TRACKER_BENCH)]
    for (tracker, ds), g in h.groupby(["tracker", "dataset"]):
        orig = original_results("final", TRACKER_BENCH, tracker)
        if orig is None or ds not in orig.index:
            continue
        o, m = orig.loc[ds], g[["HOTA", "MOTA", "IDF1", "DetA", "AssA"]].mean()
        rows.append(dict(tracker=tracker, dataset=ds,
                         HOTA_in_sample=round(float(o["HOTA (%)"]), 2), HOTA_held_out=round(float(m["HOTA"]), 2),
                         MOTA_in_sample=round(float(o["MOTA (%)"]), 2), MOTA_held_out=round(float(m["MOTA"]), 2),
                         IDF1_in_sample=round(float(o["IDF1 (%)"]), 2), IDF1_held_out=round(float(m["IDF1"]), 2),
                         DetA_held_out=round(float(m["DetA"]), 2), AssA_held_out=round(float(m["AssA"]), 2)))
    return pd.DataFrame(rows)


def summarise():
    folder = ask("Folder with the re-measured runs", OUT_DIR.name)
    src = BASE / folder
    files = sorted(src.glob("remeasure_*_run*.csv"))
    if not files:
        print(f"No remeasure_*_run*.csv in {src}")
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    key = ["config", "variant", "run", "tracker"]
    per_ds = (df.groupby(key + ["dataset"])
                .agg(HOTA=("HOTA", "mean"), DetA=("DetA", "mean"), AssA=("AssA", "mean"),
                     MOTA=("MOTA", "mean"), IDF1=("IDF1", "mean"), FPS=("fps", "mean"),
                     VRAM=("peak_vram_mb", "max"), GT=("GT", "sum"), PRED=("PRED", "sum"),
                     FN=("FN", "sum"), FP=("FP", "sum"), IDSW=("IDSW", "sum"),
                     GT_IDS=("GT_IDS", "sum"), PRED_IDS=("PRED_IDS", "sum")).reset_index())
    cols = ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "FPS", "VRAM"]
    overall = per_ds.groupby(key)[cols].mean().reset_index()

    def mean_sd(frame, by, columns):
        g = frame.groupby(by)
        m, s, n = g[columns].mean(), g[columns].std(ddof=1), g["run"].nunique()
        out = m.copy().astype(object)
        for c in columns:
            out[c] = [f"{a:.2f} +/- {b:.2f}" if k > 1 else f"{a:.2f} (1 run)" for a, b, k in zip(m[c], s[c].fillna(0), n)]
        return out

    for cfg in sorted(df["config"].unique()):
        o, p = overall[overall.config == cfg], per_ds[per_ds.config == cfg]
        print(f"\n################  {cfg.upper()} settings  ################")
        if cfg != "lodo":
            print("\n=== 1. Consistency with the ORIGINAL results (read-only) ===")
            print("HOTA/MOTA/IDF1 should reproduce the originals (diff within +/-%.1f). FPS and VRAM are what is being re-measured." % TOLERANCE)
            cmp_df = compare_with_originals(p, cfg)
            if len(cmp_df):
                print(cmp_df.to_string(index=False))
                if (cmp_df["accuracy"] == "CHECK").any():
                    print("\n*** CHECK rows: accuracy differs from the original run. Before trusting anything, confirm the weights file,")
                    print("*** the conf/IoU/tracker settings (BASELINE/FINAL dicts) and the dataset paths used here match the original run.")
                save_table(cmp_df, f"consistency_with_originals_{cfg}")
        else:
            print("Held-out runs have no original to match: the hyperparameters were chosen without these datasets.")
        print("\n=== 2. Overall (equal mean over the datasets that were run) ===")
        print(mean_sd(o, ["variant", "tracker"], cols).to_string())
        print("\n=== 3. Peak VRAM per dataset (MB), maximum over sequences ===")
        print(mean_sd(p, ["variant", "tracker", "dataset"], ["VRAM"]).to_string())
        first = p[p["run"] == p.groupby(["variant", "tracker"])["run"].transform("min")].copy()
        first["FP/GT"] = first["FP"] / first["GT"]
        first["FN/GT"] = first["FN"] / first["GT"]
        first["IDs pred/GT"] = first["PRED_IDS"] / first["GT_IDS"]
        show = ["variant", "tracker", "dataset", "HOTA", "DetA", "AssA", "MOTA", "IDF1",
                "GT", "PRED", "FP", "FN", "IDSW", "FP/GT", "FN/GT", "IDs pred/GT"]
        print("\n=== 4. Diagnostics per dataset (counts are sums over sequences, first run) ===")
        print(first[show].round(2).to_string(index=False))
        print("Reading guide: FP/GT above 1 means more false alarms than ground-truth boxes, which makes MOTA negative.\n"
              "Low DetA with ok AssA = a detection problem; ok DetA with low AssA = an identity/association problem.\n"
              "IDs pred/GT far above 1 = tracks are fragmented.")
    hv = heldout_vs_insample(per_ds)
    if len(hv):
        print("\n################  HELD-OUT versus IN-SAMPLE (same tracker, same dataset)  ################")
        print(hv.to_string(index=False))
        print("In-sample = hyperparameters chosen using this dataset too (original table). Held-out = chosen without it.")
        save_table(hv, "heldout_vs_insample")
    save_table(overall, "summary_overall")
    save_table(per_ds, "summary_per_dataset")


def gt_statistics():
    tp = load_tp()
    rows = []
    for ds, clips in tp.DATASETS.items():
        for img_folder, gt_path in clips:
            folder = Path(img_folder)
            n_frames = len(list(folder.glob("*.jpg"))) or len(list(folder.glob("*.png")))
            gt = pd.read_csv(gt_path, header=None).iloc[:, :6]
            gt.columns = ["frame", "id", "x", "y", "w", "h"]
            tracks = gt["id"].nunique()
            rows.append(dict(dataset=ds, sequence=folder.parent.name, frames=n_frames,
                             annotated_frames=gt["frame"].nunique(), boxes=len(gt), tracks=tracks,
                             boxes_per_frame=round(len(gt) / max(n_frames, 1), 2),
                             mean_track_len=round(len(gt) / max(tracks, 1), 1),
                             mean_box_height_px=round(gt["h"].mean(), 1)))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print("\nPer dataset:")
    print(df.groupby("dataset")[["frames", "boxes", "tracks"]].sum().to_string())
    save_table(df, "gt_statistics")


def analyse_model(nn_model):
    total = nonzero = filt_total = filt_zero = 0
    for p in nn_model.parameters():
        total += p.numel()
        nonzero += int((p != 0).sum())
    for name, m in nn_model.named_modules():
        if isinstance(m, torch.nn.Conv2d) and "cv3" not in name and "dfl" not in name:   # same rule as the pruning code
            w = m.weight.detach().float()
            filt_total += w.shape[0]
            filt_zero += int((w.flatten(1).abs().sum(dim=1) == 0).sum())
    return total, nonzero, filt_total, filt_zero


def pruning_stats():
    from ultralytics import YOLO
    print("Note: the pruning masks were baked into the weights with no persistent mask, so fine-tuning can make\n"
          "zeroed weights non-zero again. Zero filters near 0% in the fine-tuned rows mean the sparsity was lost.\n")
    rows = []
    for v in ["baseline", "prune20", "prune40", "prune60", "prune20_ft15ep", "prune40_ft15ep", "prune60_ft15ep"]:
        f = COMPRESS_DIR / VARIANTS[v]
        if not f.exists():
            print("missing", f)
            continue
        total, nonzero, ft, fz = analyse_model(YOLO(str(f)).model)
        rows.append(dict(variant=v, file_MB=round(f.stat().st_size / 1e6, 1), params_M=round(total / 1e6, 2),
                         nonzero_pct=round(100 * nonzero / total, 1), conv_filters=ft, zero_filters=fz,
                         zero_filters_pct=round(100 * fz / ft, 1)))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    save_table(df, "pruning_stats")


def detector_check():
    from ultralytics import YOLO
    from collections import Counter
    w = ask("Weights file", DETECTOR_CHECK_WEIGHTS)
    conf, iou = float(ask("Confidence", 0.05)), float(ask("IoU", 0.6))
    r = YOLO(w).val(data=GMOT_YAML, split="val", conf=conf, iou=iou, imgsz=640, max_det=500, verbose=False)
    per_class = [dict(cls=int(c), name=r.names[int(c)], precision=float(p), recall=float(rec), AP50=float(a50), AP50_95=float(a))
                 for c, p, rec, a50, a in zip(r.box.ap_class_index, r.box.p, r.box.r, r.box.ap50, r.box.ap)]
    print(f"\nAll classes: P {r.box.mp:.3f}  R {r.box.mr:.3f}  mAP50 {r.box.map50:.4f}  mAP50-95 {r.box.map:.4f}")
    print(f"{'class':10s} {'P':>7s} {'R':>7s} {'AP50':>7s} {'AP50-95':>8s}")
    for d in per_class:
        print(f"{d['name']:10s} {d['precision']:7.3f} {d['recall']:7.3f} {d['AP50']:7.3f} {d['AP50_95']:8.3f}")
    cnt = Counter()
    for f in GMOT_VAL_LABELS.glob("*.txt"):
        for line in f.read_text().splitlines():
            if line.strip():
                cnt[int(line.split()[0])] += 1
    print("\nInstances per class in the validation labels (supports the 'airplane only' statement):")
    for k in sorted(cnt):
        print(f"  {k} {r.names.get(k, '?'):9s} {cnt[k]}")
    check_out_dir(OUT_DIR)
    stem = f"detector_check_{Path(w).parent.parent.name}_{Path(w).stem}_conf{conf}_iou{iou}"
    result = dict(weights=w, conf=conf, iou=iou, split="val", mAP50=float(r.box.map50), mAP50_95=float(r.box.map),
                  precision=float(r.box.mp), recall=float(r.box.mr), per_class=per_class,
                  val_label_instances={int(k): v for k, v in cnt.items()})
    p = unique_path(OUT_DIR, stem + ".json")
    p.write_text(json.dumps(result, indent=2))
    print(f"\nSaved {p.name} in {OUT_DIR} (new file; the original eval JSONs are untouched)")


def lodo_quick():
    """Quick estimate from the stored stage-2 rows only (the numbers already quoted in the draft responses)."""
    rows = []
    for name, (f, cols) in TUNING_FILES.items():
        s2 = pd.read_csv(ORIGINAL_DIR / f)
        s2 = s2[s2["stage"] == 2].copy()
        s2["key"] = s2[cols].astype(str).agg("|".join, axis=1)
        piv = s2.pivot_table(index="key", columns="dataset_name", values="HOTA (%)", aggfunc="first").dropna()
        m4 = piv.mean(axis=1)
        full_key = m4.idxmax()
        folds, same = [], 0
        for d in piv.columns:
            others = [x for x in piv.columns if x != d]
            k = piv[others].mean(axis=1).idxmax()
            same += int(k == full_key)
            folds.append((d, piv.loc[k, d], piv[d].max()))
        lodo_mean = np.mean([x[1] for x in folds])
        rows.append(dict(tracker=name, parameter_sets=len(piv), in_sample=round(m4.max(), 2),
                         leave_one_out=round(lodo_mean, 2), drop=round(m4.max() - lodo_mean, 2), folds_same_choice=f"{same}/4"))
        print(f"\n{name}: held-out dataset | HOTA of the params chosen on the other three | best possible there")
        for d, got, best in folds:
            print(f"   {d:9s} {got:6.2f}  {best:6.2f}  (regret {best - got:5.2f})")
    df = pd.DataFrame(rows)
    print("\n" + df.to_string(index=False))
    print("\nQuick estimate only: it keeps each dataset's own confidence/IoU from the stored rows. Option 1 + option 3 (held-out)"
          "\ngive the proper version, with confidence/IoU also chosen without the held-out dataset.")
    save_table(df, "leave_one_dataset_out_quick")


GUIDE = """
STEP-BY-STEP GUIDE (tracker experiments first)

 WARNING: do not use the menu of Tracker_Pipeline.py for any of this. Its option 1 writes baseline_results.csv and its
          option 2 appends to tuning_<tracker>.csv, which would overwrite or extend your ORIGINAL results.
          This tool only reads the originals and writes to its own new folder.

 WHY THE GRID IS NOT RE-RUN: accuracy metrics are deterministic, and the grid result of one dataset does not depend on
 any other dataset. So the stored grid values for the tuning datasets are exactly what a re-run would produce. What
 changes is only WHICH datasets are allowed to influence the choice. Option 2 re-runs a few random grid cells to prove it.

 STEP 1  (no GPU, minutes)
    1  Choose hyperparameters without the held-out dataset (Avenue). Prints the best combinations for each tracker.
 STEP 2  (GPU, short)
    2  Spot-check that stored grid cells reproduce (3 cells per tracker is enough). Evidence that reuse is legitimate.
 STEP 3  (GPU, the 4070 PC)  -> the tables and the new metrics
    3  baseline, all three trackers, all datasets, 1 run  -> baseline table + DetA/AssA/FP/FN/IDSW; explains DeepSORT -186% MOTA
    3  final in-sample, all three trackers, 1 run          -> tuned table (Table 9) + the extra metrics
    3  final in-sample, ByteTrack only, 3 runs             -> FPS/VRAM spread (mean +/- SD)
    3  held-out, all three trackers, Avenue (or all folds) -> the new out-of-sample table + the extra metrics
 STEP 4
    4  Summarise: first checks HOTA/MOTA/IDF1 against the originals (flag CHECK if they differ), then builds the
       held-out versus in-sample table.
 LATER
    7  Compression variants: in-sample, held-out Avenue only, or all four folds. Long (all four folds costs about as much as the original table).
    5  Annotation statistics (R3-2)      6  Pruning statistics (R1-6, R2-4, R3-5)      8  Quick estimate (already quoted)
    9  Optional, detector only: per-class metrics on the GMOT-40 VALIDATION split (R3-3). Not used by any tracker option.

HOW TO READ THE RESULTS
    - HOTA/MOTA/IDF1 of the in-sample and baseline runs must equal your originals. CHECK = stop and investigate.
    - The baseline table has no selection bias (nothing was tuned on it); it is re-run only for the extra metrics.
    - The held-out table is the out-of-sample estimate. State it as a sensitivity analysis: the grids and the choice of
      a single configuration per tracker were still designed with all datasets in view.
    - Memory about 274 MB -> Table 9's memory column (409 MB) needs replacing; about 409 MB -> the compression table's
      memory column is the suspect one (option 7). Varies between runs -> report mean +/- SD, call memory indicative.
"""

MENU = [
    ("Choose hyperparameters WITHOUT the held-out dataset (best combinations shown)   [no GPU]",
     "answers R1-2, R2-2, R3-1 | AFFECTS: nothing existing | NEW: the chosen settings (saved as json) for step 3",
     menu_select),
    ("Spot-check that stored grid results reproduce                                  [GPU, short]",
     "evidence that reusing the stored grid for the tuning datasets is legitimate | AFFECTS: nothing",
     menu_verify_grid),
    ("Run tracker benchmark: baseline / in-sample final / held-out                   [GPU, 4070 PC]",
     "answers R3-4, R3-6, R1-7, R1-8, R3-1 | AFFECTS: FPS/VRAM columns of the baseline and tuned tracker tables (accuracy must stay\n"
     "       identical) | NEW: DetA, AssA, FP, FN, ID switches; an out-of-sample (held-out) table",
     menu_remeasure),
    ("Summarise runs + compare with the originals + held-out vs in-sample table",
     "reads only your original CSVs | flags any accuracy difference | mean +/- SD | diagnostics",
     summarise),
    ("Annotation statistics from the gt.txt files                                     [no GPU]",
     "answers R3-2, R1-3, R2-5 | AFFECTS: nothing existing | NEW: a table of the evaluation sequences",
     gt_statistics),
    ("Pruning statistics (zero filters, file size)                                    [no GPU needed]",
     "answers R1-6, R2-4, R3-5 | AFFECTS: nothing existing | NEW: achieved sparsity per compression variant",
     pruning_stats),
    ("Compression variants with ByteTrack, in-sample or held-out                      [GPU, LONG]",
     "answers R3-6, R1-7, R3-1 | in-sample re-run (accuracy must match the original) or held-out: Avenue only, or all four folds\n"
              "       | AFFECTS: the compression table (all columns if re-run)",
     menu_compression),
    ("Quick leave-one-out estimate from the stored stage-2 rows                       [no GPU]",
     "the numbers already quoted in the draft responses | superseded by options 1 + 3 (held-out)",
     lodo_quick),
    ("OPTIONAL, detector only: per-class metrics on the GMOT-40 validation split",
     "answers R3-3 (COCO paragraph) | not used by any tracker option | uses detector validation data, not the tracker test clips",
     detector_check),
]


def main():
    global OUT_DIR
    print("Reviewer tools. Original result files are only read, never written.")
    name = ask("Folder name for the NEW results (created next to this file)", DEFAULT_OUT_FOLDER)
    OUT_DIR = BASE / name
    check_out_dir(OUT_DIR)
    print(f"New results go to {OUT_DIR}")
    while True:
        print("\n==== MENU ====")
        for i, (label, note, _) in enumerate(MENU, 1):
            print(f"  {i}. {label}\n       {note}")
        print("  h. Step-by-step guide (start here)\n  0. Quit")
        s = ask("Selection").lower()
        if s == "0":
            return
        if s == "h":
            print(GUIDE)
        elif s.isdigit() and 1 <= int(s) <= len(MENU):
            try:
                MENU[int(s) - 1][2]()
            except SystemExit as e:
                print(e)
            except Exception as e:           # keep the menu alive if one option fails
                print(f"\nERROR in option {s}: {type(e).__name__}: {e}")
        else:
            print("not a valid choice")


if __name__ == "__main__":
    if "--worker" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--worker", action="store_true")
        ap.add_argument("--config", choices=["final", "baseline", "lodo"], default="final")
        ap.add_argument("--trackers", nargs="+", default=["bytetrack"])
        ap.add_argument("--datasets", nargs="+", default=None)
        ap.add_argument("--weights", default=None)
        ap.add_argument("--variant", default=TRACKER_BENCH)
        ap.add_argument("--fold-config", dest="fold_config", default=None)
        ap.add_argument("--run", type=int, default=1)
        ap.add_argument("--pause", type=int, default=30)
        ap.add_argument("--out", required=True)
        worker(ap.parse_args())
    else:
        main()
