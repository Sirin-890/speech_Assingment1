"""
run_q1.py
=========
Runs ALL Q1 scripts on every audio file in a directory using subprocess.
Supports WAV, FLAC, MP3, OGG.

Usage:
    python run_q1.py --audio_dir path/to/audios/ --out_dir results/

Outputs:
    results/<audio_name>/
        mfcc_plot.png
        leakage_snr_plot.png
        voiced_unvoiced_plot.png
        phonetic_mapping_results.json
        rmse_row.csv
        <script>_log.txt
    results/rmse_table.csv      ← RMSE for every file (for the report)
    results/summary.csv         ← pass/fail per script x file
"""

import os, sys, csv, json, shutil, subprocess, argparse
from pathlib import Path


Q1_DIR = Path(__file__).parent

SCRIPTS = {
    "mfcc":     Q1_DIR / "mfcc_manual.py",
    "leakage":  Q1_DIR / "leakage_snr.py",
    "voiced":   Q1_DIR / "voiced_unvoiced.py",
    "phonetic": Q1_DIR / "phonetic_mapping.py",
}

SCRIPT_OUTPUTS = {
    "mfcc":     ["mfcc_plot.png"],
    "leakage":  ["leakage_snr_plot.png"],
    "voiced":   ["voiced_unvoiced_plot.png"],
    "phonetic": ["phonetic_mapping_results.json", "rmse_row.csv"],
}

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".opus"}


# ─────────────────────────────────────────────
# PRE-DOWNLOAD WAV2VEC2 (once, before the loop)
# ─────────────────────────────────────────────
def predownload_wav2vec2():
    """
    Downloads Wav2Vec2 weights once so phonetic_mapping.py
    doesn't stall per-file on the first download.
    """
    print("[setup] Pre-downloading Wav2Vec2 model (runs once) …")
    code = (
        "from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC; "
        "Wav2Vec2Processor.from_pretrained('facebook/wav2vec2-base-960h'); "
        "Wav2Vec2ForCTC.from_pretrained('facebook/wav2vec2-base-960h'); "
        "print('[setup] Wav2Vec2 ready.')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=False,   # show download progress live
        text=True,
    )
    if result.returncode != 0:
        print("[setup] WARNING: Wav2Vec2 pre-download failed. "
              "Phonetic mapping may be slow or fail.")


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def find_audio_files(audio_dir: Path) -> list:
    return sorted([p for p in audio_dir.iterdir()
                   if p.suffix.lower() in AUDIO_EXTENSIONS])


def run_script(script_path: Path, audio_path: Path, run_dir: Path):
    cmd = [sys.executable, str(script_path), str(audio_path.resolve())]
    print(f"      $ python {script_path.name} {audio_path.name}")
    result = subprocess.run(cmd, cwd=str(run_dir),
                            capture_output=True, text=True)
    log = result.stdout
    if result.stderr:
        log += "\n--- stderr ---\n" + result.stderr
    if result.returncode != 0:
        print(f"      [FAILED]  exit={result.returncode}")
        print(f"      {result.stderr.strip()[:400]}")
    return result.returncode == 0, log


def collect_outputs(key: str, run_dir: Path, dest_dir: Path) -> bool:
    all_ok = True
    for fname in SCRIPT_OUTPUTS[key]:
        src = run_dir / fname
        if src.exists():
            shutil.move(str(src), str(dest_dir / fname))
            print(f"      [saved]   {dest_dir.name}/{fname}")
        else:
            print(f"      [missing] {fname}")
            all_ok = False
    return all_ok


def read_rmse_row(dest_dir: Path) -> dict:
    p = dest_dir / "rmse_row.csv"
    if not p.exists():
        return None
    with open(p) as f:
        for row in csv.DictReader(f):
            return row
    return None


def build_rmse_table(out_root: Path, rows: list) -> Path:
    path   = out_root / "rmse_table.csv"
    fields = ["audio_name", "transcript",
              "num_manual_segs", "num_model_segs", "rmse_seconds"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})
    return path


def print_rmse_table(rows: list):
    print(f"\n{'─'*72}")
    print(f"  {'Audio':<25} {'Manual':>8} {'Model':>7} {'RMSE (s)':>10}")
    print(f"{'─'*72}")
    for r in rows:
        name = r.get("audio_name", "?")[:24]
        ms   = r.get("num_manual_segs", "?")
        ws   = r.get("num_model_segs",  "?")
        rmse = r.get("rmse_seconds", "?")
        try:    rmse = f"{float(rmse):.4f}"
        except: pass
        print(f"  {name:<25} {ms:>8} {ws:>7} {rmse:>10}")
    print(f"{'─'*72}\n")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio_dir", required=True,
                        help="Directory with audio files (.wav/.flac/.mp3)")
    parser.add_argument("--out_dir", default="results",
                        help="Output root directory (default: results/)")
    args = parser.parse_args()

    audio_dir = Path(args.audio_dir).resolve()
    out_root  = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    audio_files = find_audio_files(audio_dir)
    if not audio_files:
        print(f"[!] No audio files found in {audio_dir}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  {len(audio_files)} file(s) found in {audio_dir}")
    print(f"  Output → {out_root}")
    print(f"{'='*60}\n")

    # ── download model once up front ──────────────────────────────────────
    predownload_wav2vec2()
    print()

    summary_rows = []
    rmse_rows    = []

    for audio_path in audio_files:
        name     = audio_path.stem
        dest_dir = out_root / name
        dest_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir  = out_root / "_tmp"
        tmp_dir.mkdir(exist_ok=True)

        print(f"┌── {name}  ({audio_path.suffix})")

        for key, script in SCRIPTS.items():
            print(f"│  [{key}]")

            if not script.exists():
                print(f"│    script missing: {script}")
                summary_rows.append({"audio": name, "script": key,
                                      "status": "script_missing"})
                continue

            ok, log = run_script(script, audio_path, tmp_dir)
            (dest_dir / f"{key}_log.txt").write_text(log)

            if ok:
                found  = collect_outputs(key, tmp_dir, dest_dir)
                status = "ok" if found else "ok_no_output"
            else:
                status = "failed"

            summary_rows.append({"audio": name, "script": key, "status": status})

        # collect RMSE row
        row = read_rmse_row(dest_dir)
        rmse_rows.append(row if row else {
            "audio_name": name, "transcript": "",
            "num_manual_segs": "", "num_model_segs": "", "rmse_seconds": "FAILED"
        })

        print(f"└── done\n")

    # cleanup
    if (out_root / "_tmp").exists():
        shutil.rmtree(out_root / "_tmp")

    # write summary.csv
    summary_path = out_root / "summary.csv"
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["audio", "script", "status"])
        w.writeheader(); w.writerows(summary_rows)

    # write rmse_table.csv
    table_path = build_rmse_table(out_root, rmse_rows)

    print(f"\n{'='*60}")
    print(f"  summary.csv    → {summary_path}")
    print(f"  rmse_table.csv → {table_path}")
    print(f"{'='*60}")
    print_rmse_table(rmse_rows)

    # per-script status grid
    by_audio = {}
    for r in summary_rows:
        by_audio.setdefault(r["audio"], {})[r["script"]] = r["status"]
    print(f"{'Audio':<28} {'mfcc':<8} {'leakage':<10} {'voiced':<10} {'phonetic'}")
    print("─" * 65)
    for audio, sc in by_audio.items():
        print(f"{audio:<28} "
              f"{sc.get('mfcc','?'):<8} "
              f"{sc.get('leakage','?'):<10} "
              f"{sc.get('voiced','?'):<10} "
              f"{sc.get('phonetic','?')}")


if __name__ == "__main__":
    main()