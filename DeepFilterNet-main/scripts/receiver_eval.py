#!/usr/bin/env python

"""Objective evaluation and listening harness generation for receiver tuning."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from pathlib import Path
from typing import List, Sequence, Tuple

from loguru import logger

from df.enhance import init_df, save_audio
from df.evaluation_utils import evaluation_loop
from df.model import ModelParams


def _find_audio_pairs(dataset_dir: Path) -> Tuple[List[str], List[str]]:
    candidate_pairs = [
        (dataset_dir / "clean", dataset_dir / "noisy"),
        (dataset_dir / "clean_testset_wav", dataset_dir / "noisy_testset_wav"),
    ]
    for clean_dir, noisy_dir in candidate_pairs:
        if clean_dir.is_dir() and noisy_dir.is_dir():
            clean_files = sorted(str(path) for path in clean_dir.glob("*.wav"))
            noisy_files = sorted(str(path) for path in noisy_dir.glob("*.wav"))
            if len(clean_files) == len(noisy_files) and len(clean_files) > 0:
                return clean_files, noisy_files
    raise FileNotFoundError(
        "Expected either clean/noisy or clean_testset_wav/noisy_testset_wav under the dataset directory."
    )


def _load_manifest(manifest_path: Path) -> Tuple[List[str], List[str]]:
    clean_files: List[str] = []
    noisy_files: List[str] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if "clean" not in reader.fieldnames or "noisy" not in reader.fieldnames:
            raise ValueError("Manifest must contain clean and noisy columns.")
        for row in reader:
            clean_files.append(row["clean"])
            noisy_files.append(row["noisy"])
    if len(clean_files) == 0:
        raise ValueError("Manifest is empty.")
    return clean_files, noisy_files


def _write_manifest(path: Path, records: Sequence[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(list(records), handle, indent=2)


def _write_listening_html(path: Path, title: str) -> None:
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <style>
    :root {{ color-scheme: light; --bg: #f6f1e8; --card: #fffaf1; --text: #141414; --muted: #5d5347; --accent: #14524d; --border: #ddcfbd; }}
    body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: linear-gradient(135deg, #efe4d4 0%, #f8f4ed 40%, #eef3f1 100%); color: var(--text); }}
    header {{ padding: 32px 20px 12px; max-width: 1120px; margin: 0 auto; }}
    h1 {{ margin: 0 0 8px; font-size: clamp(28px, 4vw, 44px); letter-spacing: -0.04em; }}
    p {{ margin: 0; color: var(--muted); max-width: 72ch; }}
    main {{ max-width: 1120px; margin: 0 auto; padding: 12px 20px 40px; display: grid; gap: 16px; }}
    .sample {{ background: rgba(255,255,255,0.72); border: 1px solid var(--border); border-radius: 18px; padding: 16px; box-shadow: 0 12px 35px rgba(32, 22, 10, 0.08); backdrop-filter: blur(8px); }}
    .meta {{ display: flex; flex-wrap: wrap; gap: 8px 14px; margin-bottom: 12px; color: var(--muted); font-size: 13px; }}
    .pill {{ padding: 4px 8px; background: var(--card); border-radius: 999px; border: 1px solid var(--border); }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
    .slot {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 12px; }}
    audio {{ width: 100%; margin-top: 8px; }}
    .row {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }}
    button {{ border: 0; background: var(--accent); color: white; padding: 8px 12px; border-radius: 10px; cursor: pointer; }}
    button.secondary {{ background: #d9d3ca; color: var(--text); }}
    .rating {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; align-items: center; }}
    select, input[type="text"] {{ border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px; background: white; }}
    .note {{ width: min(100%, 360px); }}
  </style>
</head>
<body>
  <header>
    <h1>{title}</h1>
    <p>Compare noisy, enhanced, and optional clean reference clips. Keep the enhanced path dry in the model and judge timbre, intelligibility, and any reverb only as a post-denoise decision.</p>
  </header>
  <main id="samples"></main>
  <script>
    fetch('listening_manifest.json')
      .then((response) => response.json())
      .then((samples) => {{
        const root = document.getElementById('samples');
        root.innerHTML = samples.map((sample) => `
          <section class="sample">
            <div class="meta">
              <span class="pill">${{sample.id}}</span>
              <span class="pill">SNR: ${{sample.snr_label ?? 'n/a'}}</span>
              <span class="pill">${{sample.note ?? ''}}</span>
            </div>
            <div class="grid">
              <div class="slot">
                <strong>Noisy</strong>
                <audio controls preload="none" src="${{sample.noisy}}"></audio>
              </div>
              <div class="slot">
                <strong>Enhanced</strong>
                <audio controls preload="none" src="${{sample.enhanced}}"></audio>
              </div>
              <div class="slot">
                <strong>Clean reference</strong>
                <audio controls preload="none" src="${{sample.clean}}"></audio>
              </div>
            </div>
            <div class="rating">
              <label>Preference</label>
              <select>
                <option>Enhanced wins</option>
                <option>Noisy wins</option>
                <option>Mixed / tie</option>
              </select>
              <input class="note" type="text" placeholder="Short note: timbre, artifacts, reverb, clipping" />
            </div>
            <div class="row">
              <button onclick="this.parentElement.parentElement.querySelectorAll('audio').forEach((a) => a.play())">Play all</button>
              <button class="secondary" onclick="this.parentElement.parentElement.querySelectorAll('audio').forEach((a) => a.pause())">Pause</button>
            </div>
          </section>
        `).join('');
      }});
  </script>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def _build_listening_records(
  clean_files: Sequence[str],
  noisy_files: Sequence[str],
  output_dir: Path,
  suffix: str,
  max_samples: int,
) -> List[dict]:
  clean_dir = output_dir / "clean"
  noisy_dir = output_dir / "noisy"
  enhanced_dir = output_dir / "enhanced"
  clean_dir.mkdir(parents=True, exist_ok=True)
  noisy_dir.mkdir(parents=True, exist_ok=True)
  enhanced_dir.mkdir(parents=True, exist_ok=True)
  records = []
  for index, (clean_file, noisy_file) in enumerate(zip(clean_files, noisy_files)):
    if index >= max_samples:
      break
    clean_path = Path(clean_file)
    noisy_path = Path(noisy_file)
    clean_copy = clean_dir / clean_path.name
    noisy_copy = noisy_dir / noisy_path.name
    enhanced_path = enhanced_dir / f"{clean_path.stem}{suffix}.wav"
    shutil.copy2(clean_path, clean_copy)
    shutil.copy2(noisy_path, noisy_copy)
    records.append(
      {
        "id": f"sample-{index + 1:03d}",
        "snr_label": "receiver-call",
        "clean": f"clean/{clean_copy.name}",
        "noisy": f"noisy/{noisy_copy.name}",
        "enhanced": f"enhanced/{enhanced_path.name}",
        "note": "Receiver-side A/B listening",
      }
    )
  return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate receiver-tuned DeepFilterNet models.")
    parser.add_argument("model_base_dir", type=str, help="Fine-tuned or pretrained model directory.")
    parser.add_argument(
        "dataset_path",
        type=str,
        help="Dataset root or a CSV manifest with clean and noisy columns.",
    )
    parser.add_argument("--output-dir", type=str, default="receiver_eval_out")
    parser.add_argument("--epoch", type=str, default="best")
    parser.add_argument("--pf", action="store_true", help="Enable the post-filter.")
    parser.add_argument("--log-level", type=str, default="info")
    parser.add_argument("--metric-workers", type=int, default=4)
    parser.add_argument("--max-listen-samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    random.seed(args.seed)

    dataset_path = Path(args.dataset_path)
    if dataset_path.is_file():
        clean_files, noisy_files = _load_manifest(dataset_path)
    else:
        clean_files, noisy_files = _find_audio_pairs(dataset_path)

    model, df_state, suffix, _ = init_df(
        args.model_base_dir,
        post_filter=args.pf,
        log_level=args.log_level,
        log_file="receiver-eval.log",
        config_allow_defaults=True,
        epoch=args.epoch,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    enhanced_output_dir = output_dir / "enhanced"
    enhanced_output_dir.mkdir(parents=True, exist_ok=True)

    def save_audio_callback(clean_file: str, enhanced):
        noisy_name = Path(clean_file).name
        save_audio(
            noisy_name,
            enhanced,
            ModelParams().sr,
            output_dir=str(enhanced_output_dir),
            suffix=suffix,
        )

    metrics = evaluation_loop(
        df_state,
        model,
        clean_files,
        noisy_files,
        metrics=["stoi", "composite", "sisdr"],
        save_audio_callback=save_audio_callback,
        n_workers=args.metric_workers,
        csv_path_enh=str(output_dir / "metrics_enhanced.csv"),
        csv_path_noisy=str(output_dir / "metrics_noisy.csv"),
    )
    logger.info(f"Receiver evaluation metrics: {metrics}")

    records = _build_listening_records(
      clean_files,
      noisy_files,
      output_dir,
      suffix,
      args.max_listen_samples,
    )
    _write_manifest(output_dir / "listening_manifest.json", records)
    _write_listening_html(output_dir / "index.html", "DeepFilterNet receiver listening harness")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()