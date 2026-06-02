#!/usr/bin/env python

"""Receiver-side DeepFilterNet fine-tuning helper.

This script prepares a call-audio-oriented run directory from a pretrained
DeepFilterNet model, applies a conservative receiver recipe, and launches the
standard DeepFilterNet training loop.
"""

from __future__ import annotations

import argparse
import os
import shutil
from argparse import Namespace
from configparser import ConfigParser
from pathlib import Path
from typing import Iterable, Tuple

from df.enhance import get_model_basedir
from df.train import main as train_main


def _ensure_section(parser: ConfigParser, section: str) -> None:
    if not parser.has_section(section):
        parser.add_section(section)


def _set_options(parser: ConfigParser, section: str, options: Iterable[Tuple[str, object]]) -> None:
    _ensure_section(parser, section)
    for key, value in options:
        if isinstance(value, (list, tuple)):
            text = ",".join(str(item) for item in value)
        else:
            text = str(value)
        parser.set(section, key, text)


def _apply_receiver_recipe(config_path: Path, args: argparse.Namespace) -> None:
    parser = ConfigParser()
    parser.optionxform = str.lower
    if config_path.is_file():
        parser.read(config_path, encoding="utf-8")

    train_options = [
        ("max_epochs", args.max_epochs),
        ("batch_size", args.batch_size),
        ("batch_size_eval", args.batch_size_eval),
        ("max_sample_len_s", args.max_sample_len_s),
        ("early_stopping_patience", args.early_stopping_patience),
        ("validation_criteria", args.validation_criteria),
        ("validation_criteria_rule", args.validation_criteria_rule),
        ("num_workers", args.num_workers),
        ("num_prefetch_batches", args.num_prefetch_batches),
        ("dataloader_snrs", args.dataloader_snrs),
        ("dataloader_gains", args.dataloader_gains),
    ]
    optim_options = [
        ("lr", args.lr),
        ("lr_min", args.lr_min),
        ("lr_warmup", args.lr_warmup),
        ("warmup_epochs", args.warmup_epochs),
        ("weight_decay", args.weight_decay),
        ("optimizer", args.optimizer),
    ]
    distortion_options = [
        ("p_reverb", args.p_reverb),
        ("p_clipping", args.p_clipping),
        ("p_zeroing", args.p_zeroing),
        ("p_air_absorption", args.p_air_absorption),
        ("p_bandwidth_ext", args.p_bandwidth_ext),
        ("p_interfer_sp", args.p_interfer_sp),
    ]
    mask_loss_options = [
        ("factor", args.mask_loss_factor),
        ("mask", args.mask_loss_mask),
        ("gamma", args.mask_loss_gamma),
        ("gamma_pred", args.mask_loss_gamma_pred),
        ("f_under", args.mask_loss_under),
    ]
    spectral_loss_options = [
        ("factor_magnitude", args.spectral_loss_magnitude),
        ("factor_complex", args.spectral_loss_complex),
        ("factor_under", args.spectral_loss_under),
        ("gamma", args.spectral_loss_gamma),
    ]
    local_snr_options = [("factor", args.local_snr_factor)]
    sdr_options = [("factor", args.sdr_factor)]

    _set_options(parser, "train", train_options)
    _set_options(parser, "optim", optim_options)
    _set_options(parser, "distortion", distortion_options)
    _set_options(parser, "MaskLoss", mask_loss_options)
    _set_options(parser, "SpectralLoss", spectral_loss_options)
    _set_options(parser, "LocalSnrLoss", local_snr_options)
    _set_options(parser, "SdrLoss", sdr_options)

    with config_path.open("w", encoding="utf-8") as handle:
        parser.write(handle)


def _prepare_run_dir(base_model_dir: Path, run_dir: Path) -> Path:
    if run_dir.resolve() != base_model_dir.resolve():
        run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(base_model_dir, run_dir, dirs_exist_ok=True)
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune DeepFilterNet for receiver-side calls.")
    parser.add_argument("data_config_file", type=str, help="Dataset config file.")
    parser.add_argument("data_dir", type=str, help="Directory containing the HDF5 datasets.")
    parser.add_argument(
        "run_dir",
        type=str,
        help="Output directory for checkpoints, logs, summaries, and the fine-tuned config.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="DeepFilterNet3",
        help="Pretrained model directory or model name to resume from.",
    )
    parser.add_argument("--max-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batch-size-eval", type=int, default=0)
    parser.add_argument("--max-sample-len-s", type=float, default=6.0)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--validation-criteria", type=str, default="loss")
    parser.add_argument("--validation-criteria-rule", type=str, default="min")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-prefetch-batches", type=int, default=16)
    parser.add_argument(
        "--dataloader-snrs",
        type=str,
        default="-10,-8,-6,-4,-2,0,3,6,10,15,20",
        help="Comma-separated SNR sampling points for receiver call audio.",
    )
    parser.add_argument(
        "--dataloader-gains",
        type=str,
        default="-6,-3,0,3,6",
        help="Comma-separated gain offsets used by the dataloader.",
    )
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lr-min", type=float, default=1e-6)
    parser.add_argument("--lr-warmup", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--optimizer", type=str, default="adamw")
    parser.add_argument("--p-reverb", type=float, default=0.12)
    parser.add_argument("--p-clipping", type=float, default=0.04)
    parser.add_argument("--p-zeroing", type=float, default=0.03)
    parser.add_argument("--p-air-absorption", type=float, default=0.08)
    parser.add_argument("--p-bandwidth-ext", type=float, default=0.05)
    parser.add_argument("--p-interfer-sp", type=float, default=0.08)
    parser.add_argument("--mask-loss-factor", type=float, default=0.7)
    parser.add_argument("--mask-loss-mask", type=str, default="iam")
    parser.add_argument("--mask-loss-gamma", type=float, default=0.6)
    parser.add_argument("--mask-loss-gamma-pred", type=float, default=0.6)
    parser.add_argument("--mask-loss-under", type=float, default=1.5)
    parser.add_argument("--spectral-loss-magnitude", type=float, default=0.15)
    parser.add_argument("--spectral-loss-complex", type=float, default=0.02)
    parser.add_argument("--spectral-loss-under", type=float, default=1.0)
    parser.add_argument("--spectral-loss-gamma", type=float, default=1.0)
    parser.add_argument("--local-snr-factor", type=float, default=0.001)
    parser.add_argument("--sdr-factor", type=float, default=0.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.dataloader_snrs = [int(x) for x in args.dataloader_snrs.split(",") if x.strip()]
    args.dataloader_gains = [int(x) for x in args.dataloader_gains.split(",") if x.strip()]

    base_model_dir = Path(get_model_basedir(args.base_model)).resolve()
    run_dir = _prepare_run_dir(base_model_dir, Path(args.run_dir).resolve())
    _apply_receiver_recipe(run_dir / "config.ini", args)

    train_args = Namespace(
        data_config_file=args.data_config_file,
        data_dir=args.data_dir,
        base_dir=str(run_dir),
        host_batchsize_config=None,
        resume=True,
        log_level=None,
        debug=False,
    )
    train_main(train_args)


if __name__ == "__main__":
    main()