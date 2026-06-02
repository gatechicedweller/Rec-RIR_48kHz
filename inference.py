# @author: Pengyu Wang
# @email: wangpengyu@westlake.edu.cn
# @description: speech dereverberation and blind RIR identification.

from glob import glob
from tqdm import tqdm
import os
import torch
import numpy as np
from collections import defaultdict
import toml
from typing import Dict
from jsonargparse import ArgumentParser
import json
from trainer_inferencer.utils import initialize_module
from pathlib import Path
import torchaudio.functional as AF


def compute_dbfs(signal: torch.Tensor) -> float:
    """RMS-based dBFS (full scale = peak 1.0)."""
    rms = torch.sqrt(torch.mean(signal.float() ** 2))
    return 20.0 * torch.log10(rms + 1e-8).item()


def save_config_to_file(args, file_path):
    with open(file_path, "w") as json_file:
        json.dump(args.__dict__, json_file, indent=4)


def average_checkpoints(checkpoints):
    param_sums = defaultdict(lambda: 0)
    num_checkpoints = len(checkpoints)
    for ckpt in checkpoints:
        if "use_ema" in ckpt and ckpt["use_ema"]:
            state_dict = ckpt["model_ema"]
        else:
            state_dict = ckpt["model"]

        for key, value in state_dict.items():
            new_key = key.replace("module.", "")
            param_sums[new_key] += value.float()

    averaged_state_dict = {}
    for key, sum_value in param_sums.items():
        averaged_state_dict[key] = sum_value / num_checkpoints

    return averaged_state_dict


@torch.no_grad()
def inference(
    input_path: str,
    output_path: str,
    model: Dict,
    EM_algo: Dict,
    acoustic: Dict,
    ckpt: str,
    device: str,
    gt_path: str = None,
    manifest: str = None,
    *args,
    **kwargs
):

    fpath_input = sorted(
        glob("{}/**/*{}".format(input_path, ".flac"), recursive=True)
    ) + sorted(glob("{}/**/*{}".format(input_path, ".wav"), recursive=True))
    basename_input = [os.path.basename(i) for i in fpath_input]
    N_seq = len(basename_input)

    TF = initialize_module(acoustic["path"], acoustic["args"])
    sr = TF.sr

    mymodel = initialize_module(model["path"], model["args"])
    mymodel.to(device)

    ckpt = torch.load(ckpt, map_location=device)

    new_state_dict = {}
    for k, v in ckpt["model"].items():
        if any(x in k for x in ["ops", "params"]):
            continue
        name = k[7:] if k.startswith("module.") else k
        new_state_dict[name] = v

    mymodel.load_state_dict(new_state_dict, strict=True)
    mymodel.eval()

    pim = initialize_module(EM_algo["path"], EM_algo["args"])

    # load manifest for reconstruction-based evaluation
    manifest_lookup = {}
    reconstruction_errors = []
    if manifest is not None:
        with open(manifest) as f:
            manifest_data = json.load(f)
        manifest_lookup = {
            os.path.basename(e["reverb_file"]): e for e in manifest_data
        }

    TF = initialize_module(acoustic["path"], acoustic["args"])
    predicted_rirs = []  # (basename, peak-normalised tensor)
    for fpath_input_n in tqdm(fpath_input):
        basename_input_n = os.path.basename(fpath_input_n)
        fpath_out_rir = os.path.join(output_path, "rir", basename_input_n)

        input_wav = TF.load_wav(fpath_input_n, sr).to(device)

        rir = pim.process(input_wav, mymodel, TF, device)
        rir_normalised = rir / (rir.abs().max() + 1e-8)

        TF.save_wav(rir_normalised, fpath_out_rir, sr)
        predicted_rirs.append((basename_input_n, rir_normalised.cpu()))

        # reconstruction error against GT reverb (manifest mode)
        if basename_input_n in manifest_lookup:
            entry = manifest_lookup[basename_input_n]
            source = TF.load_wav(entry["source_path"], sr)
            source = source / (source.abs().max() + 1e-8)

            pred_reverb = AF.fftconvolve(source, rir_normalised.cpu(), mode="full")
            pred_reverb = pred_reverb[: input_wav.shape[-1]]
            pred_reverb = pred_reverb / (pred_reverb.abs().max() + 1e-8)

            gt_reverb = input_wav.cpu() / (input_wav.cpu().abs().max() + 1e-8)

            error = gt_reverb - pred_reverb
            reconstruction_errors.append(compute_dbfs(error))

    # ── evaluation against ground-truth RIRs ──────────────────────────────
    if gt_path is not None:
        gt_files = sorted(glob(os.path.join(gt_path, "*.npz")))
        if len(gt_files) == 0:
            print("[eval] No .npz files found in gt_path — skipping metrics.")
        elif len(gt_files) != len(predicted_rirs):
            print(
                f"[eval] GT file count ({len(gt_files)}) != predicted count "
                f"({len(predicted_rirs)}) — skipping metrics."
            )
        else:
            # matched by sorted order: 1750.npz → first sorted input, etc.
            dbfs_diffs = []
            for (basename, pred_rir), gt_fpath in zip(predicted_rirs, gt_files):
                gt_dict = np.load(gt_fpath)
                gt_rir = torch.tensor(gt_dict["rir"][0]).float()
                gt_rir = gt_rir / (gt_rir.abs().max() + 1e-8)

                diff = compute_dbfs(pred_rir) - compute_dbfs(gt_rir)
                dbfs_diffs.append(diff)

            diffs_tensor = torch.tensor(dbfs_diffs)
            results = {
                "n_files": len(dbfs_diffs),
                "average_dbfs_difference": round(diffs_tensor.mean().item(), 4),
                "variance_dbfs_difference": round(diffs_tensor.var().item(), 4),
            }

            results_path = os.path.join(output_path, "results.json")
            with open(results_path, "w") as f:
                json.dump(results, f, indent=4)

            print(json.dumps(results, indent=4))

    # ── reconstruction evaluation (manifest mode) ─────────────────────────
    if reconstruction_errors:
        errors_tensor = torch.tensor(reconstruction_errors)
        results = {
            "n_files": len(reconstruction_errors),
            "average_reconstruction_error_dbfs": round(errors_tensor.mean().item(), 4),
            "variance_reconstruction_error_dbfs": round(errors_tensor.var().item(), 4),
        }
        results_path = os.path.join(output_path, "reconstruction_results.json")
        with open(results_path, "w") as f:
            json.dump(results, f, indent=4)
        print(json.dumps(results, indent=4))


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    parser = ArgumentParser()
    parser.add_argument(
        "-c", "--config", required=True, type=str, help="Configuration .toml file"
    )
    parser.add_argument("--ckpt", required=True, type=str, help="checkpoint path")
    parser.add_argument(
        "-i", "--input_path", required=True, type=str, help="input path"
    )
    parser.add_argument(
        "-o", "--output_path", required=True, type=str, help="output path"
    )
    parser.add_argument("-d", "--device", required=False, type=str, default="cuda:0")
    parser.add_argument("-g", "--gt_path", required=False, type=str, default=None,
                        help="Directory of ground-truth RIR .npz files for evaluation")
    parser.add_argument("-m", "--manifest", required=False, type=str, default=None,
                        help="manifest.json from generate_eval.py for reconstruction-based evaluation")

    args = parser.parse_args()

    config_path = Path(args.config).expanduser().absolute()
    os.makedirs(args.output_path, exist_ok=True)
    config = toml.load(config_path.as_posix())
    with open(os.path.join(args.output_path, "config.toml"), "w") as f:
        toml.dump(config, f)

    save_config_to_file(args, os.path.join(args.output_path, "config.json"))

    inference(**args, **config)

    """
    usage:
    python enhance_rir_avg.py -c [config filepath] --ckpt [checkpoint filepath list] -i [reverberant speech dirpath] -o [output dirpath] -d [device ID]
    """
