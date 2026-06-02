# Receiver-Side DeepFilterNet Pipeline

This repository already has the right core shape for browser deployment:

- `df/train.py` trains the enhancement model.
- `df/scripts/export.py` exports the trained model to `enc.onnx`, `erb_dec.onnx`, and `df_dec.onnx` and packs them into a tar.gz bundle.
- `libDF/src/wasm.rs` loads that tar.gz model bundle directly in the WASM path.

The missing piece for a browser WebRTC receiver is a call-audio-specific recipe. The goal is not to make the model do everything. Keep denoising and speech enhancement in DeepFilterNet, keep spatial panning in JavaScript, and add any room/space feel as an optional post-denoise effect in the client.

## Best fine-tuning approach

Use the latest pretrained model as the starting checkpoint and fine-tune only on real call-like mixtures:

1. Build a fresh run directory from the pretrained model directory.
2. Resume from the copied checkpoints instead of initializing from scratch.
3. Train on short speech segments that resemble WebRTC room audio: remote speaker speech, room background noise, keyboard noise, HVAC noise, fan noise, and occasional packet-loss or clipping artifacts.
4. Bias the loss toward speech intelligibility and timbre preservation rather than aggressive suppression.
5. Keep reverberation in the training set, but lightly: the model should stay mostly dry and preserve voice character. If you want a slight room feel at runtime, add it in the browser after denoising when the noise floor is high.

The practical tuning priorities are:

- suppress noise before anything else;
- avoid clipping or pumping;
- preserve voice timbre and consonant clarity;
- stay low-latency enough for live calling;
- keep the model export path browser-friendly.

## Data requirements

For receiver-side call enhancement, the training set should contain:

- clean speech from multiple speakers and microphones;
- matched or realistic far-end room noise;
- mixed call audio at SNRs from roughly -10 dB to 20 dB;
- room impulse responses for a small amount of reverberation augmentation;
- optional codec or transport damage such as light clipping, dropouts, or bandwidth narrowing.

Recommended preprocessing:

- resample everything to 48 kHz;
- convert to mono for the enhancement model;
- segment into 4 to 8 second chunks;
- exclude leading and trailing silence where possible;
- keep a validation set that matches the expected room/call distribution;
- avoid overusing very clean speech, because the model needs to stay robust under noisy receiver conditions.

## Training recipe

The receiver-oriented wrapper in `scripts/receiver_finetune.py` applies a conservative preset:

- smaller learning rate for fine-tuning;
- stronger preference for low-SNR mixtures;
- light reverberation augmentation;
- modest clipping, bandwidth, and dropout distortions;
- a combined mask + spectral + local-SNR loss balance that preserves intelligibility and timbre.

The wrapper still uses the standard `df/train.py` loop, so all existing checkpointing, early stopping, and logging stay intact.

## Export path to ONNX

After fine-tuning, export with the existing script:

- `df/scripts/export.py` creates the ONNX submodels;
- it also writes `config.ini` and `version.txt` into the tar.gz bundle;
- the WASM path can then load the bundle as-is.

This is already aligned with the browser runtime. No heavy backend inference server is needed.

## Quantization and size reduction advice

For browser use, keep the model small and predictable:

- prefer the smallest checkpoint family that still meets quality targets;
- do not add extra spatial or source-separation heads to the model;
- keep the output bundle as the three ONNX subgraphs only;
- strip training-only files from the packaged artifact;
- if you need additional size reduction, test post-training quantization on the exported ONNX graphs, but only after confirming the browser runtime still behaves correctly.

For live calling, the main runtime risks from quantization are timbre shift and artifacts on fricatives. If the model starts sounding metallic, back off quantization before changing the architecture.

## Minimal evaluation workflow

The new `scripts/receiver_eval.py` script does two things:

- computes STOI, composite, and SI-SDR on clean/noisy/enhanced pairs;
- writes a tiny browser listening harness with noisy, enhanced, and clean A/B/C players.

That gives you one objective check and one subjective check without introducing a heavy test stack.

## Receiver runtime integration

The runtime should be split in two stages:

1. Decode and denoise in the worklet/WASM pipeline.
2. Apply spatial panning and any optional room effect in JavaScript after denoising.

Keep the model side simple:

- feed mono receiver audio frames into the WASM DeepFilterNet instance;
- run denoising on the receiver stream only;
- return the enhanced mono signal to JS;
- apply speaker panning in JS after the model output;
- optionally add a subtle reverb only when the noise floor is high and the client wants a more natural room feel.

Suggested runtime flow:

1. Fetch the tar.gz model bundle from the project’s public model path.
2. Load the bundle into the WASM DeepFilterNet instance.
3. Process fixed-size frames in the AudioWorklet.
4. Measure noise floor or local SNR in JS and enable a light reverb only when needed.
5. Pan each speaker channel in JS after denoising.
6. Keep the receiver output gain-limited to avoid clipping.

## Commands

Train:

```bash
python scripts/receiver_finetune.py <data_config.json> <hdf5_data_dir> <run_dir> --base-model DeepFilterNet3
```

Export:

```bash
python DeepFilterNet/df/scripts/export.py <run_dir> <export_dir>
```

Test:

```bash
python scripts/receiver_eval.py <run_dir> <dataset_dir> --output-dir receiver_eval_out
```

The evaluation output includes a browser-ready `index.html` and `listening_manifest.json` in the output directory.