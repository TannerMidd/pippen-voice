# pippen-voice

The text-to-speech model files for **Pippen** — a fictional older British butler assistant voice built for [Pi Pocket](https://github.com/TannerMidd/pi-pocket)'s local voice assistant mode. Synthesis runs entirely on CPU with `onnxruntime-node`, with no Python, no `espeak-ng`, and no cloud calls.

The model binaries live in this repository's [releases](https://github.com/TannerMidd/pippen-voice/releases), not in git. GitHub is only a transport: Pi Pocket pins the byte size and SHA-256 of `manifest.json`, and `manifest.json` gives the exact byte size and SHA-256 of every other file. Pi Pocket refuses any file that does not match.

## Model Card

- **Persona:** Pippen — original fictional British butler voice (courteous, deep, world-weary, conversational pace).
- **Architecture:** Kyutai Pocket TTS (`english_18m_2026-10`, **18.2M active parameters**: 15.6M 1-step drifting Flow LM + 2.6M Mimi decoder) exported to dynamic-KV-cache **FP16 ONNX** (**36.32 MiB** total unpacked, zero `mimi_encoder`).
- **Base weights:** Strictly ungated [kyutai/pocket-tts-without-voice-cloning](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning) (`english_18m_2026-10`, CC-BY-4.0). No gated voice-cloning weights and no `mimi_encoder` are shipped.
- **Fine-tuning data (100% synthetic, zero real-person audio):** 1,855 verified synthetic English utterances (4.04 hours, including 359 multi-sentence passages), rebalanced to ~180 active WPM (68% multi-sentence). The seed voice was designed purely from text using [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (Apache-2.0) and rendered with [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) (Apache-2.0). **No real human voice was ever recorded, sampled, or cloned.**
- **Export parity:** Max absolute error vs PyTorch FP32 reference: `3.46e-6` (LM), `2.86e-6` (EOS), `1.55e-6` (2-chunk streaming Mimi decoder).

## Evaluation & CPU Benchmarks (`v0.1.0`)

Evaluated across a 3-passage ear-test suite (47-word assistant introduction + two ~30 s multi-sentence conversational passages) running **pure `onnxruntime-node@1.31.1`** on CPU (AMD Ryzen 9 3900X):

| Metric | Refined Teacher (GPU, 4.3 GB) | **Pippen 18.2M FP16 (`v0.1.0`, CPU)** | Zero-Shot 100M INT8 (CPU) |
| --- | ---: | ---: | ---: |
| Unpacked size | ~4,300 MB | **36.32 MiB** | 119.5 MB |
| CPU speed (1 thread) | GPU only | **6.74× RT** (`RTF 0.148`) | 2.05× RT (`RTF 0.488`) |
| CPU speed (2 threads) | GPU only | **7.96–8.23× RT** (`RTF 0.122`) | 2.17–2.40× RT (`RTF 0.417`) |
| Streaming TTFA | — | **29.6–39.8 ms** | 157 ms |
| Peak RSS | — | **335 MB** | 752 MB |
| 3-passage CadenceScore | 100.0 | **67.7** (`70.1` on 47w, `70.8` on 30s P2) | 56.2 |
| 3-passage UTMOS | 4.396 | **4.327** | 4.185 |
| 3-passage Whisper WER | 0.0000 | **0.0000** | 0.0073 |
| England accent score | 98.1% | **97.8%** | 98.3% |
| Speaker similarity (WavLM) | 0.9801 | **0.9709** | 0.9437 |
| Mean WPM (2×30s / all 3 clips) | 180.2 / 169.6 | **177.0 / 171.3** | 166.4 / 161.3 |
| 30 s drift (H2 − H1 RefSim) | −0.0077 / −0.0097 | **+0.0065 / −0.0029** | −0.0023 / −0.0271 |

## Release `v0.1.0` Files

| File | Bytes | What it is | Licence |
| --- | ---: | --- | --- |
| `text_conditioner_fp16.onnx` | 4,097,293 | SentencePiece token embedding lookup (FP16) | CC-BY-4.0 |
| `lm_main_fp16.onnx` | 25,730,048 | 8-layer 15.6M Flow LM transformer with dynamic KV cache (FP16) | CC-BY-4.0 |
| `lm_flow_fp16.onnx` | 1,733,380 | 1-step drifting flow sampler head (FP16) | CC-BY-4.0 |
| `mimi_decoder_fp16.onnx` | 6,183,643 | 2.6M Mimi streaming audio decoder, 24 kHz (FP16; no encoder) | CC-BY-4.0 |
| `bos_before_voice.f32` | 2,048 | BOS prefix embedding `[1, 1, 512]` | CC-BY-4.0 |
| `pippen_prompt_5s.f32` | 129,024 | Precomputed 5 s synthetic Pippen speaker conditioning `[1, 63, 512]` | CC-BY-4.0 |
| `vocab.json` | 68,223 | SentencePiece Unigram vocabulary (4,000 tokens) | CC-BY-4.0 |
| `token_scores.json` | 122,361 | SentencePiece Unigram log-probabilities | CC-BY-4.0 |
| `bundle.json` | 13,613 | Runtime shapes, KV/conv state manifest, and defaults | MIT |
| `manifest.json` | 1,424 | Exact byte sizes and SHA-256 digests (`scripts/manifest.mjs`) | MIT |

## Run with `onnxruntime-node`

No Python or native phonemizer is required. Install `onnxruntime-node` (`1.31.1+`) and download the `v0.1.0` release assets into `./model/`:

```bash
npm install onnxruntime-node@1.31.1
node examples/speak.mjs ./model "Good evening, sir. All systems are quiet and ready." out.wav
```

`examples/speak.mjs` loads the four FP16 ONNX graphs and precomputed Pippen prompt tensor, tokenizes with pure JavaScript, streams 24 kHz audio chunks, writes a PCM16 WAV, and logs TTFA, RTF, WPM, and peak RSS.

## Make a Release

1. Put the 9 runtime files into `dist/` (`dist/` is git-ignored).
2. Run `node scripts/manifest.mjs <version>` to write `dist/manifest.json` and print its byte size and SHA-256.
3. Publish with `gh release create v<version> dist/*`.
4. Pin the release URL and `manifest.json` byte size + SHA-256 in Pi Pocket.

## Licences

- **Repository code, scripts, examples, and documentation:** MIT ([LICENSE](LICENSE)).
- **Model weights & tokenizer in releases:** **CC-BY-4.0** (derived from Kyutai's ungated `kyutai/pocket-tts-without-voice-cloning` and `kyutai/mimi` decoder). Full attributions, modification statement, and synthetic teacher credits are in [NOTICE](NOTICE).
- **Runtime:** `onnxruntime-node` (MIT). Zero GPL/LGPL components.
