# SpeechAudit 0.2.0

Inspect speech datasets before training. Choose the browser edition for a quick file check and the local research edition for protocols, configurable measurements, and deeper comparisons. Neither edition modifies the source audio.

## Run the full edition

Clone the repository on Ubuntu and start the app.

```bash
git clone https://github.com/kaleemkashif/SpeechAudit.git
cd SpeechAudit
bash launch.sh
```

If you downloaded a ZIP, extract it first. In the directory that contains launch.sh, run on Ubuntu or macOS with Python 3.10 or newer (tested with 3.12).

```bash
bash launch.sh
```

The first launch needs internet access to install the Python packages in .venv. If Ubuntu says venv is missing, install python3-venv first. Open http://127.0.0.1:8765 if the browser does not open. Stop the service with Ctrl+C. To select another port, use `SPEECHAUDIT_PORT=8768 bash launch.sh`. To disable automatic browser opening, set NO_BROWSER=1.

On Windows, run these commands in PowerShell from the extracted folder.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[web]"
.\.venv\Scripts\python.exe -m speechaudit.web
```

1. Try **Explore synthetic demo** to see example warnings and plots.
2. Select **New audit**. Use **Browse** for each split or paste its local folder or manifest path. Choose **Protocol** after selecting an audio folder to attach an ASVspoof metadata file. Use **Add split** for more comparisons. A single split supports audio checks, while leakage checks need comparable splits.
3. Select a profile, verify overlap assumptions, and choose the edge estimator. A file limit of 0 requests every recording. A nonzero limit uses a seeded subset per split. Headers and metadata are still checked across all entries.
4. Run the audit. Expand individual findings, change the chart view, search the recording explorer and listen to up to 30 seconds of decoded audio. Shared text and speaker flags mark overlaps even if the study design allows them.
5. Download CSV for per-file findings, JSON for settings and results, HTML or TXT for a summary, or use Print / Save PDF. Download before starting another analysis or stopping the server. Temporary reports are replaced on the next run and cleared on normal shutdown. Exported paths and transcripts may be private.

The app is for a single trusted user on their own machine. It reads local paths with your user account's permissions. Keep it on loopback. Do not expose this Python service as a public server. Only use trusted local inputs. No audio is sent to a remote analysis service. The optional CLI embedding model is downloaded separately.

## Optional Silero model

Stop the app, run `bash enable_vad.sh`, then run `bash launch.sh`. On Windows, install onnxruntime and then run `.\.venv\Scripts\python.exe -m pip install --no-deps silero-vad==6.3`. The script uses ONNX weights only. The Python package's torch wrapper is unused. For a full installation including the upstream wrapper, use `python -m pip install -e ".[vad]"` within the environment.

Energy mode estimates activity using 25 ms frames, 10 ms hops, and a noise-aware threshold. Silero uses the bundled ONNX model with a SpeechAudit decision rule. It uses 32 ms frames at probability 0.5, with 8 kHz input kept at 8 kHz and other inputs converted to 16 kHz for inference as needed. No minimum speech segment or padding is imposed. Combined mode uses Silero for primary results and adds an energy comparison. Neither method can establish a recording's preprocessing history. No detected speech may reflect model error, quiet speech, or non-speech. Review the waveform or listen before excluding a file.

## Inputs

- Audio directories are recursive. Supported decoding depends on libsndfile. WAV and FLAC are recommended. Sidecar .txt, .trn and .lab files supply the first transcript line. A speaker level of 0 uses the first directory under the split, -2 the immediate parent. Leave it empty for flat folders. A regex can also extract the speaker ID.
- CSV, TSV, JSON array or JSONL manifests accept path, speaker, text, label. Relative paths resolve against the manifest directory. Use consistent labels. Kaldi directories accept wav.scp with file paths and optional utt2spk and text. Commands are skipped.
- ASVspoof-style whitespace protocols expect speaker ID then utterance ID matching the audio stem, followed by metadata containing bonafide or spoof. Genuine and fake are mapped to bonafide and spoof for these protocols. Confirm column conventions for custom releases. Missing and unreferenced files, malformed rows and unknown labels appear in the file list. Repeated IDs use the first row and flag later rows. Ambiguous audio stems stop the audit. Orphan scanning applies to the selected protocol folder only.

Example manifest

```csv
path,speaker,text,label
audio/u001.wav,spk01,hello,bonafide
audio/u002.wav,spk02,hello,spoof
```

## Reproducible CLI

After installation, activate the environment with `source .venv/bin/activate`.

```bash
speechaudit sr data/train data/eval
speechaudit trim data/train data/eval
speechaudit check --train data/train --dev data/dev --eval data/eval --speaker-level 0 --out results
speechaudit check --train "data/train/flac::data/train_protocol.txt" --eval "data/eval/flac::data/trial_metadata.txt" --profile "Replay detection" --method energy --workers 4 --out replay_report
speechaudit check --help
```

Use --strict for exit code 1 on FAIL. ERROR produces code 2. --split name=path adds arbitrary splits. Optional --embeddings requires the embeddings extra and SpeechBrain model access. It is experimental and was not validated in this release. Confirm voice identity and thresholds independently.

## How to interpret findings

- ERROR means an input could not be adequately analyzed. SKIP means a check lacked the required data. NOTE is informational. WARN and FAIL are review priorities. A PASS only describes the implemented test and its measured scope.
- Exact identity uses a SHA-256 digest of decoded float64 samples with sampling rate and channel layout. A second SHA-256 identifies byte-identical containers. All-zero recordings are excluded from exact grouping. Identical sample streams with different rates or layouts are reported separately. Exact groups carrying different labels are flagged. Search for the same sha_pcm in CSV to see all members.
- Fingerprint matches are candidates. The search compares time offsets and bit errors, suppresses frequent fingerprint buckets and requires a minimum duration. A shorter aligned overlap can indicate a partial copy. Inspect the reported overlap and audio. A clean result does not prove uniqueness. The default one-million-frame budget is allocated in seeded round-robin order across splits. Over-budget files retain exact checks. Increase --fp-budget if memory permits. The default per-recording cap is 16 million decoded samples including channels. Increase --max-samples deliberately for longer files. Memory also scales with metadata and match count.
- Silence AUC compares bonafide against other labels, or the most frequent label against the rest, with at least ten valid examples per side. Tables fold the ranking direction using max(AUC,1−AUC). The ROC uses longer combined edge time as the positive direction, so its raw area can be below 0.5. The reported association does not demonstrate model reliance. Use held-out evaluation and controlled ablations.
- Clipping counts absolute samples at or above 0.999. DC is the largest absolute per-channel mean. Spectral roll-off is a sampled estimate at 99% energy after subtracting window means. It is not a physical channel bandwidth measurement. Multichannel activity analysis uses a mono mean, which can cancel opposite-phase channels.
- Profile presets only adjust overlap interpretation. Speaker identification and TTS permit shared speakers by default. Verification, replay and deepfake profiles permit shared text. Override these policies to match your protocol. Standard rules flag train-speaker overlap and mark excessive train/eval transcript overlap as failure. Other comparisons are warnings. Thresholds are operational choices, not universal scientific standards.

## Tests and scope

Run `python -m pip install -e ".[test,web]"` and `python -m pytest -q`. Optional ONNX tests skip if its dependencies are absent. The release run passed 26 tests including 8, 16 and 44.1 kHz silent inputs for the neural path. Chromium tests covered the demo, a local WAV audit, audio playback, cancellation, downloads, static WAV/FLAC and binary duplicate detection. Layouts were checked at 320, 390 and 1440 CSS pixels. Other browsers and operating systems need separate testing.

The included Linux benchmark uses temporary 250 ms synthetic mono 8 kHz WAV files, one worker and no near fingerprinting. During development 1,000 / 10,000 / 100,000 files took about 0.8 / 8.3 / 80.6 seconds for analysis, excluding creation, web rendering and export. These figures do not predict real-corpus throughput. Run `python benchmark.py` to repeat on your own hardware. Real ASVspoof, RAIS, and other corpus accuracy have not been established. Review false positives and misses before scientific use.

## Public website

The complete distribution includes a separate public directory. Only the contents of that directory belong on static hosting. It includes index.html and SpeechAudit-local.zip. The downloadable local-only archive intentionally omits the website build files. See WEBSITE.md in the complete distribution.
