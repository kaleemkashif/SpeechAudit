# SpeechAudit

**Find problems in speech datasets before training a model or reporting evaluation results.** SpeechAudit checks recording quality, compares training and evaluation splits, and flags information that could make a task easier than intended. It produces a report and leaves the original recordings unchanged.

For example, suppose most bona fide recordings begin with a second of silence while replay recordings start immediately. A detector might use that difference to predict the label. SpeechAudit measures the silence, compares it across classes, and shows which recordings to inspect.

[Quick start](#quick-start) · [Try a sample audit](#try-a-sample-audit) · [Inputs](#inputs) · [ASVspoof example](#asvspoof-example) · [Reading results](#how-to-interpret-findings) · [Website](WEBSITE.md)

## When to use SpeechAudit

| Research task | Question to investigate | What to review |
| --- | --- | --- |
| Replay and deepfake detection | Could a model distinguish classes by silence or recording conditions? | Edge-silence AUC, class counts, duration and sampling rates |
| Automatic speech recognition | Are test sentences or recordings already in training? | Normalized transcript overlap, exact copies and near matches |
| Speaker verification and identification | Does speaker overlap match the evaluation protocol? | Shared speaker IDs, recording counts and duplicate audio |
| Speech emotion recognition | Are speaker identities or class frequencies uneven across splits? | Speaker overlap and label distributions |
| Text-to-speech | Does a held-out set reuse training audio or prompts? | Duplicate groups, shared text and speaker policy |
| Cross-corpus evaluation | Were datasets prepared in comparable ways? | Edge silence, sample rates, channels, duration and spectral roll-off |

SpeechAudit does not train a detector, classify recordings as genuine or fake, or calculate model EER. It helps you decide whether a dataset supports the comparison you want to make.

## Choose an edition

| Capability | Browser quick scan | Local research edition |
| --- | --- | --- |
| Start | Open `public/index.html` from a downloaded copy | Run `bash launch.sh` |
| Inputs | WAV and FLAC files or folders, subject to browser support | Audio folders, manifests, Kaldi directories and ASVspoof-style protocols |
| Quality checks | Sampling rate, duration, clipping, DC offset and edge energy | Configurable checks, signal statistics and optional Silero VAD |
| Duplicate detection | Byte-identical files | File bytes, decoded samples, format differences and near matches |
| Metadata analysis | No protocol analysis | Speaker IDs, transcripts, class balance and label conflicts |
| Best for | A quick inspection without installing Python | Reproducible research and multi-split audits |

Both editions process recordings locally. The browser scan accepts files up to 64 MiB each at 8–96 kHz. Its edge estimator uses 10 ms blocks relative to the loudest block. Use the same edition and settings when comparing runs.

## Quick start

```bash
git clone https://github.com/kaleemkashif/SpeechAudit.git
cd SpeechAudit
bash launch.sh
```

Use Python 3.10 or newer on Ubuntu or macOS. Python 3.12 was tested. If you downloaded a ZIP, extract it, open the folder containing `launch.sh`, and run only the last command.

The first launch needs internet access to install the Python packages in .venv. If Ubuntu says venv is missing, install python3-venv first. Open http://127.0.0.1:8765 if the browser does not open. Stop the service with Ctrl+C. To select another port, use `SPEECHAUDIT_PORT=8768 bash launch.sh`. To disable automatic browser opening, set NO_BROWSER=1.

On Windows, run these commands in PowerShell from the extracted folder.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[web]"
.\.venv\Scripts\python.exe -m speechaudit.web
```

## Run your first audit

1. Try **Explore synthetic demo** to see example warnings and plots.
2. Select **New audit**. Use **Browse** for each split or paste its local folder or manifest path. Choose **Protocol** after selecting an audio folder to attach an ASVspoof metadata file. Use **Add split** for more comparisons. A single split supports audio checks, while leakage checks need comparable splits.
3. Select a profile, verify overlap assumptions, and choose the edge estimator. A file limit of 0 requests every recording. A nonzero limit uses a seeded subset per split. Headers and metadata are still checked across all entries.
4. Run the audit. Expand individual findings, change the chart view, search the recording explorer and listen to up to 30 seconds of decoded audio. Shared text and speaker flags mark overlaps even if the study design allows them.
5. Download CSV for per-file findings, JSON for settings and results, HTML or TXT for a summary, or use Print / Save PDF. Download before starting another analysis or stopping the server. Temporary reports are replaced on the next run and cleared on normal shutdown. Exported paths and transcripts may be private.

The app is for a single trusted user on their own machine. It reads local paths with your user account's permissions. Keep it on loopback. Do not expose this Python service as a public server. Only use trusted local inputs. No audio is sent to a remote analysis service. The optional CLI embedding model is downloaded separately.

## How the local engine works

1. **Index the inputs.** Match metadata to recordings and read file headers. A split is one group of recordings, such as training, development or evaluation.
2. **Measure each selected recording.** Decode the audio, check its duration and levels, estimate activity at both ends and compute hashes. Optional fingerprints support approximate matching.
3. **Compare splits and classes.** Look for reused recordings, shared speaker IDs and repeated sentences. Where labels are available, estimate how well silence alone ranks one class against the others.
4. **Report evidence.** Review coverage, per-split tables and individual flagged files. A researcher decides whether a finding violates the study design.

## Try a sample audit

After the first launch, stop the server with Ctrl+C or open another terminal in the repository. This Linux/macOS example generates a small synthetic dataset, so you can test the complete workflow without supplying recordings. Use a fresh demo folder.

```bash
source .venv/bin/activate
python -m speechaudit.demo demo_data
speechaudit check --train demo_data/train --dev demo_data/dev \
  --test demo_data/test --speaker-level 0 --workers 1 --out demo_report
```

Open `demo_report/report.html`. The following results are intentional and were reproduced with the command above.

| Result | Explanation |
| --- | --- |
| **FAIL** for duplicate audio | The test split contains a copy of a training recording. Look up the matching `sha_pcm` values in the CSV. |
| **FAIL** for speaker overlap | A training speaker also appears in the test split. The default profile expects separate speakers. |
| **WARN** for sampling rate and audio sanity | The demo includes an 8 kHz file among 16 kHz recordings and a silent development recording. |
| **SKIP** for the silence shortcut | This folder demo has no class labels. Use **Explore synthetic demo** in the local web app to see a separate labeled example. |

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

## ASVspoof example

For a replay detection study, pair each audio folder with its own protocol using `AUDIO_FOLDER::PROTOCOL_FILE`. Replace the paths with your actual locations. Each protocol utterance ID must match a filename without its extension.

```text
PA_0001 PA_T_0000001 - - bonafide
PA_0002 PA_T_0000002 - - spoof
```

The first example row corresponds to `PA_T_0000001.flac`. The first field identifies the speaker. The label lets SpeechAudit compare the two classes. Two rows illustrate the format only. The silence analysis requires at least ten usable examples on each side of the comparison in a split.

```bash
source .venv/bin/activate
speechaudit check \
  --train "data/train/flac::data/train_protocol.txt" \
  --dev "data/dev/flac::data/dev_protocol.txt" \
  --eval "data/eval/flac::data/trial_metadata.txt" \
  --profile "Replay detection" --method energy \
  --workers 4 --out replay_report
```

First compare the number of listed and decoded files. Next, check how often long edges occur in each split and whether they predict the class label within a split. If a warning appears, listen to examples from both classes and verify the preprocessing paths. Repeat the audit after any correction, keeping the original report for comparison.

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

## What the reports contain

The results screen starts with the checks that need attention, split totals and skipped checks. Use **Print / Save summary PDF** for a short report without individual paths or charts. Expand **Charts and full check results** for the underlying evidence. CSV and JSON retain the detailed data.

| Output | What to use it for |
| --- | --- |
| `report.html` | Read the overall verdict, split summaries, check results and recommendations offline. |
| `report.csv` | Filter individual recordings by split, issues, speaker, label or hash. |
| `report.json` | Preserve settings and machine-readable results for comparisons across runs. |
| `report.txt` | Save a readable summary alongside experiment logs. |

The local web app provides the same export formats and a **Print / Save summary PDF** option. The filenames above are the CLI outputs.

## How to interpret findings

Start with coverage. If only part of a split was analyzed, a clean result applies only to that subset. The following defaults apply to the local research edition.

| Measurement | Default rule | What to investigate |
| --- | --- | --- |
| Edge silence | More than 250 ms at either end | Whether trimming or recording conditions differ across splits |
| Long-edge prevalence | Up to 5%, above 5% through 50%, or above 50% | The three trimming categories are estimates of edge activity |
| Short recording | Under 200 ms | Truncated audio or legitimately short sounds |
| Clipping | More than 1% of samples at absolute amplitude ≥ 0.999 | Saturation or unusually high recording gain |
| Class balance | A represented class below 10% of a split | Whether the class distribution is intentional |
| Silence shortcut | Direction-adjusted AUC ≥ 0.65 | Whether silence alone provides a useful label cue |
| Transcript overlap | More than 10% of the compared non-training transcripts also appear in training | Whether repeated prompts are allowed by the study design |

An example silence AUC of **0.85** means the better ranking direction orders about 85% of cross-class pairs correctly, counting ties as half. It does not mean a trained detector has 85% accuracy.

### Methods and limitations

- ERROR means an input could not be adequately analyzed. SKIP means a check lacked the required data. NOTE is informational. WARN and FAIL are review priorities. A PASS only describes the implemented test and its measured scope.
- Exact identity uses a SHA-256 digest of decoded float64 samples with sampling rate and channel layout. A second SHA-256 identifies byte-identical containers. All-zero recordings are excluded from exact grouping. Identical sample streams with different rates or layouts are reported separately. Exact groups carrying different labels are flagged. Search for the same sha_pcm in CSV to see all members.
- Fingerprint matches are candidates. The search compares time offsets and bit errors, suppresses frequent fingerprint buckets and requires a minimum duration. A shorter aligned overlap can indicate a partial copy. Inspect the reported overlap and audio. A clean result does not prove uniqueness. The default one-million-frame budget is allocated in seeded round-robin order across splits. Over-budget files retain exact checks. Increase --fp-budget if memory permits. The default per-recording cap is 16 million decoded samples including channels. Increase --max-samples deliberately for longer files. Memory also scales with metadata and match count.
- Silence AUC compares bonafide against other labels, or the most frequent label against the rest, with at least ten valid examples per side. Tables fold the ranking direction using max(AUC,1−AUC). The ROC uses longer combined edge time as the positive direction, so its raw area can be below 0.5. The reported association does not demonstrate model reliance. Use held-out evaluation and controlled ablations.
- Clipping counts absolute samples at or above 0.999. DC is the largest absolute per-channel mean. Spectral roll-off is a sampled estimate at 99% energy after subtracting window means. It is not a physical channel bandwidth measurement. Multichannel activity analysis uses a mono mean, which can cancel opposite-phase channels.
- Profile presets only adjust overlap interpretation. Speaker identification and TTS permit shared speakers by default. Verification, replay and deepfake profiles permit shared text. Override these policies to match your protocol. Standard rules flag train-speaker overlap and mark excessive train/eval transcript overlap as failure. Other comparisons are warnings. Thresholds are operational choices, not universal scientific standards.

## Troubleshooting

| Symptom | First step |
| --- | --- |
| No audio decoded | Check the folder, supported codec, file permissions and per-file sample limit. |
| Protocol files appear missing | Compare the second protocol field with the audio filename stem and verify the selected split. |
| Speaker overlap is skipped | Provide speaker IDs in a manifest or protocol, or set a folder level that identifies speakers in at least two splits. |
| Near search is incomplete | Review the fingerprint budget and available memory. Exact comparisons still cover decoded files. |
| Silero is unavailable | Run `bash enable_vad.sh` and restart the app, or select Energy. |

## Tests and scope

Run `python -m pip install -e ".[test,web]"` and `python -m pytest -q`. Optional ONNX tests skip if its dependencies are absent. The release run passed 26 tests including 8, 16 and 44.1 kHz silent inputs for the neural path. Chromium tests covered the demo, a local WAV audit, audio playback, cancellation, downloads, static WAV/FLAC and binary duplicate detection. Layouts were checked at 320, 390 and 1440 CSS pixels. Other browsers and operating systems need separate testing.

The included Linux benchmark uses temporary 250 ms synthetic mono 8 kHz WAV files, one worker and no near fingerprinting. During development 1,000 / 10,000 / 100,000 files took about 0.8 / 8.3 / 80.6 seconds for analysis, excluding creation, web rendering and export. These figures do not predict real-corpus throughput. Run `python benchmark.py` to repeat on your own hardware. Real ASVspoof, RAIS, and other corpus accuracy have not been established. Review false positives and misses before scientific use.

## Public website

The complete distribution includes a separate public directory. Only the contents of that directory belong on static hosting. It includes index.html and SpeechAudit-local.zip. The downloadable local-only archive intentionally omits the website build files. See [WEBSITE.md](WEBSITE.md) in the complete distribution.
