# Publish SpeechAudit on static hosting

1. Extract the complete ZIP locally. In the public folder locate index.html and SpeechAudit-local.zip.
2. To use a subdirectory such as kaleemkashif.com/speechaudit/, create public_html/speechaudit/ in your hosting file manager. Upload those two files directly into it. Keep your existing homepage unchanged.
3. Open the new page over HTTPS. Try the synthetic example, scan a WAV and a FLAC, download JSON, and confirm that the local app download starts. Do not publish your own datasets or reports.
4. For a root-domain deployment, place the same two files in the intended site's document root after backing up the previous index.

The public edition runs entirely in the browser with no server-side audio upload, external scripts or telemetry. It checks native WAV/FLAC header rates, browser decoding, duration, peak, clipping, DC offset, edge energy and SHA-256 byte duplicates. The scan uses 10 ms blocks at 35 dB below the maximum block energy. It differs from the Python energy estimator. Use the full local edition for research comparisons. The interactive synthetic demo is a precomputed Python example with no playable source audio.

Use a modern browser with Web Audio and Web Crypto. Choose individual recordings, use the second input for folders where supported, or drag individual files into a split. Browser decoders differ. The static scan limits files to 64 MiB each and rates to 8–96 kHz. Very long recordings can use substantial memory. Cancellation takes effect between files. The browser version does not perform VAD inference, near matching, protocol parsing or speaker and transcript checks. No server, Node installation or Python environment is required for the public page.

For developers, browser.js provides the browser processing code. build_site.py combines it with the local interface and generated synthetic data. Run python build_site.py from the full project after installing dependencies. Run python package_release.py to refresh the local download and both release archives. Keep the template markers in speechaudit/index.html aligned with the builder when editing. Keep private inputs and the loopback server off public hosting.
