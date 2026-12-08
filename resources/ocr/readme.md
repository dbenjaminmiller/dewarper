# Embedded orientation recognition model

`eng.traineddata` is the unmodified Tesseract tessdata_fast 4.1.0 English LSTM
model, embedded in the CLI and GUI for page orientation recognition. It is
licensed under Apache License 2.0; the complete upstream license is in COPYING.
The application disables word dictionaries when scoring page orientation.

provenance.json records the upstream release, download URL, and SHA-256 hashes.
The model matches Homebrew Tesseract 5.5.3's pinned eng resource byte for byte.

Upstream: https://github.com/tesseract-ocr/tessdata_fast/tree/4.1.0
