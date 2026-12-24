# First-token fusion for speculative decoding

[Read the editable manuscript](manuscript.md) · [PDF](Plouf-DFlash2-MTP.pdf)

The Markdown manuscript is the working copy. [LaTeX source](Plouf-DFlash2-MTP.tex) produces the five-page monochrome PDF with six vector figures. Compile with `tectonic Plouf-DFlash2-MTP.tex`. Edits to Markdown and LaTeX must be kept in sync manually.

## Reproduce Table 1

Run python3 reproduce.py from this folder with NumPy installed. A is fixed in eq1/2 and dynamic in eq3–5. M8 is the eight-slot hybrid. Prompt IDs are pseudonymous. Timings are in milliseconds. One additional eq1 contrast is printed. The pooled result includes eq5. Only selected arms are included. No model or prompt content is required.