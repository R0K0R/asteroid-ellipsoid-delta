LibreOffice Basic macros that build the poster figures and the two poster versions.

- Charts.bas: Calc charts from figures/poster_data/*.csv to figures/poster_lo/ (png, svg, editable ods), full size and 0.75x ("_s").
- Build.bas: poster_A (little text) and poster_B (moderate text) from the class template (figures/poster_src/template.pptx), poster_text/ and the figures, saved as odp, pptx, pdf and a preview png in poster/.

Run (a separate LibreOffice profile keeps the user profile untouched): import each file as a module of the Standard library of a profile, e.g. `soffice -env:UserInstallation=file:///tmp/lo_profile --headless "macro:///Standard.Build.Main"`. The modules write a log to a hard-coded scratch path; edit `Log` before running.
