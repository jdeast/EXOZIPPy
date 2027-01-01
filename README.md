# EXOZIPPy
[DeepWiki](https://www.deepwiki.com/jdeast/EXOZIPPy)

EXOZIPPy now has almost all features of EXOFASTv2
implemented, plus several more that EXOFASTv2 lacks. However, it is
not officially released yet. Some features are still missing and many
are not thoroughly tested. Use at your own risk and verify your
results. If you'd like to help with development, please contact me at
jason.eastman@cfa.harvard.edu, file an issue, or submit a pull
request.

## Installing

These instructions are for **using** EXOZIPPy to fit your data. If you want to
change EXOZIPPy itself, see [`CONTRIBUTING.md`](CONTRIBUTING.md).

They are written for Linux and Apple Silicon macOS, and need no root
(`sudo`) access on Linux. On **Windows**, first follow
[`WINDOWS_INSTALL.md`](WINDOWS_INSTALL.md) to set up Linux inside Windows, then
continue here. On an **Intel Mac** (`uname -m` prints `x86_64`), follow
[`MACOS_INTEL_INSTALL.md`](MACOS_INTEL_INSTALL.md) instead.

**How well tested this recipe is.** The conda environment below (Miniforge,
with conda's own compiler and OpenBLAS) has passed the full test suite on
Linux, but has not yet been run on a real WSL2 or macOS machine. The CI
machines do not use it: they test Linux, Apple Silicon and Intel macOS with a
python.org Python, the machine's own compiler, and the pinned development
install ([`CONTRIBUTING.md`](CONTRIBUTING.md)). If this recipe fails on your
machine, please open an issue.

### Step 1 -- Install Miniforge

**macOS only:** first install Apple's command line tools, which provide the
C++ compiler EXOZIPPy needs:

```bash
xcode-select --install
```

(On Linux, conda installs the compiler in Step 2.)

[Miniforge](https://github.com/conda-forge/miniforge) is a small installer for
`conda`, which gives EXOZIPPy its own Python, compiler and libraries, separate
from the system's. Skip this step if you already have `conda` (Miniforge,
Miniconda or Anaconda).

```bash
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh
```

Accept the license, accept the default install location, and answer **yes**
when it asks whether to initialize conda. Then **close and reopen your
shell** so the `conda` command is found.

### Step 2 -- Download and install EXOZIPPy

Create the environment. On **Linux** (including WSL2):

```bash
conda create -n exozippy python=3.12 pip gxx openblas
```

On **macOS**:

```bash
conda create -n exozippy python=3.12 pip
```

EXOZIPPy compiles C code while it runs: `gxx` is the C++ compiler for that,
and `openblas` a fast linear-algebra library it links against. Keep `pip` in
the line too: recent conda versions no longer add it automatically, and
without it the `pip install` below runs some other Python's pip.

Then download and install EXOZIPPy into it:

```bash
conda activate exozippy
mkdir -p ~/python
git clone https://github.com/jdeast/EXOZIPPy.git ~/python/EXOZIPPy
cd ~/python/EXOZIPPy
pip install -e .
```

(If `git` is missing, `conda install git` provides it.) Any directory works in
place of `~/python/EXOZIPPy`; the rest of this README assumes that one.
`conda activate exozippy` is needed in every new shell before you use
EXOZIPPy.

If the compiler is ever missing or broken, EXOZIPPy checks at the start of
every fit and prints a warning naming the fix, rather than failing
mysteriously.

(EXOZIPPy is also on PyPI, as `pip install --pre exozippy`; `--pre` is
required because only pre-releases exist so far. That installs the program
but not the examples below, and the helper commands in Step 5 only exist in
releases newer than 0.1.0rc2, so the clone above is the recommended route.)

### Step 3 -- Run an example fit to check your installation

```bash
cd ~/python/EXOZIPPy/examples/hat3
exozippy hat3.yaml
```

This fits the hot Jupiter HAT-P-3b (RVs, four TESS sectors and the SED) as a
**smoke test**: a short run (100 + 100 sampler steps, about half an hour on
a fast machine, longer on a laptop) that exercises every stage of a fit and,
since it starts from an already-converged solution, lands on the same
answer -- but is not itself a converged fit. Its `sampler:` block says what
publication-quality settings to use instead. The first run needs network
access: it downloads the model tables it uses (see [Data](#data)). When it finishes, the new
`fitresults/` subdirectory holds the outputs, all starting `HAT-P-3b`: a
`_summary.txt` and `_results.csv` of the fitted parameters, the model plots
(`_mcmc_*.pdf`), a corner plot, trace plots, and `_paper.pdf`, a draft of the
modeling section with its citations.
Open them with any PDF viewer, e.g. `xdg-open` on Linux, `open` on macOS, or
`explorer.exe .` under WSL2 to browse the directory in Windows File Explorer.

**Optional: LaTeX, only if you want the compiled `_paper.pdf`.** Everything
else works without it. If `pdflatex` is not on your `PATH`, the fit prints a
warning and still writes `_paper.tex` (with the AASTeX class, bibliography
style and `references.bib` beside it), so you can compile it later. Any TeX
Live works -- AASTeX itself is not needed -- as long as it has these packages:
`amsmath amssymb amsfonts latexsym array epsf graphicx hyperref ifthen lineno
longtable natbib rotating textcase times ulem url xcolor`.

On **Linux** (including WSL2 -- install inside WSL, not on the Windows side):

```bash
sudo apt install texlive-latex-extra texlive-fonts-recommended texlive-plain-generic
```

On **macOS**, either the full MacTeX (about 5 GB, nothing else needed):

```bash
brew install --cask mactex-no-gui
```

or the small BasicTeX plus the packages it lacks:

```bash
brew install --cask basictex
sudo tlmgr update --self
sudo tlmgr install lineno ulem textcase natbib rotating psnfss epsf
```

then open a new terminal so `/Library/TeX/texbin` is on your `PATH`. To
check either platform, every name here should print a path:

```bash
which pdflatex bibtex
kpsewhich lineno.sty ulem.sty textcase.sty natbib.sty times.sty rotating.sty
```

To compile a draft by hand, in `fitresults/`:
`pdflatex X_paper && bibtex X_paper && pdflatex X_paper && pdflatex X_paper`
(with `X` the prefix, e.g. `HAT-P-3b`).

### Step 4 -- Fit your own system

Most example directories (`examples/*/`) have a `README.md` explaining what
that fit does. Find one (or several) that match the kind of fit you are doing
and use it as a template. Generically:

1. Collect and format your data. Keep your fits outside the repository, e.g.
   in `~/modeling/toi1234/`, so updating EXOZIPPy never touches them.
2. Define the model architecture and data sources in a `toi1234.yaml` file.
3. Define the model's starting values and priors in a `toi1234.params.yaml`
   file. Record where each prior comes from in its `citation:` field rather
   than in a comment, so it follows the prior into the parameter table (as a
   table note) and into restart files:

   ```yaml
   star.feh:
       mu: 0.27
       sigma: 0.08
       citation: "email from XX 9/9/2026"     # one citation, never split
   star.parallax:
       mu: 7.4528
       sigma: 0.0175
       citation: [GaiaCollaboration:2016, GaiaCollaboration:2023, ElBadry:2021]   # or a list
   ```

   An entry that is a key in EXOZIPPy's `references.bib` is cited properly
   (`\citet`); anything else is printed as written, for you to turn into a
   citation by hand when writing the paper.
4. Run the fit:

   ```bash
   conda activate exozippy
   cd ~/modeling/toi1234
   exozippy toi1234.yaml
   ```

5. The finished fit includes `<prefix>_mcmc_summary.pdf`, a one-page summary
   figure (transits, RVs, SED and Kiel diagram at the best-fit draw, with
   each planet's P, R_P, M_P and e). Each instrument is shown by its name, or
   by an optional `label:` on its entry in `toi1234.yaml` (e.g.
   `label: "MuSCAT2 ($i'$)"`), and TESS sectors are grouped by cadence.
   Labels are display-only, so after changing them redraw the figure from
   the saved trace instead of refitting:

   ```bash
   exozippy-summary toi1234.yaml
   ```

   `--help` lists the other options, such as binning the transits.

   It also includes `<prefix>_nea.csv`, the planet and host-star parameters
   in the NASA Exoplanet Archive's delivery template (median and 1-sigma
   errors, in the archive's units). Replace the placeholder object names
   with the catalog names and keep only what the paper reports.
   `exozippy-nea toi1234.yaml` rewrites it from the saved trace.

### Step 5 -- Helper commands for Step 4

EXOZIPPy installs commands that do much of items 1-3 of Step 4 for you. Run each
from the directory the fit will live in (e.g. `~/modeling/toi1234`); `--help`
lists each one's options.

**Everything at once, for a named system:**

```bash
exozippy-prepplanet TOI-1234 -p ~/modeling/toi1234
```

This runs `exozippy-mkticsed` and `exozippy-getdata` (below) for the star,
fetches its Gaia DR4 epoch astrometry, epoch radial velocities and epoch
photometry, writes starting values (never priors) from the ExoFOP TOI table
(period, transit time, R_P/R_* from the depth) and the Gaia DR4
non-single-star orbit (period, e and omega, K, T_P, and the inclination and
node where the orbit has them) into a marked block of
`toi1234.params.yaml`, and writes a starter fit `toi1234.yaml` that fits the
light curves, the SED and -- by default from DR4 on -- the Gaia DR4 epoch
astrometry and epoch RVs jointly. The proper-motion start is Gaia DR4's,
and the Gaia RV instrument's offset starts at the DR4 systemic velocity:
Gaia's RV zero point is calibrated on RV standards, so it is the absolute
reference and other RV instruments are offsets from it. A companion that is
a star (double-lined, or above 0.08 Msun) is written as a star on a
Keplerian orbit. The Gaia G epoch photometry joins the fit when it covers a
predicted transit. A neighbour within 2 arcsec that would pull the Gaia RVs
by more than their errors (`exozippy.utilities.rvsblend`) keeps them out.
The DR4 parallax and G/BP/RP are written commented out, pending review of
the DR4 papers and filter curves; Gaia DR3's stay active. It always checks
the Roman footprint too (`exozippy-getroman`, below; `--no-roman` skips it). It can be re-run: existing files are kept (`--overwrite` refetches),
and only its own block of the params file is rewritten. It ends with a list
of what it got and what it could not get. The Gaia archive's anonymous queue
is shared by everyone and fills up; with an archive account, put your user
name and password on two lines of `~/.credentials/gaia.txt` (`chmod 600` it) and
the commands log in (`--gaia-credentials <file>` names another file).

**Roman WFI photometry of one position, as SED rows:**

```bash
exozippy-getroman --ra 267.88258 --dec -29.56547 \
    --sed event.sed.yaml --phot-type Source,Lens
```

Where the star is in **The Roman GBTDS Commissioning Catalog** (Terry et al.
2026, [arXiv:2612.19240](https://arxiv.org/abs/2612.19240), data
[Zenodo 24993197](https://zenodo.org/records/24993197): PSF photometry of the
Galactic Bulge Time Domain Survey commissioning fields, eight filters), the
rows come from it; it is the catalog the community uses. The default error,
0.05 mag (`--gbtds-err`), is the paper's 0.04 mag floor on the absolute
calibration combined with a star's ~0.03 mag scatter from visit to visit;
F146, measured with one PSF for all colors, gets 0.06. The 6 GB file is never downloaded: rows are
sorted by magnitude, so getroman predicts the star's magnitude from the MAST
catalogs (or `--mag-guess F146=17.7`) and reads only the parts of the file
near it (~20-100 MB). Elsewhere, and with `--source mast`, the rows come from
the MAST pipeline catalogs as follows.

Searches the MAST Roman archive (public since the 2026-12-08 commissioning
release), downloads the pipeline's Level-4 skycell catalogs that cover the
position, and writes one AB row per WFI filter into its own block of the SED
file. Each catalog is first compared star by star with the filter's
best-seeing catalog, so an out-of-focus coadd (the 2026-09-15 visit is 1-2
mag off) is dropped. Each visit is then put on the reference's zero point,
and the visits' zero-point spread enters the error. Rows whose star is
flagged or has a catalog neighbor within 0.4" are written commented out,
with the reason. These are prompt products: a neighbor inside the PSF is
never flagged, so check the star against high-resolution imaging before
relying on a lens flux at the 0.1-mag level. `--phot-type` names the stars
inside the PSF; that attribution is yours to make.
Give the SOURCE position, not an alert coordinate. The match is purely
positional, and alert coordinates are often a neighboring catalog star: for
OGLE-2017-BLG-1434 the alert coordinate is 0.5" from the source.

**Download TESS/Kepler/K2 light curves** (Roman data are planned):

```bash
exozippy-getdata TOI-1234
```

The argument is any SIMBAD-resolvable name. Each sector is written as its own
file (e.g. `n20190718.TESS.TESS.TOI-1234.S14.0120.SPOC.dat`).

The same command fetches **epoch astrometry** for a joint Hipparcos + Gaia fit
(`examples/HD114762`):

```bash
exozippy-getdata "HIP 64426" --hipparcos-iad          # HIP64426.Hipparcos.astrom
exozippy-getdata "HIP 64426" --gaia-epoch-astrometry  # Gaia DR4 (from 2026-12-02)
exozippy-getdata "HIP 64426" --gaia-epoch-astrometry --gaia-prerelease
exozippy-getdata TOI-1234 --gaia-dr4   # DR4 epoch astrometry, RVs, photometry
```

`--hipparcos-iad` reconstructs the Hipparcos 1997 Intermediate Astrometric
Data into a `mode: gaia` astrometry file and prints the config entry it needs
(`reference_point:`; the frame tie `fithipframe` is on by default when Gaia data are in the fit); `--gaia-epoch-astrometry` writes the
Gaia DR4 epoch-astrometry table as the archive delivers it, for `data_format:
gaia_epoch` (before DR4 is public the archive refuses, and `--gaia-prerelease`
uses the June 2026 pre-release of twelve sources instead).
`--gaia-epoch-rv` writes the valid Gaia DR4 single-lined epoch RVs as an RV
file of their own instrument (times in BJD_TCB: `time_scale: tcb`), and for
a double-lined source one file per component (`..._GaiaRVS_1.rv`,
`..._GaiaRVS_2.rv`); `--gaia-epoch-photometry` keeps the DR4 G/BP/RP epoch
photometry and writes each band as a normalized light curve. Asking for astrometry or a DR4 product skips the light
curves unless `--lightcurves` is given too.

**Build an SED file and a starting params file** from the all-sky catalogs
(broadband photometry, parallax, extinction, and starting stellar values),
which cover most exoplanet host stars:

```bash
exozippy-mkticsed TOI-1234
```

The argument is a TIC ID or any SIMBAD-resolvable name. It writes
`<name>.sed.yaml` and `<name>.params.yaml`, where `<name>` defaults to the
current directory's name (`toi1234.sed.yaml` and `toi1234.params.yaml` in
`~/modeling/toi1234`); set it with `--name`.  Note that the Gaia DR3 parallax
is corrected with Lindegren et al. (2021)'s zero-point prescription; its
uncertainty is inflated by El-Badry, Rix & Heintz (2021)'s magnitude-dependent
factor (up to 1.3x near G = 13), and then has 0.01 mas added in quadrature
for the local zero-point variations that factor leaves out; and the
photometry carries systematic error floors. Each prior it writes carries a
`citation:` naming its catalog and every correction applied.  These are best practice,
but they mean the values will not exactly match what the catalogs report. The SED file also contains many commented-out bands
that we generally do not fit, because of systematics in the source
data or in the stellar atmosphere models; uncomment them with caution.

**Convert an existing EXOFASTv2 fit:**

```bash
exozippy-exofast2exozippy ~/idl/toi1234/fittoi1234.pro
```

This reads the EXOFASTv2 driver `.pro` file and its prior and SED files, and
writes `<name>.yaml`, `<name>.params.yaml` and (if there is an SED)
`<name>.sed.yaml` into the current directory, copying the data files beside
them. `<name>` defaults to the name of the directory holding the `.pro` file
(`toi1234` here); set it with `--name`. EXOFASTv2 features with no EXOZIPPy
equivalent yet are listed as warnings at the end.

### Step 6 -- Updating EXOZIPPy

```bash
conda activate exozippy
cd ~/python/EXOZIPPy
git pull
pip install -e .
```

Re-running `pip install -e .` picks up any new or changed dependencies and
commands.

## Data

The large model data -- the MISTv2.5 evolutionary grids, the NextGen bolometric-correction
tables and the NextGen R = 150 spectra -- is not in the package. It lives on Zenodo, in the
EXOZIPPy community https://zenodo.org/communities/exozippy, and is downloaded and checksum-verified on first use
(cached under `~/.cache/exozippy`, or `$EXOZIPPY_CACHE_DIR`). To pre-fetch the BC tables for
offline use, run `exozippy-fetch-bc-tables`.
Maintainers publishing new data versions: see [docs/zenodo.md](docs/zenodo.md).

## Citing EXOZIPPy

Cite the software with its concept DOI,
[10.5281/zenodo.21630654](https://doi.org/10.5281/zenodo.21630654), which always resolves to
the latest release; for reproducibility, cite the version DOI of the release you used
(listed on that page). GitHub's "Cite this repository" button gives the same metadata in
BibTeX or APA form, from `CITATION.cff`.

Also cite each data record your fit uses (all in the
[EXOZIPPy Zenodo community](https://zenodo.org/communities/exozippy)):

- SED fits: the NextGen bolometric-correction tables,
  [10.5281/zenodo.23074951](https://doi.org/10.5281/zenodo.23074951)
- MIST fits: the MISTv2.5 model grids,
  [10.5281/zenodo.21893308](https://doi.org/10.5281/zenodo.21893308)
- SED plots: the NextGen spectra resampled to R = 150,
  [10.5281/zenodo.20547997](https://doi.org/10.5281/zenodo.20547997)

## The GUI is experimental

There is an optional browser GUI, installed by the `gui` extra
(`pip install -e ".[gui]"` in Step 2 above) and started with:

```
exozippy-gui
```

**Treat it as experimental on every platform, including Linux and macOS.** It is
still buggy and has never been verified driving a real fit end to end, so it is
not part of what EXOZIPPy supports -- unlike the CLI, nothing in CI
exercises it beyond unit tests of its own modules. Use it to look around; do not
rely on it for science.

Note this is a statement about the GUI everywhere, not a WSL caveat.
