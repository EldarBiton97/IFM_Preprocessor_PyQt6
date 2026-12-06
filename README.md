# IFM Preprocessor — modular PyQt6 project

This is the modular PyQt6 refactor of `ifm_preprocess_linux(4).py` (v1.4.1),
the original AdvaPIX Timepix3 preprocessor for the X-ray interaction-free
measurement experiment.

## Project modules

The scientific and interface modules are separated and documented:

| Module | Purpose |
| --- | --- |
| `core/t3p_reader.py` | Select `.t3p` acquisitions, read `.info` metadata, decode and validate 16-byte hit packets |
| `core/clock.py` | Correct 28-bit counter rollovers per chip, reconstruct FToA-corrected timestamps, sort pixel hits chronologically |
| `core/calibration.py` | Read the XML calibration and convert each pixel's ToT to energy using the existing Numba kernels |
| `core/charge_sharing.py` | Link neighboring pixel hits into reconstructed photons, preserving the original Numba clustering kernel and worker behavior |
| `core/reconstruction.py` | Process selected acquisitions, preserve file-local clustering, align timestamps, and stable-sort the reconstructed photon stream |
| `core/models.py` | Store reconstructed photons and their acquisition/provenance metadata |
| `analysis/timing_diagnostics.py` | Neighboring-pixel time-difference histograms, optional photon timing analysis, reports, and figures |
| `analysis/histograms.py` | Compute calibrated cluster-energy spectra, the detector hit map, photon timeline, and adjustable time-difference histograms |
| `data_export/hdf5_export.py` | Export reconstructed photons, provenance, and QC histograms in the original HDF5 format |
| `ui/main_window.py` | PyQt6 interface, user selections and processing/export coordination |
| `ui/plots.py` | Four Matplotlib plots; independently visible energy-spectrum curves and editable labels |
| `ui/workers.py` | Background processing so reconstruction and HDF5 export do not freeze the GUI |
| `ui/timing_window.py` | Optional photon timing diagnostic figures and JSON export |
| `main.py` | Application entry point and optional CPU worker command line |

The new interface is implemented. The `legacy/` folder contains the original
working preprocessor for reference. The scientific modules were extracted
without intentional numerical modifications; verify the new application
against representative real data before replacing an established workflow.

## Project folders

| Folder | Responsibility |
| --- | --- |
| `core/` | Raw detector data, time reconstruction, calibration and photon clustering |
| `analysis/` | Energy spectra, histogram calculations and timing diagnostics |
| `data_export/` | HDF5 and diagnostics-report export |
| `ui/` | PyQt6 interface, figures and background task handling |
| `legacy/` | Unmodified reference preprocessor |

## Scientific processing order

1. `t3p_reader.py` reads raw packet fields in acquisition order.
2. `clock.py` unwraps ToA for each chip **before** sorting corrected hit times.
3. `calibration.py` calculates energy for **each pixel**, independently.
4. `charge_sharing.py` groups neighboring hits and **sums individually
   calibrated pixel energies** into reconstructed photons.
5. `reconstruction.py` aligns separate acquisitions, performs the final
   chronological sort if needed, and stores results in `ProcessedData` for
   plotting and HDF5 export.

The original clock-rollover, ToA/FToA, energy-inversion and threshold-fallback
calculations are preserved. No time-walk correction has been introduced.

## Using this folder on your computer

Download the project ZIP and extract it into your preferred PyCharm projects
directory. The ZIP already includes the folders and the files inside them;
you do not need to organize anything by hand.

Install Python 3.10+ and launch from the extracted project directory:

```bash
python -m pip install -r requirements.txt
python main.py
```

Optionally choose a fixed worker count:

```bash
python main.py --cpu-workers 8
```

Only files you explicitly select are processed, always in the established
acquisition-number order. Select the calibration XML, confirm reconstruction
settings and click **Reconstruct photons**.

After reconstruction, inspect the four plot tabs. In **Energy spectrum**, the
four checkboxes independently control which curves are drawn:

- Total clusters
- Single-pixel clusters
- Double-pixel clusters
- Three-or-more-pixel clusters

These checkboxes only affect the Matplotlib display. To change the energy
spectrum or adjacent-pixel time-walk histogram width, edit **Spectrum bin
(keV)** or **Time-walk bin (ns)** in the sidebar and click **Refresh all QC
plots**. Neither action reruns energy calibration or charge-sharing.

**Photon timing diagnostics** is optional and must be enabled *before*
reconstruction. Its time/energy limits and timing histogram configuration
are frozen at reconstruction, as in the original program.

**Export reconstructed HDF5** saves the selected photons and associated QC
histograms through the unchanged HDF5 export routine. `requirements.txt`
lists the new application's Python packages. The legacy Tkinter application
additionally requires `customtkinter` if you run it separately.


### Pixel calibration audit

After reconstruction, the dataset summary reports exact counts of ToT inversion
attempts, successes, failures, actual threshold fallback assignments, unresolved
failures, skipped records and successful inversions strictly below the nominal
threshold. Each acquisition uses its own `.info` threshold (or the existing
5 keV default if missing, explicitly labeled). Comparison is independent of
the fallback checkbox. The audit covers all hits after reader clipping and
before cluster and plot/export cuts. Per-file counts are stored in acquisition
metadata; totals are included in the HDF5 provenance and timing-report JSON.
These diagnostics do not reject or adjust any energies or timestamps.


### Quadratic inversion diagnostics

The calibration audit additionally counts hits with zero or negative `a`,
nonfinite coefficients, negative or nonfinite discriminants, both finite
positive roots, both admissible roots, two **distinct** admissible roots,
neither admissible root, nonfinite roots, and zero discriminant. A root is
admissible if it is finite and strictly greater than `max(0, t)`, matching
the original solver (not the hardware threshold). Root pairs are evaluated
for finite coefficients, nonzero `a` and finite nonnegative discriminant.
A repeated admissible root counts in both-root totals but not the distinct
ambiguity counter. Nonfinite roots are not accepted as positive/admissible.
Coefficient flags can overlap; root flags also overlap. These are counts of
attempted **hit records**, not unique detector pixels or photons. The UI
uses the number of attempted records for coefficient/failure percentages
and evaluated pairs for root percentages. Below-threshold comparisons still
use successful calibrations with a known/default nominal threshold, not
fallback assignments. All new counts are exported by the existing audit
metadata and aggregate JSON paths. No root-selection, fallback, energy,
clustering or clock calculations have changed. The observation repeats the
quadratic arithmetic for eligible hits using scalar Numba reductions; no
per-hit diagnostic arrays are retained. It adds some computation overhead.
