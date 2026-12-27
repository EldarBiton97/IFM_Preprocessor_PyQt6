# IFM Preprocessor — Timepix3 photon-event reconstruction and scientific quality assurance

**Complete user and technical reference manual**  
Project: `IFM_Preprocessor_PyQt6`  
Edition: signed inter-port timing, physical-pixel recovery and local response diagnostics<br>
Scope: two-chip AdvaPIX Timepix3 detector, trigger-free `.t3p` acquisitions, PyQt6 interface, HDF5 photon-event export.

> This manual describes the current modular project. It is a reference for both first-time operators and researchers who need to reproduce and defend the reconstruction methodology. Code paths and UI labels are included so that numerical definitions can be traced to their implementation. All example counts or energies identified as examples are explanatory, not newly measured results.

**Experiment workflow** — [Two complete 900-second measurement states](#216-complete-900-second-object-in-and-object-out-reports) · [Signed pairs](#910-exclusive-signed-ports-and-recorded-companions) · [Physical spots](#1812-spot-stability-and-physical-loading) · [Pixel recovery](#1814-pixel-recovery)

## Contents

1. [Purpose and scope](#1-purpose-and-scope)
2. [Installation and launch](#2-installation-and-launch)
3. [Input data and detector coordinates](#3-input-data-and-detector-coordinates)
4. [Scientific reconstruction algorithm](#4-scientific-reconstruction-algorithm)
5. [Using the application and sidebar](#5-using-the-application-and-sidebar)
6. [Dataset and selection summary](#6-dataset-and-selection-summary)
7. [Energy spectrum](#7-energy-spectrum)
8. [Photon timeline](#8-photon-timeline)
9. [Adjacent-pixel time-walk](#9-adjacent-pixel-time-walk) and [Photon-Pair Timing and Resolution](#95-photon-pair-timing-and-resolution)
10. [Detector image](#10-detector-image)
11. [Photon Timing Diagnostics dialog](#11-photon-timing-diagnostics-dialog)
12. [Spatial Energy Spectra](#12-spatial-energy-spectra)
13. [Localization Diagnostics](#13-localization-diagnostics)
14. [IFM Port Diagnostics](#14-ifm-port-diagnostics)
15. [Port Occupancy Sensitivity](#15-port-occupancy-sensitivity)
16. [PNR Validation](#16-pnr-validation)
17. [Charge Window Sensitivity](#17-charge-window-sensitivity)
18. [Dead Time and Local Flux](#18-dead-time-and-local-flux)
19. [ROI Size Sensitivity](#19-roi-size-sensitivity)
20. [Exported files and reproducibility](#20-exported-files-and-reproducibility)
21. [Recommended experimental workflow](#21-recommended-experimental-workflow)
22. [Interpretation, limitations and troubleshooting](#22-interpretation-limitations-and-troubleshooting)
23. [Software architecture and verification](#23-software-architecture-and-verification)
24. [Glossary and reference formulas](#24-glossary-and-reference-formulas)

---

## 1. Purpose and scope

### 1.1 What problem does the application solve?

A Timepix3 camera reports electronic hit records, not an independently verified list of incident X-ray photons. Each hit identifies a physical pixel, a time of arrival (ToA), a fine time of arrival (FToA), and a time over threshold (ToT). A single X-ray absorption can produce several above-threshold signals in adjacent pixels because the generated charge cloud spreads and because secondary interactions can redistribute energy. Conversely, more than one photon can produce a connected set of signals, and some signals may be lost below threshold or during electronic recovery.

If a two-pixel charge-sharing event is counted as two photons, the inferred photon rate is too large. If two independent photons are combined into one cluster, the inferred rate is too small. Both effects can bias a photon-number distribution even when an intensity image looks reasonable. The reconstruction therefore has three event-level outputs of primary scientific interest: **where** a photon was detected, **when** it was detected, and **how much reconstructed energy** it deposited. The fourth objective is reliable photon multiplicity over a specified time and space window.

The IFM Preprocessor transforms a collection of raw detector acquisitions into a chronologically sorted list of reconstructed photon candidates. It applies detector-specific clock reconstruction, per-pixel energy inversion, spatiotemporal clustering, and a deterministic pixel-localization rule. It then provides quantitative diagnostics that help establish whether the event stream is a sufficiently reliable approximation to the detected photon stream for an interaction-free measurement (IFM) experiment or another photon-statistics experiment.

### 1.2 Photon counting and photon-number resolution (PNR)

A click detector distinguishes an empty detection interval from one containing one or more detectable events, but need not distinguish one event from two or more. A photon-number-resolving measurement attempts to resolve the multiplicity N = 0, 1, 2, 3, … within a specified detection window. A pixelated detector can resolve independent photons that produce distinguishable spatial and temporal hit patterns, even when they occur within a common integration window.

This program aims to support **effective PNR under the actual operating conditions**. It is not a hardware upgrade and cannot reconstruct information that the sensor or electronics never recorded. Its ability to separate photons depends on local flux, charge footprint, threshold, dead time, time resolution, acquisition structure and reconstruction settings. A low mean flux is helpful, but does not alone prove reliable multiplicity resolution. In particular, the very small multiphoton population in an experiment may be affected disproportionately by rare merging or splitting errors.

Distinguish the following populations throughout this manual:

| Term | Meaning in this application |
| --- | --- |
| Incident photons | Photons reaching the detector or another reference plane; not all are detected. |
| Raw hits | Electronic pixel records present in accepted T3P data. One photon can yield several hits. |
| Reconstructed clusters | Groups of hits created by the nominal clustering algorithm. A cluster is a photon candidate, not ground truth. |
| Valid-energy clusters | Clusters with finite reconstructed energy and no unresolved constituent-energy failures. Successful fallback assignments count as usable in this software. |
| Export-selected photons | Valid-energy clusters satisfying the inclusive time and energy limits. |
| Port-selected photons | Reconstructed events whose representative pixel is inside a selected ROI. |
| Occupancy | Number of accepted reconstructed events in a specified temporal window and spatial region. |

### 1.3 Separation between detector preprocessing and experiment analysis

The program is intended to isolate detector-specific knowledge from subsequent physics analysis. A separate analysis program can read the reconstructed positions, arrival times and energies and perform port selection, interference visibility, IFM efficiency, photon-number statistics and experiment-specific loss corrections. It should not need to implement Timepix3 ToT calibration, clock-rollover handling or charge-sharing reconstruction.

```text
Raw T3P hit records + acquisition metadata + XML calibration
                        |
           decode and validate binary packets
                        |
        unwrap per-chip clocks, recover fine ToA
                        |
         sort hits and calibrate each pixel's ToT
                        |
        cluster adjacent hits in space and time
                        |
       assign representative pixel, sum energy,
          assign earliest constituent ToA
                        |
        align acquisitions and sort photons
                        |
              reconstructed event arrays
                /                 \
       nominal HDF5 export     QC plots and QA reports
                |                 |
      downstream IFM analysis  scientific validation
```

All diagnostic tests are observational or alternative reconstructions. They do not silently move, split, merge or remove events from the nominal dataset. Only explicitly running a new production reconstruction (including the recommended-window action) changes the nominal reconstructed events. Changing the main export cuts changes the subset written to HDF5, not the cluster formation algorithm. Diagnostic plots and reports are not evidence of a measured incident photon count unless independently validated.

### 1.4 Supported geometry and important exclusions

The implemented reader is specific to the verified trigger-free AdvaPIX 16-byte T3P format and a two-chip, 512 × 256 assembled detector. It is not a generic T3P parser for every Timepix3 system, a general cluster-imaging package, or a calibration-fitting tool. The XML calibration coefficients are supplied externally; this application applies and audits them but does not refit them. No explicit time-walk correction, charge-drift model, subpixel localization, missing-hit recovery, or automatic efficiency correction is performed. It does not simulate the X-ray interferometer itself. The raw-data and calibration assumptions must be verified for another detector or acquisition mode before use.

---

## 2. Installation and launch

### 2.1 Project directory and prerequisites

Use a recent supported Python 3 version (the existing project is written for Python 3.10+), a graphical desktop environment capable of running Qt, and sufficient RAM and disk space. Very large acquisitions can contain tens of millions of pixel records and reconstructed events. The code uses NumPy arrays and Numba-compiled CPU routines; the presence of a high-performance GPU does not make this particular implementation GPU-accelerated. Qt and Matplotlib supply the interactive interface. H5py writes HDF5 files.

Extract the ZIP to a directory such as `~/PycharmProjects/IFM_Preprocessor_PyQt6`. Open the directory containing `main.py`, `requirements.txt`, and the `core`, `analysis`, `ui`, `data_export` and `tests` folders. Keep the original `.t3p`, `.info` and calibration XML files outside the source-code directory, in a stable experiment-data folder. The data can be on a different drive.

In a terminal, activate the environment intended for this project, then run:

```bash
cd ~/PycharmProjects/IFM_Preprocessor_PyQt6
python --version
python -m pip install -r requirements.txt
python main.py
```

The actual `requirements.txt` lists `numpy`, `numba`, `PyQt6`, `matplotlib`, and `h5py`. The bundled legacy Tkinter reference implementation has a separate `customtkinter` requirement only if you choose to run it independently. The modern application does not require that legacy UI.

With PyCharm, choose the project's Python interpreter in the project settings, create a run configuration for `main.py`, and set the working directory to the project root. Run `main.py`, not an individual analysis or UI module. Use the same interpreter when installing packages and when running tests. If the terminal's `python` is not the configured interpreter, use its full path.

```bash
# Optional: explicitly request a CPU-worker budget
python main.py --cpu-workers 8
```

The sidebar has a CPU workers control as well. `Auto` lets the implementation choose its worker budget; changing the worker setting is not a different physical model. More workers may improve speed but can increase temporary memory, and actual parallel sections depend on gaps in the raw-hit time stream. Use a smaller subset of acquisitions when establishing an appropriate resource budget.

### 2.2 Updating an existing Git checkout

This manual matches the final spatial-spectrum project. If you still have the earlier root-audit baseline, use the latest cumulative code patch that includes the final spatial spectrum changes, rather than applying every intermediate patch. Make a clean commit or backup first. From the root of the correct project:

```bash
git status
git apply --check /path/to/ifm_pnr_validation_complete_with_spatial_spectra.patch
git apply /path/to/ifm_pnr_validation_complete_with_spatial_spectra.patch
```

Stop if the check fails: the patch may not match your checkout or may have already been applied. Do not force a partial application. The code patch has its own original README changes; copy this replacement `README.md` into the root **after** applying the code patch, otherwise a README conflict can prevent applying it. Replacing the documentation does not require changing any Python code. Commit the final files according to your laboratory's version-control policy.

### 2.3 Quick first run

1. Select one completed `.t3p` acquisition and its matching XML calibration. Keep the `.t3p.info` file alongside the raw data.
2. Enter a charge window and maximum cluster span that are appropriate for the detector. The inherited GUI defaults are 150 ns and 250 ns. For the current ESRF production analysis type 185 ns and 250 ns explicitly (Section 21.6).
3. Enter a sensible preview time and energy interval. For the first exploratory spectrum, use a broad energy range instead of selecting only the beam peak.
4. If you will study timing, localization or port-boundary ambiguity, enable the respective capture controls *before* reconstructing. Load the ROI JSON if applicable.
5. Click **Reconstruct photons**. Monitor the status bar and inspect the Dataset & selection summary after completion.
6. Inspect **Energy spectrum**, **Photon timeline**, **Adjacent-pixel time-walk**, and **Detector image**. Select the intended production energy/time range and click **Refresh all QC plots**.
7. Run any desired diagnostic calculations. Save their reports, then separately export the nominal photon HDF5.

The first Numba execution may compile numerical kernels. A busy progress indicator does not itself mean a failure. The application uses a background thread for reconstruction and the expensive report calculations; refreshing ordinary QC plots and rendering figures can still take noticeable time on a large dataset.

---

## 3. Input data and detector coordinates

### 3.1 T3P binary files

The reader `core/t3p_reader.py` expects one 16-byte little-endian hit record per raw pixel hit:

| Field | Storage | Meaning |
| --- | --- | --- |
| `matrixIdx` | unsigned 32-bit integer | Global detector/calibration index, 0–131071. |
| `toa` | unsigned 64-bit integer field | Raw 28-bit coarse arrival counter. |
| `overflow` | unsigned 8-bit integer | In this verified layout, a chip-identifying flag equal to `matrixIdx // 65536`. It is not used as a full rollover counter. |
| `ftoa` | unsigned 8-bit integer | Fine arrival time code. Reader accepts values up to 31. |
| `tot` | unsigned 16-bit integer field | Raw ToT counter, expected no greater than 1023. |

The file size must be divisible by 16. The reader checks record count, index range, ToA/FToA range, flag/ToT consistency and whether file size or modification time changes during reading. It raises an error for unexpected layouts rather than trying to ignore trigger, heartbeat or text records. This protects against silently interpreting a different binary format as valid photons. Wait until a detector acquisition is actually complete before processing it. No trigger-based absolute timing anchors are reconstructed in this mode.

You may select one acquisition (e.g. `obj_out_r2.t3p`), an explicit subset or every T3P in a folder. All selected files must be from one folder. Duplicate paths are removed. File names containing the acquisition-number convention `_r0`, `_r1`, … (also a hyphen variant) are ordered numerically; other names receive natural sorting. Do not rely on the order you click the files in the file chooser. Do not mix object-present and object-absent data indiscriminately; the software does not infer physical measurement state from a file name or dataset label.

### 3.2 Acquisition metadata (`.t3p.info`)

For `example_r0.t3p`, the program looks for `example_r0.t3p.info`. It parses quoted field names and associated values in the expected PIXet metadata text layout. Relevant fields include `Start time`, `Acq time`, `Threshold`, and `ChipboardID` if available. Start and duration are read as decimal values before offsets are converted to floating-point seconds.

- `Start time` establishes the relative wall-clock start of separate acquisitions.
- `Acq time` describes configured duration, not the time between the first and last detected photon.
- `Threshold` supplies the nominal hardware threshold and, if enabled, the fallback energy for eligible low-ToT inversion failures. If absent, the inherited default is 5 keV; the audit labels this explicitly.
- `ChipboardID`, when available, must agree across selected files.

Combining more than one acquisition requires a valid start and positive configured duration for each one. Starts must increase in acquisition-number order, and exposures must not overlap. The program does not guess that a continuous stream split into files is equivalent to independent clock resets. Inspect inconsistent metadata rather than falsifying it to bypass validation. A single file may be processed without start/duration metadata, but exposure-dependent diagnostics are then limited. A recorded time span is not a substitute for a known live exposure.

### 3.3 Calibration XML

`core/calibration.py` loads the tags `caliba`, `calibb`, `calibc` and `calibt` as base64-encoded float64 arrays. Values in same-name XML tags are concatenated in document order. The reconstruction expects coefficients covering the 131,072 detector indices. Coefficients are indexed by raw `matrixIdx`, not by a flattened displayed image. Always use the calibration corresponding to the detector, chip ordering and acquisition conditions. The calibration path and SHA-256 hash are recorded for reproducibility.

A valid file structure is not a validation of its coefficients. A correct inverse solution may still give a broad or displaced beam-energy peak if the coefficient values, pixel correspondence, charge collection or experimental conditions are imperfect. This tool does not fit a new calibration or prove that a supplied calibration is appropriate.

### 3.4 Global detector coordinate system

Each chip has 256 × 256 pixels. The assembled detector has width 512, height 256. Global coordinates are zero-based:

- Chip 0: `x = 0…255`, `y = 0…255`.
- Chip 1: `x = 256…511`, `y = 0…255`.

Let `i = matrixIdx`, `chip = i // 65536`, `j = i % 65536`, `v = j // 256`, `u = j % 256`. The implemented mapping is:

| Chip | x | y | Inverse global index |
| --- | --- | --- | --- |
| 0 | v | 255 − u | `256*x + 255 - y` |
| 1 | 511 − v | u | `65536 + 256*(511-x) + y` |

Thus global index 0 maps to (0,255); 65535 maps to (255,0); 65536 maps to (511,0); 131071 maps to (256,255). The orientation accounts for the two chips' different installed rotations. It is not the same as taking the order of displayed image pixels and using it as the calibration coefficient order. The assumed raw-to-XML correspondence remains something to verify with the detector manufacturer for the actual camera. Do not rotate the matrices again simply because the image appears rotated.

Pixel positions are integer detector coordinates, not millimetres, not a subpixel centroid. For a 55 µm pitch, a 4 × 4 ROI comprises 16 pixels and has a nominal active-square dimension of 220 µm by 220 µm, neglecting chip gap and physical edge geometry. The software does not model the detailed sensor gap or a mechanical slit transmission.

### 3.5 ROI JSON format and boundaries

An ROI is a region of interest in assembled detector coordinates. The IFM port loader accepts the existing `IFM port ROIs` version 1 JSON with detector geometry `[512,256]`, a boolean `shared`, and six entries for each of `out` and `in` under `rois`. Each entry is `[x0,x1,y0,y1]` or `null` for an undefined port. Upper bounds are exclusive:

```text
x0 <= x < x1    and    y0 <= y < y1
```

For example, `[114,118,207,211]` accepts x = 114,115,116,117 and y = 207,208,209,210, exactly 16 pixels. In contrast, using 117 and 210 as the exclusive maxima would define a 3 × 3 region. A one-pixel ROI at `(x,y)` is `[x,x+1,y,y+1]`. Do not use inclusive upper bounds in the typed ROI fields. Time and energy cuts, by contrast, have inclusive endpoints for photon selection.

A valid example using the actual nominal IFM ROI geometry supplied with the project workflow is:

```json
{
  "format": "IFM port ROIs",
  "version": 1,
  "geometry": [512, 256],
  "shared": true,
  "rois": {
    "out": [[53,57,209,213], [114,118,207,211], [174,178,205,209],
            [347,351,200,204], [407,411,198,202], [468,472,196,200]],
    "in":  [[53,57,209,213], [114,118,207,211], [174,178,205,209],
            [347,351,200,204], [407,411,198,202], [468,472,196,200]]
  }
}
```

These coordinates are an example for this experiment, not default positions for all interferometers. Create or obtain a validated file for the actual measurement. The loader checks integer coordinates, bounds, nonempty area, exactly six entries per layout, absence of overlaps within each layout, and matching shared definitions. Independent layouts may differ; they are alternative spatial masks on one dataset, not two independent measurements. Loading them does not separate a mixed object-in/out acquisition. The source path and file hash are captured in diagnostics. The spatial spectrum tab also supports arbitrary independent/overlapping user regions without changing this main ROI file.

---

## 4. Scientific reconstruction algorithm

### 4.1 Time reconstruction: why sorting first is incorrect

The coarse ToA counter runs at 40 MHz, i.e. one coarse tick is 25 ns. Its 28-bit modulus is 2^28 = 268,435,456 ticks, giving a rollover period of 6.7108864 s. A later hit can have a smaller raw counter than an earlier hit when the counter wraps. Sorting by the raw wrapped counter would interleave many different physical time intervals and destroy evidence needed to detect rollovers.

`core/clock.py` processes the original packet order independently for each chip. A negative jump greater than half the period in magnitude increments a rollover cycle; a positive jump exceeding half the period is interpreted as a backward readout reorder and decrements the cycle count. The unwrapped coarse count is the raw count plus the accumulated cycles times the modulus. Fine time is subtracted in the inherited convention:

```math
t_{hit}=\frac{q_{unwrapped}-f/16}{40\times10^6}\ \mathrm{s},
```

where q is the unwrapped coarse count and f is FToA. The nominal fine increment is 25/16 = 1.5625 ns. This is the time *digitization interval*, not the measured absolute arrival-time uncertainty. Electronics time walk, sensor drift, induction, pixel-to-pixel offsets, readout ordering and synchronization can all affect the measurement. No time-walk or inter-chip correction is applied.

Once every hit has a reconstructed time, the reader stable-sorts by time using mergesort, carrying ToT and pixel index together. Equal timestamps retain original relative order. In contiguous mode it clips to `[0, configured duration)` so file closure tails do not overlap the next block. Wall-clock mode retains the reader's valid time stream without that contiguous clipping rule. Warnings identify sparse timing intervals (>0.5 s), unexpected final cycle counts, net negative cycles, or an observed span much shorter than the configured duration. Large impossible excursions can cause a hard error. The modulo counter cannot independently reveal an entire missed rollover cycle during a silent interval. Warnings must be inspected rather than treated as proof of a corrected clock.

### 4.2 Per-pixel ToT-to-energy calibration

ToT is a digitized pulse duration, not an energy unit. For each eligible hit, the program evaluates the inverse of that pixel's calibration curve:

```math
T(E)=aE+b-\frac{c}{E-t_c},
```

where T is the raw ToT count, E is energy in keV, and a, b, c, t_c are the pixel-specific coefficients. The subscript on t_c distinguishes the calibration asymptote from arrival time. Its units are keV; it is not automatically the detector threshold. Multiplying by `(E − t_c)` yields

```math
aE^2+(b-at_c-T)E+(Tt_c-bt_c-c)=0.
```

Define `A = a`, `B = b - a*t_c - T`, `C = T*t_c - b*t_c - c`, and `D = B^2 - 4*A*C`. For nonzero A and an eligible nonnegative discriminant, the candidate solutions are

```math
E_{\pm}=\frac{-B\pm\sqrt{D}}{2A}.
```

A candidate is admissible in this implementation if finite and strictly greater than `max(0,t_c)`. For a positive a the solver prefers the plus-square-root branch if admissible, otherwise the other admissible branch. For negative a the retained legacy rule also takes the first admissible candidate in plus/minus order. Zero a, nonpositive ToT, or failure to obtain an admissible finite root produce an unusable calibration. If c = 0, the original forward model is linear away from its formal pole; multiplying by `(E − t_c)` can introduce an extraneous solution at the pole. The strict admissibility criterion excludes equality to that pole. These are numerical rules, not a guarantee of physical calibration accuracy.

A separate audit evaluates eligible coefficient/root conditions for diagnostic counts without changing the solver decision. Two positive roots do not mean two physically admissible roots. Two identical admissible roots (D = 0) do not mean two distinct alternatives. See Section 6 for the displayed counts and denominators.

**Why calibrate hits before summing?** Different pixels have different coefficients, and the response is nonlinear near threshold. The correct implemented quantity is `sum(E_i(T_i))`, not `E(sum(T_i))` and not a single calibration curve evaluated on a sum of ToT values. The latter would bias a multipixel cluster even if all of its hits came from one photon.

### 4.3 Low-ToT threshold fallback and incomplete energy

The inherited optional fallback assigns the nominal metadata threshold to a hit when the inverse failed, the raw ToT is positive and at most 15 counts, the pixel has valid geometry and nonzero a, and fallback is enabled with a positive threshold. This is an explicit approximation for low-energy skirt pixels, not an independent energy measurement. It can create artificial concentrations at the threshold. It cannot recover signals that did not cross the hardware threshold and therefore never appeared in the file.

A successful inverse yielding energy below the metadata threshold is counted but not automatically clamped by this audit. A hit for which neither inversion nor fallback supplies energy is marked unusable. Clustering still sees eligible geometry and timestamps; the cluster's energy sum uses usable constituent energies, or NaN if none is usable. `bad_energy_pixels` counts unresolved constituent hits. A finite partial sum with a nonzero bad count is *not* a fully calibrated photon. The main QC spectra and export exclude all such clusters. Some all-cluster diagnostics retain them in count/rate populations so that the exclusions remain visible.

Per-hit calibration and energy summation use float64 numerical values. Near 20–30 keV the representable spacing is of order 10^-15 keV, but this does not imply a physical resolution of that size. Discrete ToT counts, calibration uncertainty, charge transport and threshold effects govern the physically meaningful precision. Exact numerical ties are possible; near-equal energies also warrant a sensitivity test.

### 4.4 Charge-sharing cluster construction

`core/charge_sharing.py` reconstructs clusters using the original compiled, queue-based search. The following describes the algorithm as implemented, rather than an idealized connected-component algorithm without constraints:

1. Start at the earliest unassigned hit of valid geometry in a chronologically sorted acquisition; mark it assigned and place it in the cluster queue.
2. Take one member from the queue. Search both backward and forward through sorted times until the absolute time difference exceeds the selected link window w.
3. A candidate may join if not already assigned, of valid geometry, on the same chip, and located in the eight-neighbor (including diagonal) neighborhood of the current hit. Formally, `abs(dx) <= 1`, `abs(dy) <= 1`, and the candidate is not at exactly the same pixel as the current hit.
4. Before adding, test the resulting cluster-wide span. If `max(t) - min(t)` would exceed the maximum cluster span S, reject that proposed link and count a span rejection.
5. Add an accepted candidate to the queue, update the earliest/latest timestamps, and repeat until no queued member remains to be examined.
6. Finalize the cluster; move to the next unassigned seed. The worker wrapper can split work at sufficiently large time gaps that cannot contain a permitted link. Aggregate worker results and diagnostics in acquisition order.

The link window w and maximum span S are distinct. A chain of adjacent hits may have total span greater than w while still having every link within w; S prevents an indefinitely growing time chain. For example, hits at 0, 100 and 200 ns on neighboring pixels could be joined through two 100 ns links using w = 150 ns and S = 250 ns. If S were 150 ns, the final member could be rejected even though the local link is allowed. Because the span constraint and traversal order influence assignments, do not interpret the algorithm as a general, order-independent optimal photon decomposition.

Same-pixel hits are not directly linked, but separate hits at the same physical location can join a cluster through another adjacent member. Thus a cluster size is the number of **constituent hit records**, not necessarily the number of distinct pixels. Clustering never crosses an acquisition boundary or a chip boundary. There is no subpixel localization and no separate pile-up deconvolution.

### 4.5 Event energy, position and timestamp

For each finalized cluster C:

- Reconstructed energy is the sum of calibrated/assigned constituent energies. Export requires every constituent to have usable energy.
- Representative position is the `(x,y)` of the **largest individual usable calibrated hit energy**, not the largest raw ToT, not a charge centroid, and not the earliest hit. A 6 keV hit adjacent to a 17 keV hit yields one 23 keV event at the 17 keV pixel.
- If several hit energies equal the maximum exactly, the first maximum encountered during queue traversal wins, because replacement uses a strictly greater comparison. This is deterministic, not evidence that the chosen pixel is the true interaction location. It need not be the earliest of the tied hits. If no energy is usable, seed coordinates remain, and energy is NaN.
- Reconstructed timestamp is the earliest constituent ToA. This need not be the ToA of the representative pixel.
- Cluster size, summed raw ToT, unresolved-energy count, span in ns and representative chip are retained as legacy fields. The span is latest minus earliest timestamp and is not an estimate of absolute jitter.

Example with unequal energy:

```text
Pixel (114,208):  6 keV, t = 105 ns
Pixel (115,208): 17 keV, t = 100 ns
Cluster: (115,208), 23 keV, t = 100 ns, size = 2, span = 5 ns
```

If the 6 keV hit instead arrives first, the reconstructed position stays `(115,208)` while the timestamp changes to the earliest time. If both energies equal 11.5 keV, total energy is still 23 keV but either coordinate is a plausible candidate under exact-energy equality. The localization diagnostic quantifies such cases without changing the winner.

### 4.6 Acquisition alignment and final event stream

`core/reconstruction.py` performs clock recovery and clustering separately in each selected file. Only after file-local clustering is finished does it add the file's alignment offset to photon timestamps. The two supported alignment modes are:

- **Contiguous 300 s blocks:** offsets accumulate the actual configured durations of the selected files. The label is historical; the code uses metadata durations rather than hardcoding 300 s. Selected exposures are packed together, so an unselected file or inter-file pause is not represented as a time gap. This is an active-exposure timeline, not absolute wall time.
- **Wall-clock (.info):** offsets are relative to the first selected acquisition's metadata start time. Actual metadata gaps are retained; this is still a relative timeline, not a UTC timestamp for every photon. It does not establish true inter-chip synchronization.

Finally, all nine photon arrays and the acquisition index are concatenated. If necessary, a stable chronological sort is applied to every column in synchrony. In-memory `ProcessedData` also holds file metadata, active interval starts/ends, calibration hash, reconstruction timings, neighboring-pixel histograms and optional diagnostic accumulators. The last hit timestamp and active acquisition duration are different concepts; for an unknown configured duration, some plotting bounds may use recorded timestamps, but occupancy and modeled rate routines do not treat those as known exposure.

### 4.7 Production reconstruction versus observers

Optional timing and localization observers run only after a cluster is finalized. They inspect constituent information while available, aggregate counts, and leave the cluster decision and production arrays unchanged. Sparse alternative ROI-category records can be retained for occupancy sensitivity; they are not an additional photon population. Post-reconstruction diagnostics use the in-memory arrays, or explicitly reread the raw acquisition for a controlled alternative reconstruction or raw-hit test. These distinct operations explain why some changes require reprocessing and others do not.

---

## 5. Using the application and sidebar

The main window consists of a scrollable left-hand control panel and a right-hand workspace with thirteen main tabs. Drag the central splitter to allocate more space to either side. The tab bar has scroll buttons, so tabs that are not immediately visible are not necessarily missing. The photon-timing diagnostic viewer is a separate window opened from the sidebar.

### 5.1 Workspace reference

| Main tab (in displayed order) | Main question answered | Data source |
| --- | --- | --- |
| Energy spectrum | Does the reconstructed energy distribution make sense, including rare cluster sizes? | Nominal reconstructed events, current QC cuts |
| Photon timeline | Is the accepted count rate stable through the acquisition? | Nominal events, current QC cuts |
| Adjacent-pixel time-walk | What time differences occur between adjacent raw hits; is the link window reasonable? | Stored all-hit distribution or raw pairs in selected regions and times |
| Detector image | Where are accepted photons localized, and which physical pixels record hits? | Reconstructed events with QC cuts or original T3P hits with the preview time cut |
| Photon-Pair Timing and Resolution | Which pairs survive reconstruction, how does signed inter-port g² behave and how stable is output D? | Nominal clusters, refreshed time interval, optional energy selection and independent-arrival reference |
| Spatial Energy Spectra | Are spectral shapes and cluster multiplicities different in particular pixels or ports? | Nominal representative positions; independent spectrum range |
| Localization Diagnostics | How often do distinct pixels have competing maximum energies? | Optional captured constituent information |
| IFM Port Diagnostics | Could localization ambiguity change port membership or port counts? | Optional captured constituents and ROI geometry |
| Port Occupancy Sensitivity | Does uncertain port membership change detected photon-number statistics? | Captured sparse alternatives plus nominal event times |
| PNR Validation | Are there high-energy/long-span clusters or locally elevated coincidence risk? | Nominal events and optional repeated-hit capture |
| Charge Window Sensitivity | Do counts, energies and occupancy change when the link window changes? | Controlled raw reconstruction sweep |
| Dead Time and Local Flux | How heavily are individual pixels loaded, and what does a recovery model predict? | Original raw pixel-hit stream and separate representative-photon comparisons |
| ROI Size Sensitivity | How sensitive are accepted flux and occupancy to the software-defined aperture size? | Nominal reruns with alternative ROI capture |

### 5.2 Sidebar: 1 · Input files

**Choose T3P files…** selects an explicit subset; **Choose all T3P in folder…** selects all T3P files directly in that folder. Neither recurses through a tree. The selected-file label lists the actual processing order. The selection summary helps verify whether you accidentally included an unwanted acquisition. **Choose calibration XML…** selects the coefficient file. Changing the input files or calibration invalidates the current reconstructed dataset and its cached plots. It does not mutate the raw files.

### 5.3 Sidebar: 2 · Reconstruction

| Control | Inherited default | Effect |
| --- | --- | --- |
| Dataset label | `Bomb Out` (may be replaced by folder name at selection) | Descriptive label and suggested export filename, not a physics state classifier. |
| Charge window (ns) | 150 | Maximum allowed absolute difference for an adjacent-hit link; controls merging/splitting. |
| Maximum span (ns) | 250 | Maximum earliest-to-latest time range of an accepted cluster; must be at least the link window. |
| Acquisition alignment | Contiguous 300 s blocks | Choose active-exposure or metadata wall-clock offsets (Section 4.6). |
| Use .info threshold for low-ToT skirt pixels | Checked | Enables the inherited fallback for eligible failed inversions. |
| CPU workers | Auto, unless launch argument specifies a budget | Number/budget of CPU workers, not GPU selection. |

All reconstruction choices apply when you next click **Reconstruct photons**. Editing the field after a run does not retroactively reconstruct the existing photon events. Do not infer the effective settings from an edited input box; check the dataset summary and output provenance. The optional sensitivity sweeps inherit the settings of the actual nominal data in memory, not just whatever new values are currently typed. Choose a positive link window and a maximum span no shorter than that link window.

The link window is not the photon-statistics integration window. A 190 ns charge-sharing window can coexist with 20 ns occupancy bins because charge sharing additionally requires spatial adjacency. Independent photons in separated spatial footprints can be distinguished even if their ToAs fall in the same short integration bin. Conversely, a pair of independent photons with overlapping footprints can be merged even when their true times are separated by more than one occupancy bin. The window-sensitivity and merging tools investigate this risk.

### 5.4 Sidebar: 3 · Preview & export selection

| Control | Default | What is changed |
| --- | --- | --- |
| Start time (s) | 0 | Inclusive lower bound on aligned reconstructed photon ToA. |
| End time (s) | 1200 | Inclusive upper bound; may be automatically replaced on reconstruction when capture is not enabled. |
| Timeline bin (s) | 1 | Displayed photon timeline histogram width; not a clustering or quantum occupancy window. |
| Energy min (keV) | 0 | Inclusive lower bound on summed cluster energy. |
| Energy max (keV) | 60 | Inclusive upper bound on summed cluster energy. |
| Spectrum bin (keV) | 0.3333333333 | Energy histogram width, independent of energy resolution and ToT digitization. |
| Time-walk bin (ns) | 2 | Display bin width for the precomputed raw-neighbor time-difference histogram. |

These fields define the nominal QC and HDF5 selection. Photon eligibility is

```text
start <= ToA <= end
and energy is finite
and bad_energy_pixels == 0
and energy_min <= energy <= energy_max.
```

A successful threshold fallback counts as usable in this logic. The main QC export selection has no port ROI filter: it includes eligible events across the assembled detector. The downstream program selects the ports. Displaying only one cluster size or spatial region also does not change the HDF5 export.

Click **Refresh all QC plots** after edits. The four ordinary QC plots are updated, the exact-size table is recomputed, and the current context is propagated to diagnostic tabs. The HDF5 and consolidated QA export actions read current sidebar fields even if the displayed preview has not been refreshed, so always refresh first to avoid comparing old plots with new export selections. Captured timing/localization data do not become recomputed by refreshing.

Time and energy endpoints are inclusive for event selection, whereas histogram bins are conventionally left-closed/right-open except for the last energy bin. The main energy and stored time-walk plots allow up to 10,000 bins; the final bin can be shorter if the requested width does not divide the range evenly. Timeline bins use the timeline's own histogram construction. Counts per bin are not automatically converted to counts per second or counts per keV. To compare spectra acquired with different bin widths, use compatible binning or normalize explicitly.

If neither timing nor localization capture is present, a newly reconstructed contiguous dataset uses the active-window end for the initial preview, and wall-clock mode uses recorded event endpoints. Subsequent ordinary preview bounds are clipped to the available plot bounds. When optional capture is enabled, its frozen time/energy cuts are retained. Enter your intended time interval before reconstruction if captured diagnostics must describe that exact selection.

The **Raw physical pixel hits** view in **Detector image** follows the refreshed time bounds with an exclusive upper endpoint. The reconstructed-energy controls have no effect on that view. Check its displayed interval and active duration before comparing rates (Section 10).

### 5.5 Sidebar: 4 · Optional photon timing diagnostics

Check **Capture diagnostics during reconstruction** before running if you want within-cluster timing analysis. The following settings are frozen with the result:

| Setting | Default | Purpose |
| --- | --- | --- |
| Pixel-energy edges | `0:60:2` | Edges of energy bins for constituent-hit energy versus relative delay. Accepts `start:stop:step` with an integral number of intervals or a comma-separated list of increasing edges. |
| Histogram step (ns) | 1.5625 | Timing quantization used in aggregate distributions; not a new detector timing resolution. |
| Min clusters per bin | 100 | Minimum independent contributing clusters required before displaying percentile summaries for a pixel-energy bin. |

The implementation allows 1–256 energy bins, positive finite timing step and no more than 4096 positive span bins; minimum cluster count must be at least 2. More bins can give finer plots but reduce counts per bin and increase capture memory. The before/after populations are captured using the selected time and energy limits. A new timing binning or time/energy cut requires a new reconstruction with capture enabled. **View / save timing diagnostics…** is enabled after a successful capture, and opens the separate timing dialog (Section 11). The application checks for a timing-config mismatch before opening this dialog or exporting HDF5; if it refuses the export, restore the captured settings or reconstruct with the new ones.

### 5.6 Sidebar: 5 · Optional localization diagnostics

Enable **Capture localization diagnostics** before reconstruction when studying maximum-energy position assignment. The controls are:

| Setting | Default | Purpose |
| --- | --- | --- |
| Energy margins (keV) | `0, 0.01, 0.1, 0.25, 0.5, 1` | Exact and near-tie thresholds at which cumulative counts are captured. |
| Margin bin (keV) | 0.05 | Histogram interval for energy differences between competing distinct pixels. |
| Margin histogram max (keV) | 60 | Upper limit of that histogram; overflow is separately recorded. |
| Map threshold (keV) | 0.5 | A single fixed ambiguity threshold used for the position map. |
| Fraction histogram bins | 100 | Number of bins across 0–1 for maximum-energy fraction. |

Threshold zero and the map threshold are automatically included in the captured threshold list. The margin maximum must be a positive integral multiple of bin width, with 1–10,000 bins. Capture stores aggregate arrays (and optional sparse port alternatives), not the raw clusters. A guard limits localization scratch/aggregate allocations to 256 MiB, independently of the timing capture. Reducing excessive bins/workers may help if a guard is reached.

The **Localization Diagnostics** tab can switch captured populations, size groups, log scales and bar-chart thresholds without a reconstruction. Changing the capture thresholds, histogram binning, map threshold, or captured cuts requires reconstruction. If you only want ordinary photon reconstruction, this checkbox can remain off. For scientifically comparable results, select the intended HDF5 energy/time range before capturing.

### 5.7 Sidebar: 6 · Optional IFM port diagnostics

**Load IFM port ROIs JSON…** validates and loads the ROI geometry (Section 3.5) and automatically enables localization capture. **Clear ROI selection** removes the currently loaded definitions from the sidebar; it does not retroactively erase a captured observer result. **Capture sparse alternatives for occupancy sensitivity** is checked by default, and takes effect when an ROI file is loaded and reconstruction is run. Disable it if you only need port count/boundary aggregates. With ROIs loaded, localization capture must remain enabled to run a production reconstruction.

Both object-out and object-in layouts are evaluated on the same data during capture. Choose the layout matching the physical acquisition in each analysis tab. When a different JSON is loaded after reconstruction, the captured port results refer to the old geometry and display a warning. New port-boundary or sparse membership capture requires reconstruction. Other tools, such as spatial spectra and post-reconstruction rate maps, can use newly loaded geometry without reconstructing. Spatial spectrum regions previously added from a JSON are coordinate snapshots and must be removed/re-added to use new definitions.

### 5.8 Sidebar: 7 · Actions

| Action | Actual operation | Effect on nominal event arrays |
| --- | --- | --- |
| Reconstruct photons | Read raw files, unwrap/calibrate/cluster, collect optional observers, create new ProcessedData. | Replaces nominal reconstruction. |
| Use recommended window & re-cluster | Copies the 99.5% knee estimate into the charge-window field and initiates a production reconstruction. Check it is compatible with the maximum span. | Replaces nominal reconstruction; not a harmless plot setting. |
| Refresh all QC plots | Compute preview histograms, exact-size counts, detector map and update other tab contexts. | No cluster changes. |
| Export reconstructed HDF5… | Writes selected nominal events, provenance and compatible QC datasets. | No cluster changes. |
| Export consolidated QA report… | Saves available aggregate diagnostics with current selection comparison. | No cluster changes; no automatic diagnostic reruns. |

Each figure has a **Plot settings…** button beside its toolbar. Set the size in inches, export DPI, titles, axis labels and limits, fonts, legend text and styling, or colorbar options. Multi-panel figures also support panel order and columns. Width and height changes enable a scrollable fixed-size canvas. The settings window moves independently and previews edits as you type. Font controls show point sizes. Editing a panel’s size overrides the figure-wide size for that item. Select **Use figure size** to link it again. **OK** keeps the preview and **Cancel** restores the settings from when you opened the editor. Settings apply to that plot for the current session.

### 5.9 Plot navigation and computational state

The standard Matplotlib navigation toolbar provides Home (reset view), Back/Forward, Pan, Zoom, and Save (figure export). Toolbars do not select an export subset. For map picking, disable toolbar pan/zoom first so clicks reach the region selector. Plots are drawn anew when settings change, and a previous zoom may be reset. Use descriptive labels with correct units; renaming a y-axis to "photons/s" does not numerically divide counts by exposure.

Expensive operations use a shared background worker and status/progress messages. The application allows one such operation at a time; other controls may be disabled while busy. It blocks closing the main window while a task is active rather than offering an unsafe interruption. On failure, inspect the full traceback in the summary box and status bar. Ordinary plot selection and labels are much cheaper than rerunning the raw pipeline. Capture settings, calculation settings and display settings have different lifetimes:

| Change | Required next action |
| --- | --- |
| Source files, calibration, link window, max span, alignment, fallback | Reconstruct nominal photons. |
| Timing/localization capture configuration or captured ROI geometry | Reconstruct to collect new observer data. |
| Main preview cuts or bin widths | Refresh QC; captured observers remain tied to their old configuration. |
| Pair delay bins, regions, acquisition, boundary or population | Calculate again on the relevant panel. Only the raw panel rereads files. |
| Spatial spectrum region, range, bin width | Calculate spatial spectra again. |
| Exact-size checkbox, visible plot curves, display log toggle | Redraw cached plot only. |
| Occupancy port union, captured margin, phase, bin widths | Calculate sensitivity again; no raw rerun. |
| PNR model threshold, bin width, model window or acquisition | Calculate merging diagnostics again. |
| Alternative link windows or ROI sizes | Run respective raw sweep again; nominal output stays unchanged. |
| Dead-time model settings | Reread raw hits through the dedicated dead-time calculation. |

---

## 6. Dataset and selection summary

This text area is the primary numerical audit of the reconstruction and is not just an informational log. It reports full reconstruction results, current QC selection, calibration audit, quadratic-root flags, optional localization counts and file-specific information. Inspect it before trusting plots or exporting data. Most numbers are counts of records or clusters; check the denominator before treating them as percentages.

### 6.1 Reconstruction block

| Quantity | Interpretation and recommended check |
| --- | --- |
| Acquisition alignment | Confirm it is the intended contiguous or wall-clock mode. |
| Raw pixel events | Number of processed raw records after applicable reader clipping, not an incident photon number. |
| Reconstructed photons | Number of nominal clusters, including clusters later excluded by energy validity or cuts. |
| 1-hit / 2-hit / 3+ hits | Legacy summary grouped by constituent records. The Energy spectrum table resolves all exact sizes. |
| Largest cluster | Highest constituent-hit count observed in the dataset. Large clusters may be rare, real extended charge patterns, or suspicious associations; investigate rather than discard automatically. |
| Charge window / maximum span | The actual settings of the in-memory reconstruction. |
| Recommended 99.5% knee | Heuristic derived from adjacent-hit time differences, described in Section 9. |
| Clusters with uncalibrated pixels | Count with unresolved constituent calibration failures; partial energy sums may still be finite but these clusters are not export eligible. |
| Span-rejected links | Number of candidate additions rejected because the resulting cluster would exceed the maximum span. A link is not a unique photon or a unique cluster; do not divide this count by photon count as a measured lost fraction. |
| Raw parsing and clock unwrap | Accumulated parsing/timing work time reported in seconds. |
| Calibration and clustering | Accumulated reconstruction work time; can include optional capture overhead and compilation. |

A difference between raw hit count and reconstructed cluster count is expected and does not directly equal the number of lost photons. For example, 1000 raw hits forming 600 clusters can be consistent with charge sharing, but by itself gives no ground truth for incident multiplicity.

### 6.2 Plot / export selection block

Check time/energy intervals, photons in the time interval, unresolved/invalid energy exclusions, out-of-range exclusions and selected-for-export count. The identity

```text
photons in time window
  = invalid energy exclusions + valid energy outside range + selected photons
```

should hold under the main QC definitions. The summary uses the current refreshed preview; no HDF5 has necessarily been written yet. Time-window counts include clusters whose energy is unusable. Out-of-range counts only include clusters with valid energy. The energy spectrum, photon timeline and detector image use the same final selected photons. The neighboring-pixel time histogram does not use these photon cuts.

### 6.3 Pixel calibration audit (all processed hits)

This audit is independent of the displayed spectrum or the current energy cuts. It is accumulated per acquisition and combined in the summary. Counts refer to **hit records**, not unique detector pixels; an anomalous pixel with many hits can contribute many times.

- **Input records:** raw hits passed to calibration after reader clipping.
- **Skipped geometry / nonpositive ToT:** ineligible records for which no normal inverse attempt is made.
- **Attempted / successful:** inversion attempts and finite usable inverse energies before fallback.
- **Failed:** attempted inversions that did not yield a usable energy. Percentage uses attempted hits.
- **Fallback assigned:** failures for which the optional low-ToT approximation actually assigned the metadata threshold. Percentage also uses attempted hits.
- **Unresolved failures:** failed minus fallback-assigned; these lead to unusable constituent energy.
- **Successful below nominal threshold:** successful inverse values strictly below the recorded/default threshold, not including fallback assignments. Percentage uses successful inversions with a positive nominal threshold available for comparison.

Inversion failure does not necessarily mean a pixel is permanently defective. Check raw ToT, coefficient validity, and the calibration source. Fallback may conceal a failure in the valid-cluster selection; a dataset with substantial fallback usage deserves additional validation. A zero failure count establishes only numerical success, not a correct absolute energy calibration. If every inversion is successful but the beam peak is shifted, investigate coefficient accuracy, sensor charge losses, threshold effects, illumination conditions and raw-to-matrix indexing.

### 6.4 Quadratic root diagnostics (pixel hits)

The following flags can overlap; they are not categories that must add to the number of inversion attempts. The observer evaluates root pairs only for finite coefficients, nonzero a, and finite nonnegative D. Coefficient/failure percentages use inversion attempts; root-pair percentages use evaluated pairs.

| Field | Meaning |
| --- | --- |
| Zero a | Leading coefficient is exactly zero; the inherited quadratic solver does not implement a separate linear inversion for a = 0. |
| Negative a | Nonstandard sign of leading gain coefficient; inspect calibration response instead of assuming normal monotonicity. |
| Nonfinite coefficients | At least one of the needed coefficient values is NaN or infinite. |
| Nonfinite discriminant | Arithmetic yielded an invalid/infinite discriminant. |
| Negative discriminant | No real-valued quadratic roots under the input parameters. |
| Root pairs evaluated | Records eligible for the root-pair audit. |
| Nonfinite root(s) | At least one evaluated solution is not finite. |
| Both roots positive | Both candidate energies exceed zero and are finite. This does not test the pole condition. |
| Both roots admissible | Both candidate energies satisfy E > max(0,t_c) and are finite. |
| Both distinct roots admissible | Two genuinely different admissible energies; warrants investigating inverse ambiguity. |
| Neither root admissible | Neither candidate satisfies the solver's physical-domain rule. |
| Zero discriminant | Repeated quadratic root, not two distinct energies. |

A particularly useful comparison is between `Both roots positive` and `Both distinct roots admissible`. A large positive-root count is not intrinsically a problem when one root lies below the calibration asymptote. Neither admissibility nor the audit can validate a supplied calibration experimentally. If you encounter anomalous rates, inspect the calibration XML and per-pixel curves with an external calibration-analysis tool; do not edit the coefficients merely to suppress the flag.

### 6.5 Per-acquisition checks and captured localization summary

The summary also lists per-acquisition failed/fallback/below-threshold counts, threshold source, attempts/root-pair counts, all coefficient/root flags, and (if captured) all/selected cluster counts, distinct-pixel competitions, exact ties and repeated-pixel clusters. The capture warning tells you when the current preview differs from the captured selection. Review per-file data because a pooled total may hide an outlier acquisition. Clock warnings can arise even when a file produces plausible events; compare configured exposure, final cycles and measured span. Preserve the metadata in the QA report rather than ignoring a warning because the figure looks reasonable.

---

## 7. Energy spectrum

**UI tab:** `Energy spectrum`  
**Plot title by default:** Calibrated Cluster-Energy Spectrum  
**Source:** `analysis/histograms.py`, `analysis/cluster_size_spectra.py`, `ui/cluster_spectrum_controls.py`, `ui/energy_spectrum.py`.

### 7.1 What is plotted?

The x-axis is the reconstructed summed energy E in keV. The y-axis is the number of nominal reconstructed events per energy bin. Every plotted cluster must pass the current time limits, have finite energy and zero unresolved-energy count, and pass the selected energy range. The plot is a histogram of reconstructed photon candidates, not a spectrum of raw individual pixel energies or the original ToT counts.

For a bin B and exact constituent-hit count k,

```math
H_k(B)=\sum_{i\in\mathcal S}\mathbf 1[k_i=k]\mathbf 1[E_i\in B],\quad
H_{\rm total}(B)=\sum_k H_k(B).
```

Here S is the export-eligible population. Every observed exact cluster size has its own curve; a `3+` grouping is no longer imposed on this display. The original grouped HDF5 QC arrays remain for compatibility. The total includes all sizes whether or not their individual curves are visible. The total legend's displayed peak is the center of the bin with maximum count (rounded for display); it is not a fitted Gaussian mean, FWHM, or a precision measurement of the incident beam energy.

### 7.2 Controls and table

The energy-tab splitter separates the plot from a scrollable table. Drag it to display more rows. `Total spectrum` enables/disables the all-size curve independently. `Log counts` uses a logarithmic y-axis when positive counts exist; zero bins cannot appear as finite log values. `Select all sizes` enables every observed size; `Clear all sizes` disables all individual size curves without changing the independent total checkbox. In the first display of a new dataset, total and observed sizes 1, 2 and 3 are enabled; larger sizes are still listed. Each size's color/line style remains stable even if other curves are hidden. More than 18 visible curves suppress the legend to preserve plot area; use the table or show fewer curves for identification.

Every table row is one exact observed size, including nonconsecutive and very rare sizes. There is no artificial maximum-size category. The columns are `Plot / hits`, `Dataset count`, `Dataset %`, `Time-cut count`, `Time-cut %`, `Selected count`, and `Selected %`. The three populations mean:

| Column pair | Numerator | Denominator |
| --- | --- | --- |
| Dataset | All reconstructed clusters of size k | All reconstructed clusters, including invalid energies |
| Time cut | Size k clusters in the inclusive time interval | All clusters in that interval, including invalid energies |
| Selected | Size k clusters passing time, energy and calibration-validity cuts | All clusters passing those cuts |

The summary above the table reports the number of observed sizes and the largest size in each population. A row can have a nonzero dataset count but zero selected count. A blank/dash percentage means undefined due to an empty denominator, not necessarily a measured zero. The table shows the rarity of large clusters even when they have been excluded from the energy selection. Frequencies are calculated against their own populations, not against the total number of raw hit records.

### 7.3 Why this plot matters

If the photon beam is monochromatic, reconstructed energies should have a main response associated with its energy, broadened or distorted by detector response. The peak location and shape help identify calibration issues, charge losses and selection effects. Comparing different cluster sizes helps determine whether charge sharing has been reconstructed consistently. A larger cluster can carry an energy near the single-photon peak, so size alone cannot identify multiplicity. Conversely a high-energy tail can signal possible accidental merging, but it may also contain other effects. The combination of exact-size counts, energy distributions and timing diagnostics is more informative than a total spectrum alone.

For an illustrative monochromatic 26.5 keV beam, a total-energy peak near 23.2 keV would be a shift, not a reason to relabel the photon energy axis or automatically force the peak to 26.5 keV. Examine whether singlets and multiplets peak differently; broadening of all categories may suggest a detector/calibration problem rather than solely an error in the clustering window. Compare against the vendor's software and known independent calibration where available. This software does not fit the peak automatically or derive an energy-resolution value from the bin width.

### 7.4 Practical analysis examples

1. Set energy bounds to 0–60 keV or a broader appropriate range and refresh. Show total and sizes 1, 2 and 3 first. Note whether the main peak is common to all categories.
2. Turn on log counts and enable individual large sizes. Use the rarity table to determine whether a feature is supported by many events or only a handful.
3. Compare the largest dataset size with the largest export-selected size. If the largest cluster disappears after a 20–26 keV cut, it is excluded by the selection or validity requirement, not erased from the original reconstruction.
4. If all large sizes seem absent from the plotted spectrum, inspect their selected counts. Widen the main energy range and refresh, or use Spatial Energy Spectra with its independent range. If timing capture must match the final export selection, restore the captured cuts or reconstruct before export.
5. To investigate one port, go to the spatial tab; the main Energy spectrum tab is a whole-detector view.

Use bin widths appropriate for statistics. Too fine a binning produces sparse spikes and apparent features; too coarse hides genuine structure. A log-count spectrum reveals rare tails but does not make them statistically significant. Record the actual bin edges and selected population for comparisons, and retain the absolute counts alongside normalized plots.

---

## 8. Photon timeline

**UI tab:** `Photon timeline`  
**Default plot title:** Selected-Photon Flux  
**Data:** same export-eligible events as the energy spectrum.

The x-axis is aligned ToA in seconds, and the y-axis is a count per timeline bin. With the default one-second bin and complete active intervals, counts are numerically comparable to counts/s, but the axis remains counts per bin. At other bin widths, in a gap, or in partial acquisition bins, the exposure represented by a bin can differ. Red dashed vertical lines indicate starts of subsequent selected acquisition blocks within the plotted range.

This plot is useful for identifying beam interruptions, changes in illumination, detector instability, selection drift or artifacts near acquisition boundaries. It is not a detector dead-time estimate and not a nanosecond photon-number occupancy plot. The timeline uses the currently selected energy and time cuts across the detector, not a particular port.

For constant illumination, the count per complete bin should be reasonably stationary apart from fluctuations. A sharp discontinuity at a file boundary may reflect a real beam change, an alignment or metadata issue, or a selection difference. Wall-clock mode preserves inter-acquisition gaps; a region of zero counts in such a gap is not evidence that the active detector detected zero photons. Contiguous mode concatenates selected exposures, hiding physical pauses by design. Compare file-specific reports when assessing stability.

Suggested usage: start with 1 s bins for a 300 s acquisition; zoom around anomalous features; use smaller bins to examine temporal changes on a shorter scale and larger bins to average slow fluctuations. A nominal nanosecond-sized timeline bin over hundreds of seconds would be inappropriate and potentially exhaust memory; use the sparse occupancy diagnostics for that purpose. If the main timeline contains an apparent spike, inspect detector image, energy spectrum, individual acquisition data and metadata before concluding a change in photon flux. If you want a time-selected export, enter the verified interval in the sidebar rather than relying on a zoomed display.

---

## 9. Adjacent-pixel time-walk

**UI tab:** `Adjacent-pixel time-walk`  
**Default plot title:** Adjacent-Pixel Time-Walk Distribution  
**Source:** `analysis/timing_diagnostics.py::_compute_neighbor_dt_histogram`, `estimate_recommended_charge_window_ns`, and `analysis/histograms.py::rebin_neighbor_dt_histogram`.

### 9.1 Raw pair distribution

**Stored · full detector, all times** retains the original view. For a restricted interval, port or longer delay use [Spatial / time selection](#94-spatial--time-selection).

For every valid-geometry raw hit i in chronological order, the code considers subsequent hits j within 500 ns. It counts a pair if the hits are on the same chip, occupy distinct adjacent physical pixels (including diagonals), and have a nonnegative time difference `t_j − t_i`. This is a distribution of *all qualifying raw adjacent pairs* before classifying them as one photon or two. Each chronological pair is counted once; one hit can belong to multiple pairs. Same-pixel pairs and cross-chip pairs are excluded. The calculation is per acquisition, with the same reader clipping used for reconstruction. The stored distribution is pooled over the processed acquisitions and is independent of later photon time/energy cuts. It can include raw hits with unsuccessful energy calibration.

The x-axis is nonnegative neighbor time difference (ns) from 0 to 500. The y-axis is adjacent pairs per bin, displayed logarithmically when there are positive counts. The program retains the legacy 2 ns counts and a fine grid of 1.5625 ns timing ticks. Changing `Time-walk bin (ns)` rebins those stored fine-grid counts (or the legacy histogram centers in the compatibility path), rather than rereading raw hits. Fine display bins cannot improve the intrinsic time digitization or physical resolution. Exact boundaries at a histogram edge may be affected by finite timestamp arithmetic.

Charge-sharing hits often form a correlated excess of short time differences, while independent accidental adjacent coincidences can contribute a broader population. This motivates using the distribution to choose a clustering link window. However, the excess need not be exclusively one-photon charge sharing, and the accidental contribution need not be flat for a bunched or changing source. The plot's historical name "time-walk" should not be interpreted as a direct measurement of electronic time walk alone.

### 9.2 Red and green vertical markers

The solid red line identifies the actual active charge-sharing link window. The dashed green line identifies a **heuristic 99.5% knee**, calculated from the original 2 ns histogram as follows:

1. Compute bin centers and take the median count per bin for centers at or above 350 ns as an estimated accidental floor.
2. Subtract that floor, clipping each bin's excess at zero.
3. Consider the signal region with centers at or below 350 ns. Compute the cumulative excess divided by the total excess in that region.
4. Take the upper edge of the first bin at which the cumulative fraction reaches 0.995.
5. Round upward to the nearest 5 ns and clamp to the inherited [80,260] ns range.
6. If fewer than 50 total pairs or insufficient excess (at most 25) are available, return the default 150 ns recommendation.

The result is an estimate of a useful link window under the tail-floor approximation, not a 99.5% confidence interval, a detector time resolution, or a statement that 99.5% of photons have been reconstructed correctly. Changing the display rebin width does not recompute the inherited knee. A different flux or sensor can change the appropriate link window; the clamped range is an inherited CdTe-oriented heuristic, not a universal physical bound. The maximum cluster span can also limit the resulting clusters. If the suggested window exceeds your configured span, adjust only after a reasoned comparison; the production reconstruction requires `window <= span`.

### 9.3 How to use it scientifically

Compare the active window with the location of the short-delay excess and long-delay tail. A short window may split valid late charge-sharing hits; a long window may admit additional accidental adjacent pairs. The **Charge Window Sensitivity** tab tests these effects by rerunning the actual algorithm. This is stronger than choosing a cutoff by visual inspection alone. The optional **Photon Timing Diagnostics** dialog provides information conditioned on completed clusters, and **Dead Time and Local Flux** studies *same*-pixel successive hits, a different population. Use all three when investigating timing and multiplicity. Never substitute the green knee value for the shortest usable photon-statistics bin.

### 9.4 Spatial / time selection

Bright pixels and weakly illuminated output ports can have very different pair backgrounds even when the detector-average rate is small. Raw neighbor pairs probe the recorded signals that could enter a charge-sharing link. A separate photon-pair measurement probes which distinct reconstructed events remain. Neither measurement relies on eligibility for a modeled dead-time loss estimate. These diagnostics make no change to reconstruction, selection, the recommendation, dead-time eligibility or HDF5.

1. Reconstruct the intended files. Review clock warnings and the actual link window and maximum span in the summary. Set the sidebar time and energy ranges and click **Refresh all QC plots**. Both pair panels use the **last refreshed** time interval with inclusive endpoints for both members, in the aligned timeline. Choose all processed acquisitions or one file. Even for contiguous alignment the scan restarts at each file.
2. For port comparisons load the existing IFM ROI JSON from the sidebar. It can be loaded after reconstruction for these scans. Choose **Object Out** or **Object In** to match the physical acquisition. Independent layouts require an explicit choice. Shared layouts have identical bounds. A layout selects coordinates, never files by name. Keep different physical configurations separate. A new layout or ROI file resets region checks.
3. Open **Adjacent-pixel time-walk → Spatial / time selection**. Check **Entire detector**, individual ports, a preset union (P2 + 5, P2–6 or P1–6), or type `x0,x1,y0,y1` and click **Add ROI**. Section 3.5 gives the half-open coordinate convention. A preset appears only if all its ports exist. Use **Uncheck all** before selecting a restricted union. Repeatedly adding rectangles supports comparisons and overlapping areas.
4. Choose **Separate distributions**, **Checked union only** or **Separate + union**. A union is a Boolean mask. Each hit has a single membership in it even where rectangles overlap. Two comparison curves can share pairs. Adding their counts generally gives the wrong union. Up to 32 output regions can be scanned in one pass.
5. Choose **Both hits inside ROI** to require both endpoints in that region, including endpoints in different rectangles of one union. **At least one hit inside ROI** also accepts adjacent pairs crossing the boundary. A pair with both hits inside still counts once. Both hits always satisfy the time cut. Region rates count hits inside the region even when an outside partner contributes a pair.
6. Set **Bin width (ns)** and **Max delay (ns)** on this panel, then **Calculate raw pairs**. The sidebar time-walk bin controls only the stored view. Compare shapes with the unit-area option and inspect counts before interpreting tails. Toggle the active and recommended markers independently. Both come from the processed dataset. The green knee remains the original global recommendation even for a single port, a restricted interval or one file from a pooled reconstruction.

This calculation rereads the original physical hits using the same decoding, clock unwrapping, chronological sort, chip orientation and mode-dependent clipping as production. It accepts all valid-geometry hits regardless of calibration and never uses the photon-energy cut. Only distinct same-chip eight-neighbors qualify. The file order, metadata, sizes and stability during analysis are checked. A historical checksum of the raw input is unavailable, so separately preserve the original files. For comparison with the stored plot select all files, times covering all processed hits, the entire detector and 500 ns at the same display bin width. In wall-clock mode check the time bounds carefully because a final raw hit may occur after the last reconstructed timestamp.

### 9.5 Photon-Pair Timing and Resolution

Open **Photon-Pair Timing and Resolution** after refreshing QC. No extra reconstruction observer is required. Check the regions as above, leaving **Entire detector** unchecked for a restricted selection. The photon panel always takes their union and requires **both representative pixels** inside. A single custom rectangle can span several ports or the chip seam. Port labels always come from the selected JSON layout. Custom rectangles do not redefine which ports participate in C, D or F.

The inputs are distinct finalized clusters with their unchanged earliest constituent ToAs and nominal representative coordinates. Choose a population and click **Calculate photon pairs**.

| Choice | Eligibility within the time and spatial selection |
| --- | --- |
| Current energy selection | The existing inclusive energy mask, finite summed energy and zero unresolved constituents. Use the refreshed bounds shown above the plot. |
| All clusters (incl. invalid energy) | Every reconstructed candidate, as in PNR Validation, including unresolved or nonfinite energies. A cluster without valid constituent energies retains the original seed position. |
| Valid only, no energy range | Finite summed energy and zero unresolved constituents. Compare with the previous options to separate energy validity from the numerical cut. |

Successful threshold fallback remains usable as in the main application. The **Counts and interpretation** view distinguishes invalid clusters from valid clusters outside the range. There is no extra veto for span, size, proximity, ambiguity, occupancy, busy history or inferred losses.

| Curve | Spatial predicate within the selected population |
| --- | --- |
| A | Identical representative pixel, two distinct clusters. |
| B | Distinct pixels on one chip with both coordinate differences at most one, including diagonals. |
| C | Distinct pixels sharing a defined port and failing B. |
| D | Different defined ports on the same chip. |
| E | Different chips, with or without port membership. The seam is never a B link. |
| F | One representative in P2 and the other in P5, either temporal order, regardless of chip. |
| G | Every distinct pair, including those outside defined ports if selected. |

A, B and C are mutually exclusive. D and E are mutually exclusive. B can overlap D for touching port apertures. C can overlap E if a port straddles the seam. F falls within D or E. G includes every class. A–F are neither additive nor guaranteed to cover G. Missing port definitions make the corresponding categories unavailable. For example, F requires defined P2 and P5, while selecting only P2 with both ports defined gives zero F pairs by construction. For the interfering outputs choose the P2 + 5 union and show F. These separated spots cannot be joined by a direct local adjacency link. **Relative cross-chip synchronization is not independently validated by this application.** A shift or broadening in E or cross-chip F can reflect clock alignment.

### 9.6 Counting, binning and display

For each acquisition enumerate all indices `i < j` in chronological order with qualifying endpoints. For Δt = tⱼ − tᵢ ≥ 0, increment every applicable series once. Three events in the delay range give three pairs including the outer pair. Two different events with the same timestamp give one zero-delay pair. This differs from consecutive same-pixel gaps, occupancy in fixed time bins and timing differences within a single cluster.

The scan rounds differences to the nearest native tick (1.5625 ns) to remove floating subtraction noise from stored seconds. Timestamps are never rewritten. Photon bins cover `[a,b)` with the maximum excluded. Raw bins include the final upper edge as in the stored histogram. At the original 500 ns raw maximum the original floating-point comparison is applied **before** rounding so a nominal edge pair has the same inclusion as the original calculation. Noncommensurate bin widths can distribute unequal numbers of ticks per bin. Sub-tick bins can be structurally empty. A short final bin is allowed. The selected scans accept up to 20,000 bins and a maximum of 1 ms.

- **Pair counts** gives absolute counts in each delay bin. Use the exact zero-delay totals in the legend or export when a wide first bin also includes positive delays. Both linear and logarithmic delay use positive bin centers, keeping the first bin visible. A logarithmic ordinate cannot show zero counts. Switch to linear y to inspect them.
- **Unit-area density** gives `C_k / (sum_j C_j × bin_width_k_ns)` separately for each series over the calculated range, independent of zoom. The integral is one. Empty distributions have no density. An overlaid reference is normalized by its own sum. This compares shapes, discards absolute rate information and gives neither a pair probability per photon nor detector efficiency.
- **Observed / Poisson** uses the raw count ratio below. **Overlay independent Poisson** adds dashed expectations in the first two modes. **Visible curves**, axis toggles, normalization, reference lines and **Plot settings…** redraw the cached histograms. Set the plot editor scales to Auto to follow panel toggles. The photon plot can mark the actual link window, actual maximum span and a user reference such as 20 ns. These lines carry no automatic resolution claim.

### 9.7 Independent-arrival reference for photon pairs

For each acquisition separately, intersect its configured active interval with the refreshed time cut. Use the length T in seconds, excluding gaps. Estimate each observed representative-pixel rate rₚ = Nₚ/T from the selected population. Use zero rates for unselected pixels. For a symmetric category S compute the ordered rate product

```text
K_S = sum over pixels p,q of 1[S(p,q)] r_p r_q .
```

A uses the sum of squared pixel rates. B uses each pixel rate times its same-chip eight-neighbor rate sum. C uses the within-port rate remaining after removing the same pixel and its within-port neighbors. D sums products of different port rates within each chip. E uses twice the product of chip rates, F twice the product of P2 and P5 rates, and G the squared total selected rate. The code uses maps and sums, avoiding a matrix of pixel pairs. Both temporal orders are possible for different locations. Each measured unordered event pair is counted only once.

For continuous homogeneous arrivals and `0 ≤ a < b ≤ T` in seconds the expected count would be `K_S [T(b−a) − (b²−a²)/2]`. At short delays the leading cross-port term is `2 R_A R_B T (b−a)`. The application uses a **discrete** version so that the first bin, finite gate and quantization agree. Model the selected gate starting on a slot boundary with n full slots of width h = 1.5625 ns expressed in seconds and a final remainder f, so T = nh + f. For lag k ticks the slot exposure W in seconds squared is

```text
W(0) = (n h² + f²) / 2
W(k) = (n − k) h² + h f       for 1 ≤ k ≤ n
W(k) = 0                       for k > n
expected_S[bin] = sum over files of K_S × sum of W(k) for k h in the bin
G_obs[bin] = measured_S[bin] / expected_S[bin]   when expected_S[bin] > 0
```

At positive lag each earlier slot pairs with a later one. At zero lag halving avoids double counting and uses the Poisson expectation of distinct same-slot pairs. Summing all lags gives T²/2. The model assumes an ideal tick grid anchored at the start of the selected interval. The exact phase of a partial edge slot is an approximation. Rates are fitted from these same observations, with no finite-sample bias correction. Sparse classes and small expected counts can give very noisy ratios. The comparison does not supply independent error bars.

A file with no overlapping time and no selected observations adds zero exposure. Missing configured duration, inconsistent out-of-exposure observations, or no usable positive exposure disable the pooled comparison. Measured counts remain available. Inspect the file warnings and verify that the configured gate corresponds to genuine acquisition time. The software never infers live exposure from the last event or corrects it for dead time. Undefined ratios are omitted from the curve and written as null in JSON or empty fields in CSV.

### 9.8 Suggested comparisons and interpretation

The following are **illustrative hypotheses, not experimental findings**. For the 26.5 keV example, begin with one verified acquisition and the intended 13–32 keV selection. Check the actual reconstruction settings. Start with 1.5625 ns bins, 500 ns for raw hits and 1,000 ns for photons, linear delay and log counts. Inspect the first 100 ns with linear counts too. For a longer comparison try 20,000 ns with 15.625 or 31.25 ns bins and log delay. Keep identical bin edges when comparing ports. Examine raw counts before drawing conclusions from normalized curves or ratios. Repeat by acquisition before pooling.

- A deficit in A at short delays could reflect physical pixel recovery or other missed electronic responses. Compare same-pixel raw gaps and busy diagnostics. Loss-model ineligibility does not invalidate recorded hits.
- A deficit in B near the active link window relative to C could reflect algorithmic merging. An adjacent signal can become a constituent of an existing cluster. The maximum span constrains multi-link chains. Neither marker is a universal pair-resolution limit for distant spots. Test sensitivity with the existing window sweep.
- A difference between Port 1 and Ports 2 or 5 could reflect local flux, position within a small aperture, charge footprints or a different accidental background. Compare both raw boundary rules and check absolute rates. Use the P2–6 union to examine behavior away from the bright port.
- If same-chip and cross-chip delays differ, check synchronization and source structure before assigning the difference to reconstruction. Bunch patterns, flux fluctuations and trigger or timing effects can violate independent homogeneous arrivals.
- If a feature changes with the energy selection, inspect validity separately and compare spatial energy spectra for possible summed or incomplete deposits.

The ToA increment specifies digitization. It does not establish that two photons a tick apart can be resolved. Electronic losses may leave no records, and reconstruction can merge or split recorded footprints. Observed/Poisson compares reconstructed observations to an observed-rate model. It cannot identify the true incident multiphoton probability, independently measure an incident correlation function or provide a multiplicative efficiency correction.

### 9.9 Performance and independent export

The two **Calculate** buttons use the shared background worker. A compiled backward search stops at the delay horizon, carries the active tail across 500,000-input chunks and updates 64-bit aggregate counters directly. It resets between files. Memory for the pair search scales with the chunk, active tail, detector maps and bins. The raw pass additionally needs the normal reader and sort memory for one file at a time. Time grows with candidate pairs and can become large at high rates or long horizons. Check the status bar. **Cancel** takes effect between reads or scan blocks and discards the partial report. An ongoing raw read, sort or initial compilation may have to finish first.

Use the toolbar **Save** for the visible figure and **Plot settings…** for labels, styling, scales, dimensions, resolution and other export settings. For numerical analysis choose **Save all series · JSON / CSV…** in the selected raw or photon panel. Save each configuration before changing analysis inputs. Both formats include all calculated series, even hidden ones. JSON includes the bin edges and arrays in one document. CSV has one compact JSON metadata comment followed by a header and one row per available series and bin. Parse it with the Python standard library.

```python
import csv
import json

with open("photon_pairs.csv", encoding="utf-8", newline="") as source:
    metadata = json.loads(source.readline()[2:])  # strip "# "
    rows = list(csv.DictReader(source))
    p25 = [row for row in rows if row["series"].startswith("F ·")]
```

Use `left_ns`, `right_ns`, `measured`, `density_per_ns`, `expected` and `observed_over_expected`. Metadata records the acquisition names, offset and exposure, counts and rates, selection and energy validity, ROI geometry and layout, boundary rule, exact ties, version, warnings, actual window, global recommendation and maximum span. Per-file ordered rate products allow independent recomputation of the expected curves. The consolidated QA snapshot includes completed pair calculations. Neither format writes individual pairs or changes the production photon HDF5.

### 9.10 Exclusive signed ports and recorded companions

**Source** — `analysis/pair_histograms.py`, `analysis/pair_timing.py`, `analysis/port_correlation.py`, `ui/pair_panel.py`, `ui/pair_plot.py`.

The original F curve in Section 9.5 already requires P2 and P5. It answers a question about absolute separation. To investigate which output led, or to ask how often **one reference detection** has company, check **Exclusive signed ports + output D**. This switches the same photon panel to one ordered choice of ports. It leaves the normal A–G calculation available by unchecking the box. Save each result before switching. The region checklist and custom rectangles are inactive in signed mode. Membership comes from the chosen JSON layout. Both ports must exist and must differ.

| Control | Scientific effect |
| --- | --- |
| All acquisitions / filename | Pool file-local measurements or inspect one file. To restrict the dataset to a different subset, choose those files at input. |
| Population | Same three reconstructed populations as Section 9.5. **All clusters** includes invalid energy. **Valid only** removes unresolved energies without a numerical range. |
| Object Out / Object In | Selects geometry. Choose explicitly for different layouts. A shared layout can also be labeled for the appropriate state. |
| Reference port i / Comparison port j | Integers 1–6. Defaults 2 and 5. Reversing them changes the sign of the delay and changes the conditioning population. |
| Negative extent (ns) / Max delay (ns) | Enter positive magnitudes L and U for the range [−L,U). L may be zero. Defaults 1,000 ns per side. Each extent is limited to 1 ms. |
| Bin width (ns) | Default 1.5625 ns. Start bins at zero and step out in either direction, shortening the two outer bins as needed. The positive extent must contain at least one width. Maximum 20,000 bins combined. |
| Full window T (ns) | Default 20 ns. Both companion tests use this **duration**, independently of L, U or plot zoom. Range 0.001 to 1,000,000 ns. A tolerance of ±20 ns requires entering 40 ns. |
| D integration (s) | Positive time bin width for the four-output test. Default 10 s. |
| Rate block (s, 0 = file) | Zero fits separate stationary rates in each acquisition. A positive value fits a slower rate profile as in Section 9.11. |

Enter the desired aligned time interval and energy bounds in the main sidebar and **Refresh all QC plots**. Click **Calculate photon pairs**. The two selected representative positions must belong to the corresponding ROIs, with both timestamps in the inclusive preview interval. A hit constituent in another port cannot supply a second photon. The signed delay is

```math
\tau=t_j-t_i.
```

A negative delay places the comparison event first. A tie contributes once to the bin starting at zero. All distinct cross-port combinations in a bin contribute to its count, even when one event occurs in several combinations. The bounded scan links to preceding events of the opposite port, keeps a short active history between input chunks and resets at every acquisition. No artificial pair crosses a contiguous stitching boundary. Actual work still depends on flux and delay horizon.

- **Pair counts** plots the absolute histogram. **Overlay independent Poisson** adds the expected histogram on the same scale. **Unit-area density** retains the Section 9.6 shape comparison. **g² · Observed / expected** plots the ratio defined below with a unity guide. These are three views of the same bins. **Log delay** uses a symmetric logarithmic scale with a linear region around zero of one bin width. **Log y** hides zero ordinates. Use Auto in the plot editor for these switches. The optional positive vertical lines retain the original charge-window, span and user reference meanings. They do not define a companion interval.
- **Counts and interpretation** gives individual rates, file exposure, exact ties, signed histogram total, warnings, and two additional tests. Each test lists pair count, unique accompanied reference events, reference count and conditional probability. The before-energy audit in this mode covers all defined ports because the four-output check shares the selection pass.
- **Centered** accepts a comparison if `|τ| ≤ T/2`, including both tolerance endpoints on the rounded native grid. **Fixed** puts both timestamps in the same left-closed window of duration T starting from the file's selected gate origin. Compute the integer window index by flooring elapsed time divided by T. This includes the last partial group and respects the inclusive photon selection even at the cut endpoint. The window grid restarts per file. Window indices are computed only for observed events. The companion scan maintains counts and already-credited reference flags across chunks.
- Both tests use all selected reference events as their denominator. Gate edges truncate available companions. The fraction describes recorded company in the available selection, with no extrapolation outside the gate. Unlike the complete-window occupancy in Section 15.4, this answers a question conditional on an **event**, including an event in a partial window. No reference events gives an undefined probability.

For example, if 100 distinct P2 events include two with one P5 companion each and a third with four companions, there are six pairs but three accompanied references. The conditional probability is 3/100. Reusing a P5 companion for different P2 events is allowed. The histogram total can differ from either test because its range and endpoint rules are independent. A fixed boundary can split two nearby detections, and two detections far apart in one fixed window can fail the centered test.

### 9.11 Exposure normalization for ordered ports

Let C be the signed histogram. Use the observed rates of each selected port separately in each configured active gate intersected with the preview. There is **no factor of two**. In a continuous gate of length A the geometric overlap at signed delay τ is `max(A − |τ|, 0)`. For independent uniform arrivals the expected count is the rate product times the integral of this overlap over the bin. For the actual quantized comparison let h be the ToA tick in seconds, u and v the reference and comparison slots, and w the duration available in each slot. The application uses the discrete equivalent

```math
E_k=\sum_{\text{files}}\sum_{u,v}
  \mathbf{1}\{(v-u)h\in B_k\}
  r_i(u)r_j(v)w_u w_v,\qquad
g^{(2)}_{ij}(B_k)=C_k/E_k \quad (E_k>0).
```

Use consistent time units in this equation. For A = nh + f with n whole ticks and remainder f, the zero-lag weight is `n h² + f²`. The two streams are distinct even in the same slot. At nonzero lag of magnitude m ticks the weight for **each sign** is `h max(A − mh, 0)`. These weights sum to A² over all signed lags. The implementation integrates integer tick ranges analytically. As in Section 9.7 the model anchors the ideal grid at the selected gate start. The phase of a partial edge slot is approximate. Noncommensurate bin widths and sparse observations can produce very uneven expected counts.

With positive **Rate block**, full blocks must span the larger plotted lag magnitude and contain a whole number of native ticks. The first starts at the gate origin. The last may be shorter. Estimate each block rate by count divided by actual block duration, including empty blocks. Retain cross-block pairs **within** the acquisition in the data and reference. For a positive lag m, a full earlier block and the next block of length b contribute boundary weight `h min(mh,b)` times the earlier reference rate and later comparison rate. Negative lag interchanges the rate roles. No lag can cross two internal boundaries at the permitted block size. At most 20,000 blocks or D bins per acquisition are allowed. Use blocks long compared with the correlations of interest and sufficiently populated for rate estimation. Very short blocks can fit away real structure. Bunch timing within a block remains unmodeled.

Sum expectations before dividing. This prevents a high-rate acquisition from being modeled using a product of pooled mean rates. Undefined ratios are null. Missing, zero or inconsistent exposure retains the safeguards in Section 9.7. Save **all series · JSON / CSV…**. The signed report uses the existing photon schema with `settings.cross`. Read `measured`, `expected`, and `observed_over_expected` (the normalized g² itself) in `series[0]`. JSON includes `companions` and each file's `reference_blocks`, counts and definitions. CSV keeps aggregate metadata on its first comment line.

**Physical scope.** P2 and P5 occupy different chips in this experiment. Independent rollover checks cannot establish relative chip phase, synchronization jitter or the absence of shared readout losses. Compare signed features with the acquisition warnings, alternative cuts and independent timing information. A constant independent thinning of each stream can multiply both the cross moment and the product of the means by the same factor, leaving normalized g² unchanged in expectation. Absolute coincidences and companion probabilities still change. Rate-dependent losses, correlated inefficiencies, reconstruction and common source fluctuations violate simple cancellation arguments. An absorbed or otherwise unrecorded photon leaves no recoverable companion timestamp here.

### 9.12 Output D

The signed calculation also counts P2, P5, P3 and P6 independently of the chosen correlation pair, using the **same** time, energy and layout selection. All four definitions must exist. The combined value is computed from summed counts. Read the pooled and per-file counts and estimates under **Counts and interpretation**. **Output D** plots the bin value at its aligned midpoint, restarting integration per acquisition and including the final partial bin. Internal boundaries go to the later bin. The final bin includes the selected upper photon endpoint. Time bins need known usable exposure. **Export D time bins…** offers a CSV with filename, start/end seconds, four counts, D and counting sigma, or the full signed JSON.

```math
D=\frac{N_2/N_5}{N_3/N_6},\qquad
\sigma_D\simeq D\sqrt{1/N_2+1/N_5+1/N_3+1/N_6}.
```

This is first-order propagation for positive, independent Poisson counts. It can be poor for small counts and excludes systematic uncertainty, drift, filtering and correlations. Zero N5, N6 or N3 makes the specified nested ratio undefined. With positive denominators and zero N2 the displayed point is zero with no uncertainty estimate. Undefined bins are absent from the figure and retained in exports. Object-in data can test approximate agreement of blade-3 splitting ratios under comparable illumination, aperture and detector conditions. P2 and P5 interfere for object-out. Unity is neither required there nor a validation of detector linearity anywhere. P1 remains a downstream normalization choice.

### 9.13 Blocked arm · model

Open the independent **Blocked arm · model** subtab. Enter **Blocked-arm flux (photons/s)** from an external estimate, optionally bracketing it with lower and upper fluxes. Leave the flux blank until an estimate exists. The panel has no data-derived flux default. Enter the **full interval (ns)** and comma-separated required no-additional-photon percentages (default 99, 99.9, 99.99). Click **Predict**. Assuming a homogeneous Poisson process of additional blocked-arm arrivals independent of the conditioning dark-port detection, for T in seconds,

```math
P(N_B=0\mid\mathrm{dark})=e^{-\Phi_B T},\quad
P(N_B\ge1\mid\mathrm{dark})=1-e^{-\Phi_B T},\quad
\Phi_{B,\max}=-\ln(q)/T.
```

Here q is the required percentage divided by 100. The maximum is the highest assumed flux satisfying `P(none) ≥ q`. Bounds are scenarios, not confidence intervals. **Vary duration** holds the central flux fixed and spans zero to twice the input duration. **Vary flux** holds duration fixed and spans zero to twice the largest entered flux. Both curves give the model probabilities. **Save model JSON / CSV…** saves all inputs, point predictions, limits and sweeps in JSON or both sweeps in CSV. The model is separate from the QA snapshot. No blade equality, source strength or attenuation is inferred. The synchrotron filling pattern or conditioning on source fluctuations can invalidate the homogeneous independent assumption. These predictions cannot correct measured g² or establish an incident single-photon regime by themselves.

---

## 10. Detector image

**UI tab:** `Detector image`  
**Default plot title:** Detector Image (energy range appended)  
**Source:** `analysis/histograms.py::compute_qc`, `analysis/raw_image.py`, `ui/detector_image.py`, `ui/plots.py`.

### 10.1 Reconstructed photon events (default)

The detector image is a 512 × 256 histogram of representative photon positions after the main export cuts. Internally the hit map is indexed by x,y and transposed for plotting with y increasing upward (`origin='lower'`). The default color scale is `log10(counts + 1)`; zero counts are displayed at zero and one count at log10(2). In **Plot settings… → Colorbar 1 → Color scale**, you can switch between `Log10(counts + 1)`, `Log` (logarithmic `LogNorm` on counts with zero-count pixels masked), and `Linear` (untransformed counts). To compare absolute intensities, use numerical counts or consistent axes/color limits, not the apparent brightness alone. The plotted main image has extent [0,512] × [0,256]; pixel-center conventions are handled explicitly in the specialized ROI plots. Use the integer pixel fields or Spatial Energy Spectra map picker for accurate ROI boundaries, not a visual guess from the main image axes.

This image is useful for locating the six IFM outputs, checking beam spot geometry, identifying background/hot regions and inspecting unexpected changes between measurements. The image counts each reconstructed photon once, regardless of cluster size. It is not a raw pixel occupancy image: charge-sharing energy in a neighboring pixel does not add a second plotted event. A bright pixel with many events can reflect real illumination or a detector problem, and a dark pixel can be unilluminated rather than defective.

Inspect the same image with broad and narrow energy cuts to see whether background or spectral tails are spatially localized. Remember that a narrower cut may remove poorly reconstructed events and thereby change the apparent beam footprint. To get the spectrum of one spot or compare pixel groups, use Spatial Energy Spectra. To understand localization ambiguity near a port edge, use IFM Port Diagnostics; the image alone cannot tell whether a cluster had a competing pixel outside its nominal region.

### 10.2 Raw physical pixel hits

1. Select the intended T3P acquisitions, choose the alignment and run **Reconstruct photons**. This supplies the file list, acquisition offsets and preview controls. For three contiguous 300 s exposures set **Start time (s)** to 0 and **End time (s)** to 900. Click **Refresh all QC plots** after editing the fields.
2. Open **Detector image** and switch **Reconstructed photon events** to **Raw physical pixel hits**. Choose **All acquisitions** or one file. A single file keeps its original aligned offset. For example, the second contiguous file in this example occupies [300,600) s.
3. Click **Calculate raw image** if no matching map appears. Check the interval, source, hit total and active seconds above the image. **Reread raw image** forces a new scan. **Cancel** stops at a file or counting checkpoint. The current file read and timestamp sort can take time to finish.
4. Choose **Raw counts** for the number of recorded hits at each physical pixel or **Raw rate (hits/s)** for counts divided by selected active seconds. Under **Plot settings… → Colorbar 1 → Color scale**, **Linear** displays all values and **Log** masks zeros while retaining the same physical units. Each quantity and the reconstructed view retain their own plot settings. Use the usual axis controls, zoom, pan and figure save controls.
5. With a port JSON loaded, change **No ROI overlay** to **Object Out ROIs** or **Object In ROIs**. Both populations use the same detector orientation and optional port outlines. Each integer pixel (x,y) fills [x,x+1) × [y,y+1) on this image. The overlay follows the exclusive upper ROI bounds. Changing it leaves the full map and totals intact.

Each valid T3P record in the selected gate contributes one count at its original matrix index. For example, four constituent hits in four different pixels give one raw count at each. An accepted cluster gives one entry at its representative position in the reconstructed view. The raw scan includes zero ToT records, hits with unsuccessful calibration, hits outside the reconstructed-energy window and hits in clusters of any size. A rejected cluster can therefore contribute to the raw image. The reader stops on malformed records, inconsistent chip flags or indices outside the detector geometry. These errors invalidate the read and are separate from photon selection.

**Time gate and denominator.** For refreshed aligned bounds [S,E), acquisition offset o and configured duration D, the local gate is [max(0,S−o), min(D,E−o)). A hit exactly at the upper edge is excluded, as for the **Preview time cut** in Dead Time. The production photon selection retains its inclusive time endpoints. A cluster crossing the time cut can have some constituent hits outside the raw gate. In wall-clock mode check the refreshed endpoints carefully. The ordinary preview can be clipped to the first and last reconstructed timestamps (Section 5.4).

```text
active seconds = sum over selected files of max(0, min(D,E−o) − max(0,S−o))
raw rate(x,y)  = recorded hits(x,y) / active seconds
```

Gaps between files contribute zero seconds. The denominator includes quiet portions of each selected exposure. There is no subtraction for pixel busy time. With missing duration the time cut can still select records by their timestamps. If any contributing exposure lacks a duration or has a clock warning, or if the active duration is zero, only counts are available. Read the reason above the plot before interpreting the time selection.

**Computation and reuse.** The tab can reuse the in-memory Dead Time **Preview time cut** hit map from the same reconstruction when the selected files, alignment, offsets, durations and time bounds match. Otherwise a background worker uses the same guarded `raw_files` reader and `detector_map` orientation. It counts matrix indices in blocks, releases the acquisition arrays before reading the next file and skips the recovery calculation. No Dead Time run is required. A new reconstruction, file selection or refreshed time range invalidates the image. Energy-only changes leave it available. The display never replaces the reconstructed QC map, the Spatial Energy Spectra input or HDF5 `/qc/hit_map`.

The raw image measures observed electronic loading. A high count can reflect charge sharing or other sources of triggers. A saturated pixel may undercount and lose its rank as the brightest pixel. Neither image alone determines the incident flux or the number of missing photons.

---

## 11. Photon Timing Diagnostics dialog

**Entry point:** sidebar → Optional photon timing diagnostics → **View / save timing diagnostics…**  
**Prerequisite:** enable timing capture before reconstruction.  
**Source:** `analysis/timing_diagnostics.py`, `ui/timing_window.py`.

This dialog addresses the timing of completed clusters, rather than all raw adjacent pairs (Section 9). It is useful for studying the temporal distribution of constituent hits, the choice of earliest ToA as a reconstructed event timestamp, and energy-dependent relative delays. All measurements are relative and uncorrected. The dialog has three tabs: **Before energy selection**, **After energy selection**, and **Report and warnings**. The first two each contain the same six plots but describe different populations.

### 11.1 Populations and reference timestamp

Both populations apply the frozen inclusive time interval to the aligned earliest ToA of each completed cluster. Before energy selection includes every cluster in that time interval. After energy selection additionally requires finite summed energy, zero unresolved constituent-energy failures and inclusive cluster-energy limits. Cluster-size and span statistics include single hits and, in the before population, incomplete-energy clusters. Energy-dependent timing plots use only fully usable multiplets; fallback assignments count as usable.

For timing purposes, a reference hit is chosen within each eligible multiplet. It is the hit with highest calibrated/assigned energy. For an exact energy tie, the timing observer chooses the earliest ToA and then the smallest sorted-hit index. This tie rule is intentionally independent of the production position's traversal-based tie rule; it does not change the reconstructed representative coordinate. Let `t_ref` denote its time. For every nonreference hit q:

```math
\delta t_q=t_q-t_{\rm ref}.
```

Positive relative delay means a constituent was registered later than the reference, negative means earlier. Neither timestamp is known to be the true interaction time. The reference is a convenient internal comparison, not an external timing anchor.

### 11.2 Plot 1: Measured fractions

The upper-left bar chart shows the fraction of reconstructed clusters with 1, 2, 3 or 4+ constituent hit records. For each group, the denominator is the number of reconstructed clusters in the selected dialog population. Comparing before and after energy selection shows whether the energy cut preferentially retains or rejects certain multiplicities. This can reveal a charge-sharing-dependent selection effect. Although the historical labels say pixels, the cluster-size definition is constituent hits. Do not infer the fraction of true incident photons absorbed with a particular physical charge footprint from these bars alone.

### 11.3 Plot 2: Measured cluster-span CDFs (binned)

For each completed cluster, define

```math
s_C=\max_{q\in C}t_q-\min_{q\in C}t_q.
```

The upper-right plot shows the cumulative distribution of this span in ns, separately for 1, 2, 3 and 4+ hits. The y-axis is the fraction within the respective size group at or below the binned span. The observer bins spans at the configured nearest-center histogram step; the displayed percentiles therefore have quantization uncertainty of roughly half a step, in addition to physical and sampling uncertainties.

A singlet has zero span by definition, not zero timing error. A long span indicates a large spread between recorded constituents, not necessarily a large error in the earliest timestamp. Conversely a short span does not rule out a common electronic or transport delay affecting the whole cluster. The CDF is conditioned on the active link window and maximum span: changing those parameters can truncate the distribution or split clusters without improving detector timing. The report gives median, 90th, 95th, 99th and 99.5th percentiles, observed maximum span, group counts and the expected number of observations in the upper 0.5% tail. An extreme percentile based on very few observations is descriptive and unstable; the report warns for groups below 2,000 observations (fewer than 10 expected upper-tail observations).

### 11.4 Plots 3 and 4: Raw binned energy-dependent relative timing

The middle row contains separate heatmaps for 2-hit clusters and 3+-hit clusters. The horizontal coordinate is the energy of a **nonreference constituent hit**, in keV; the vertical coordinate is its ToA minus the highest-energy reference hit's ToA, in ns. Color represents the number of measured nonreference/reference comparisons in each bin, using a logarithmic color scale for nonzero counts. It is not a density normalized per cluster. Each cluster of k hits contributes k − 1 comparisons, so larger clusters carry greater pair weight. A constituent outside the configured pixel-energy edges contributes to underflow/overflow counts instead of the heatmap.

This plot can reveal a correlation between signal amplitude and delay: a smaller threshold-crossing signal may be registered later than a larger one. However, it combines electronic time walk, charge drift/induction, pixel offsets, differences in reference energy, possibly accidental coincident hits and reconstruction censoring. The shape is not a universal correction curve. Separate 2-hit and 3+-hit maps help show how more complex clusters change the measured timing relationship. Use sufficient energy-bin statistics and inspect whether a narrow feature is related to fallback energies at the metadata threshold. The reference hit itself is not included as an artificial zero-delay entry.

### 11.5 Plot 5: Estimated bin medians and 5–95% spread

The lower-left plot summarizes the two heatmaps with a median marker at each adequately populated pixel-energy bin and a shaded 5th–95th percentile band across that bin. The report also records 16th and 84th percentiles. Quantiles are inverse empirical CDF/nearest-rank estimates using the stored timing histogram centers. The observer counts how many distinct clusters contributed to each energy bin in addition to pair count; the configurable minimum independent cluster count determines whether a summary is displayed. This prevents a single multiplet producing several comparisons from falsely satisfying a minimum event count. Bins without sufficient contributing clusters are omitted, and the bands are piecewise constant rather than an interpolated timing fit.

A percentile band represents measured dispersion, not a confidence interval on the mean or median. Do not extrapolate a curve through empty bins or use the median as a per-hit correction. Compare before and after the final energy cut to see whether the chosen single-photon energy population has a different relative timing response. Increase bin width or collect more data if most bins are insufficiently populated.

### 11.6 Plot 6: Measured timestamp-choice differences

The lower-right plot gives the distribution of

```math
\delta t_{\rm choice}=t_{\rm earliest}-t_{\rm ref}\leq0
```

for fully usable 2-hit and 3+-hit clusters. Each curve is normalized by the total number of eligible clusters in its group, so y is a fraction per timing bin. A zero value means that earliest and highest-energy reference timestamps coincide. A negative value means another constituent was recorded earlier. This is directly relevant to the decision to export the earliest ToA, because it measures how much that convention differs from the highest-energy-hit convention in observed data. It does **not** measure which convention is closer to the unknown true interaction time.

### 11.7 Report and warnings; save controls

The third dialog tab shows the complete structured JSON text. It includes the frozen cuts, timing bins, percentile definitions, per-size counts, timing histograms, exact-threshold hits, eligible/incomplete cluster counts, reference-energy distributions, contributing cluster counts, metadata and warnings. A bounded set of up to 128 early eligible examples illustrates individual timestamp-choice differences; these examples are not a random sample, and all eligible clusters contribute to the aggregate histograms. Chip counts are reported, but the timing plots pool the two chips and cannot measure inter-chip timing offsets.

`Save compact JSON` writes `photon_timing_diagnostics.json` (you may choose another name). `Save both PNG plots` asks for a folder and writes `photon_timing_before.png` and `photon_timing_after.png` at 160 dpi. The individual Matplotlib toolbars can also save figures. If HDF5 export is performed with timing capture, the application attempts a separate `<output>.photon_timing_diagnostics.json` sidecar; a sidecar error is reported without pretending HDF5 failed. Save the report with the figures to preserve selection, bins, denominators and warnings.

### 11.8 What timing conclusions are justified?

A useful timing result is a quantitative description of intra-cluster differences and how they depend on energy and selection. These are not measurements of absolute timing resolution, detector jitter relative to the source, the true arrival time of a singlet, common delays, or inter-chip synchronization. Even a 10.4 ns occupancy test width is only a proposed width until independently justified. A synchronized beam/bunch or pulsed timing reference, plus a sensitivity analysis against bin phase and event selection, is needed to support an absolute time-resolution claim. Keep the 1.5625 ns digitization step, chosen histogram step, cluster span, clustering link window, occupancy integration width and pixel recovery time conceptually separate.

---

## 12. Spatial Energy Spectra

**UI tab:** `Spatial Energy Spectra`  
**Source:** `analysis/spatial_spectra.py`, `ui/spatial_spectrum_panel.py`, `ui/spatial_spectrum_plot.py`.

This is the main tool for inspecting local energy calibration and spatial heterogeneity after reconstruction. It answers questions such as: Is the spectral peak of one port shifted relative to another? Does a particular pixel contribute an anomalous tail? Are high-multiplicity clusters concentrated at the boundary of a beam spot? Does a group of pixels behave differently from the full detector? The analysis requires nominal reconstructed events, not raw ToT spectra or constituent hit records.

### 12.1 Mathematical selection

Let R be a set of physical detector coordinates, which can be one pixel, a noncontiguous group or a rectangle. The tool counts an event if its **representative** `(x,y)` lies in R, it is in the last refreshed QC time interval, and its summed energy is valid and in the spatial spectrum's own energy range. The energy added is the full reconstructed cluster sum. Example: a 6 keV hit outside R and a 17 keV hit inside R form one 23 keV event localized inside R. The 23 keV event contributes one count, not a 17 keV partial deposit. If the representative lies outside, the whole event is excluded even if another constituent lies inside. The optional IFM boundary diagnostics address uncertainty in this convention; the spatial spectrum itself uses nominal localization only.

### 12.2 Region definition and controls

| Control | How to use it |
| --- | --- |
| Region name | Optional human-readable label, unique among defined regions. The program generates a name when blank. |
| Pixels x,y; ... | Enter one coordinate `115,208` or a semicolon-separated list such as `115,208; 116,208; 115,209; 116,209`. |
| Add pixel group | Creates one comparison region from that set of physical pixels. Duplicates count once. Add pixels separately to obtain separate curves. |
| ROI x0,x1,y0,y1 | Enter exclusive-upper rectangle bounds, e.g. `114,118,207,211`. |
| Add ROI | Creates a rectangle region. The fields are validated against detector bounds. |
| Map mode | Choose inspect/zoom, append clicked pixel, or two corners of ROI. |
| Object-out / Object-in | Choose which currently loaded main ROI layout to import. |
| Port 1–6 / All defined ports | Import one port or all defined ports separately. Undefined entries are skipped. |
| Add port ROI(s) from loaded JSON | Copies the selected coordinate definitions into named comparison regions. |
| Region list | Lists saved definitions and pixel counts; checkboxes control plot visibility after calculation. Highlight a row to remove it. |
| Remove highlighted | Deletes the selected definition, not detector data. |
| Clear regions | Deletes all comparison definitions. |
| Also calculate union of all defined regions | Adds a combined mask containing every defined region's pixels, with overlaps removed. |
| Spectrum minimum (keV) | Default 0. Independent of the main energy cut. |
| Spectrum maximum (keV) | Default 80. Independent of the main energy cut. |
| Bin width (keV) | Default 0.25. Adjustable for spectral statistics. |
| Calculate spatial spectra | Runs aggregate histogram computation for all defined regions in a background worker. |
| Total per region | Enables/disables each visible region's all-size curve. Checked by default. |
| Log counts | Logarithmic y-axis for positive values. |
| Normalize each curve | Divides each nonempty curve by its own summed counts; sum of bin fractions = 1. |
| Individual cluster sizes | Check exact hit counts to display size-specific curves for visible regions. |
| All sizes / Clear sizes | Show/hide all available size curves, independently of totals. |

The reserved name `Combined union` is generated by the tool, not a user region. The application allows up to 32 calculated regions including the optional union. It has an additional histogram-allocation guard; reduce the number of regions or increase bin width if the requested allocation is too large. A very large number of curves is difficult to interpret even when allowed. Define smaller comparison sets or enable only relevant sizes.

The main ROI JSON is not modified by creating comparison regions. Imported port definitions are snapshots; if you load a different file, remove and re-add the old port regions to update them. Arbitrary overlapping regions are valid for comparison. Separate region spectra can share the same photon; the union counts each representative event once. The combined union includes *all defined* regions at calculation time, not only currently checked/visible regions. Use removal or a newly defined group if you want a different union.

### 12.3 Subtab: Detector / ROI map

The map displays the detector image from the most recent main QC refresh, not necessarily the wider energy range used in the spatial spectrum. Outlines identify the stored regions. Pixel-center coordinates are integer-valued in this specialized map, so picking rounds a clicked coordinate to the nearest integer pixel. A region with no selected QC photons can still be defined by typing coordinates.

To select visually:

1. Open the map and zoom with the Matplotlib toolbar until individual pixels are clear.
2. Turn off Pan/Zoom. Choose `Map: append clicked pixel` to append coordinates to the Pixels field. Click each desired pixel; then click **Add pixel group**. The click alone does not commit a region.
3. For rectangles choose `Map: two corners of ROI`. Click opposite corner pixels (both are included). The code sorts the corner coordinates and adds one to the upper bounds to produce half-open fields. Click **Add ROI** to commit.
4. Inspect the outline and listed pixel count before calculating. For a 4 × 4 ROI the count should be exactly 16.

Changing main energy cuts and refreshing changes the map's appearance, but not stored region definitions or the spatial spectrum's own energy limits. Changing the refreshed time interval invalidates the spatial calculation. If you want to analyze an interval other than the current one, edit the main time bounds and refresh first. A useful workflow is to display the beam with its usual narrow QC cut while plotting broad spectra from the same coordinates.

### 12.4 Subtab: Spectra

After **Calculate spatial spectra**, the application automatically switches to the spectra subtab. Each region's total and each exact observed cluster-size histogram are computed on common energy edges; nonconsecutive sizes remain available. Region and size checkboxes redraw cached arrays without rereading or recalibrating anything. New calculations reset the individual-size checks, so the initial plot shows the region totals. The y-axis is counts per bin unless normalization is enabled, then it is bin fraction. Normalization is not peak normalization and is not a density per keV; unequal-width final bins should be interpreted accordingly. Normalized curves with very few events can look prominent despite weak statistical support. Always inspect the associated rarity counts.

Compare local spectral shapes with the same energy range and bin width. If the 26.5 keV incident beam has different reconstructed peaks on different ports, possible causes include pixel calibration differences, charge sharing, threshold loss and different illumination. A spatial discrepancy motivates additional checks; it is not proof of a coefficient error. Single-pixel spectra select photon *representative* positions and can include multipixel reconstructed events. To study only single-hit events localized to one pixel, disable Total and all other sizes, and enable size 1. To study raw individual energy deposits irrespective of their cluster's representative position, a different raw-hit analysis is required.

### 12.5 Subtab: Counts / rarity

The numerical page records the calculation time interval, energy bounds and bin width. For each region it shows the name, exact coordinate bounds, physical pixel count, all time-selected reconstructed clusters, plotted valid-energy cluster count, invalid-calibration count, valid-energy out-of-range count, largest observed time-selected and plotted size, and a table with exact-size counts and relative percentages for the two populations.

The time population includes invalid-energy clusters, while the plotted population requires valid energy and the local spectrum's independent range. As with the main Energy spectrum, percentages use the respective population as denominator. An empty region has no meaningful largest size or percentage, but is a valid result. If two region counts appear surprising, check their pixel counts, overlapping geometry and time interval; a union is not a simple sum of overlapping regions.

This tab does not have a dedicated aggregate JSON save action in the supplied implementation and is not included as a subreport in the consolidated scientific QA JSON. Save figures with the toolbar and retain/copy the textual rarity summary and region definitions separately when documenting a spatial-spectrum comparison. Region definitions are session-local, not a new permanent HDF5 selection or a replacement for the main ROI file.

### 12.6 Example: investigate Port 2 and Port 5

Load the validated six-port file from the main sidebar. Reconstruct the intended acquisition, refresh the QC time interval, and import Port 2 and Port 5 from the correct layout. Set spatial energy range to 0–80 keV and bin to 0.25 keV. Calculate, compare raw total counts, then normalized shape. Select exact sizes to see whether a shift originates mainly in singlets or larger clusters. Add single-pixel regions around an apparent anomalous location; compare their counts and spectral shapes. Finally return to the main QC selection, which has not been changed by this local spectrum analysis. The HDF5 will still export the entire eligible detector population, not only the displayed ports.

---

## 13. Localization Diagnostics

**UI tab:** `Localization Diagnostics`  
**Prerequisite:** capture localization before reconstruction.  
**Source:** `analysis/localization_diagnostics.py`, `ui/localization_panel.py`.

### 13.1 Scientific purpose and candidate model

The maximum-energy rule maps each cluster to one integer pixel. For IFM measurements the critical quantity is whether photons belong inside small ROIs, not an attempt to reconstruct a subpixel image. Identical or near-equal energies at different physical locations make this rule sensitive to small variations. The observer quantifies numerical ambiguity without replacing localization.

For each distinct physical pixel p in a cluster, the diagnostic uses the maximum individual usable calibrated/assigned hit energy at that location (repeated hits are not summed for this comparison). Define `E_max` as the maximum over the cluster and `E_second` as the largest at a different physical pixel. For clusters with usable energies and at least two distinct locations:

```math
\Delta E=E_{\max}-E_{\rm second}\geq0.
```

A numerical exact tie satisfies ΔE = 0. The observer also counts distinct locations attaining that maximum: two, three, or four or more. For a user-selected tolerance ε the candidate set contains all physical locations whose maximum individual hit energy is within ε of the nominal maximum:

```math
C_\epsilon=\{p:E_{\max}-E_p\leq\epsilon\}.
```

A small margin indicates weak measured energy separation; it is not a calibrated probability of wrong localization. The tolerance values are deliberately sensitivity parameters. For example, 11.50000001 versus 11.50000002 keV is a unique floating-point maximum, but the tiny difference does not by itself establish the physically correct pixel. Exact ties and near ties answer different questions. The observer also flags clusters containing repeated physical locations and counts the extra hit records; repeated hits at the same location alone are not spatial ambiguity.

### 13.2 Controls and data populations

Select **All reconstructed clusters** or **Captured export selection**. The first includes all nominal clusters across the processed acquisitions; the second requires the frozen inclusive time/energy cuts and valid energy. Groups are 1, 2, 3, 4 and 5+ constituent hits (not necessarily unique pixels). All size-group controls are initially enabled. `Log counts` changes applicable count plots. The energy-margin threshold dropdown selects a captured threshold for the bar plot. `Plot settings…` changes the active plot's labels. `Save localization JSON…` saves the aggregate capture with settings and provenance. Changing capture bin widths or thresholds after reconstruction does not regenerate data; the status identifies a mismatch between the captured and current export selection.

### 13.3 Subtab: Energy margin

A histogram of ΔE in keV versus number of clusters, with separate curves for the selected size groups. Singlets, repeated hits with no second physical location, and clusters with unusable energy are excluded from the competing-location histogram. A large count in the first bin may be exact ties, near ties or a combination. The exact zero count is recorded separately. Margin overflow is explicitly annotated for ΔE at or above the configured histogram maximum. This overflow is not added to the final finite bin, and does not invalidate exact counts at captured thresholds beyond the histogram range. A tail of large margins suggests that many clusters have a clear measured leading pixel; the histogram cannot determine true interaction locations.

Use a smaller bin width near zero when evaluating tie behavior, but note the capture memory requirements. If nearly every competition has a large margin, this supports robustness of the numerical maximum rule under small perturbations. It does not address missing or below-threshold constituents.

### 13.4 Subtab: Cumulative margin

For each size group, the cumulative curve estimates the percentage of eligible competing-location clusters with margin below a given value. The steps are cumulative histogram counts for `margin < bin edge`; the point markers at captured thresholds show **exact inclusive** `margin <= threshold` counts. At zero the exact tie fraction is displayed. The denominator is the number of usable clusters with distinct competing pixels in that group, not all reconstructed events. An overflow population means the displayed cumulative histogram may not reach 100% over its plotted range. Read threshold markers or the guide table for exact counts rather than reading a binned approximation at an arbitrary cut.

This plot is useful for comparing how rapidly ambiguity increases as the candidate model becomes more permissive. It shows sensitivity to a range of tolerances without assuming a single tolerance has physical confidence meaning.

### 13.5 Subtab: Maximum-energy fraction

For usable clusters with a meaningful positive reconstructed-energy denominator, compute

```math
f_{\max}=\frac{E_{\max}}{E_C}.
```

The x-axis spans 0–1 and the y-axis counts clusters. A singlet has fraction 1, a symmetric doublet with equal energies has 0.5, and a four-hit equal-energy cluster has 0.25 (assuming those are all constituent hits). The diagnostic compares the largest *individual* hit with the full summed cluster energy. It measures concentration of recorded energy, not fraction of total incident energy recovered or a localization confidence level. In a cluster with repeated hits, the fraction is still calculated using the single maximum hit and summed energy. Different size groups have different natural fraction ranges; compare within groups rather than treating a small fraction as proof of an error.

### 13.6 Subtab: Ambiguity map

The detector map counts clusters whose distinct-location margin satisfies the **fixed captured map threshold**, at their nominal representative pixel. It does not draw every candidate location or count each ambiguous pixel separately. It combines all size groups; changing the group checkboxes or bar threshold does not change this map's population or fixed threshold. The selected all/captured population and applicable log color scale can be changed live. The chip boundary is marked. The map helps identify concentrated ambiguity near beam spots or isolated unusual locations. Counts depend on local flux; a bright ambiguous-count pixel may simply have many incident events. The map is not a per-pixel ambiguity probability, and it does not show actual port-boundary ambiguity without the port analysis.

### 13.7 Subtab: Ambiguity by cluster size

The bar plot compares the exact cumulative ambiguity count at the selected captured threshold divided by the competing-location count for each selected size group. It annotates the numerator/denominator. A size group without competitors has an undefined percentage (not evidence of zero physical uncertainty). A difference between doublets and larger clusters may reflect charge-sharing geometry, threshold and selection, not necessarily a problem with a larger cluster category. The plot is most useful alongside the main exact-size rarity table, which shows how large each underlying population actually is.

### 13.8 Subtab: Summary / guide

This page reports total clusters, fully usable clusters, eligible distinct-location competitions, repeated-pixel clusters and extra repeated hits, exact maximum-tie multiplicities, and for every captured ε the number with ΔE ≤ ε and its percentage both of competitors and of all clusters in that group. These two denominators answer different questions. If 100 of 1,000 doublets with competitors satisfy a tolerance, that is 10% of those competitors; if the full doublet population is 1,250, it is 8% of all doublets. Report the denominator explicitly. Clusters with unusable energies are counted separately rather than invented as unambiguous. The all-cluster population includes failures, while the captured export population excludes unresolved energy failures.

The summary and JSON preserve exact counts and capture settings. This analysis does not discard or reposition ambiguous events. It identifies cases to investigate using actual ROI boundaries and the temporal sensitivity analysis next. A low global ambiguity fraction does not establish that a particular small aperture is insensitive to localization errors.

---

## 14. IFM Port Diagnostics

**UI tab:** `IFM Port Diagnostics`  
**Prerequisites:** load the validated port ROI JSON, enable localization capture, reconstruct.  
**Source:** `analysis/port_diagnostics.py`, `ui/port_panel.py`.

### 14.1 Why port membership matters more than global ambiguity

A software-defined aperture is a spatial filter for localized photons. A cluster with two equally energetic candidate pixels both inside a port cannot change that port's membership under the candidate model. Neither can two candidate pixels both outside. Only a candidate set spanning the port boundary can change the count. The algorithm examines every candidate pixel, including the third or fourth most energetic hit, rather than only comparing the two highest values.

For a particular ROI R, let p* be the nominal representative and let O_R consist of all usable constituent hits on the opposite side of R's boundary from p*. Define the port-boundary margin as

```math
\Delta E_R=E_{\max}-\max_{q\in O_R}E_q.
```

If O_R is empty there is no competing position across this boundary. Otherwise the cluster is ambiguous at tolerance ε when ΔE_R ≤ ε. At ε = 0 this is an exact maximum-energy tie crossing the boundary. Every cluster contributes at most once per port per threshold; repeated hits do not inflate the count. It may contribute to different ports if its observed candidates permit that. The same physical event must never be counted twice in a union; the subsequent occupancy tool handles union logic explicitly.

### 14.2 Controls

Select all reconstructed clusters or captured export selection; object-out or object-in geometry; all hit counts or one group (1,2,3,4,5+); all acquisitions or an individual file; and an exact captured energy-margin threshold. The plot controls choose ports 1–6, log counts, or `% usable touching`. The margin dropdown affects the table and map annotations; the threshold-versus-ambiguity graph shows the whole captured threshold list. Plot port checkboxes affect plotting, not the full six-row table. Editing labels changes presentation. The status warns when preview or loaded ROI definitions differ from the captured values. Use the capture's layout matching the measurement; do not sum the two alternative layouts.

### 14.3 Subtab: Boundary ambiguity table

For each port, the table contains the following quantities (depending on geometry, a port may be undefined):

| Column/quantity | Definition |
| --- | --- |
| Port / pixels | Port number and physical pixel area of its rectangle. |
| Nominal inside | Number of clusters whose nominal representative is inside. |
| Touching | At least one constituent hit lies inside the port, regardless of its energy. |
| Unusable touching | Touching clusters that cannot be classified by the fully usable energy candidate model. |
| Exact boundary ties | Number of usable clusters with competing maximum-energy locations on opposite sides of the boundary. |
| Inside → outside | Nominal representative inside, but at least one eligible competing location outside at ε. |
| Outside → inside | Nominal representative outside, but at least one eligible competing location inside at ε. |
| All ambiguous | Sum of the two ambiguity directions. |
| % usable touching | All ambiguous divided by fully usable touching clusters; undefined for zero denominator. |
| Strict count / minimum | Nominal inside minus inside→outside ambiguity count. |
| Inclusive count / maximum | Nominal inside plus outside→inside ambiguity count. |
| Potential decrease / increase (%) | Removed/added counts divided by nominal inside count, expressed as percentage. Undefined if nominal count is zero. |

Unusable nominal assignments are held fixed in these intervals and separately identified; they are not assumed physically correct. The all-cluster table can contain these assignments. The captured export population excludes unresolved calibration failures. The defined minimum and maximum are conditional bounds under the observed candidate-set model, not absolute physical bounds or statistical confidence intervals.

For example, suppose a port has 100,000 nominal photons, 8 inside→outside cases and 12 outside→inside cases at 0.5 keV. Then the sensitivity interval is [99,992, 100,012], or −0.008%/+0.012% relative to nominal. If another 500 exact ties occur entirely inside the ROI, they do not contribute to this boundary interval. The hypothetical example illustrates why reporting directional ambiguity is more informative than counting every tie on the detector.

### 14.4 Subtab: Ambiguity vs margin

The x-axis is the captured energy margin ε in keV; y is the number of boundary-ambiguous clusters for each enabled port, or its percentage of usable touching clusters when `% usable touching` is enabled. The first point at zero counts exact boundary ties. A rise with ε reflects additional possible alternative locations as the tolerance increases; count curves are nondecreasing by definition. A steep increase does not mean that those photons are known to be mislocalized. A log axis is useful if rare exact ties and broader near ties differ substantially in magnitude; zero values may not be visible on a log axis.

Compare ports 2 and 5 or compare a bright and dark output with care: counts alone are flux-dependent, and a small absolute ambiguity count can still matter in a dark port. Examine the nominal-count-normalized interval from the table and usable-touching denominator separately. If different acquisitions show different fractions, check whether beam positions or energy spectra have changed.

### 14.5 Subtab: Detector ROI layout

This is a geometry plot, not a measured photon-density image. It draws the selected port rectangles at half-pixel display edges so the included integer pixel centers are represented accurately, labels P1–P6, marks the chip boundary, and annotates captured ambiguity totals at the current threshold when available. Before capture, it can display currently loaded geometry without measured counts. Use it to verify which layout is selected and whether the aperture is located as intended. To inspect the true beam image, return to Detector image or Spatial Energy Spectra. A rectangle of 4 × 4 pixels is intentionally small on a 512 × 256 plot; zoom if needed.

### 14.6 Subtab: Summary / guide; report export

The page explains boundary rules, reports the ROI SHA-256, selected margin, nominal count, exact ties, ambiguity counts and unusable nominal assignments for each defined port. It notes that multiple port ambiguities can involve one cluster and that layouts are alternatives. **Save port diagnostics JSON…** exports captured aggregate data across the thresholds, groups, acquisitions and layouts, including geometry, hash and reconstruction provenance. Use `port_localization_diagnostics.json` or a descriptive measurement-specific filename. A file that has an old ROI hash should not be interpreted as validation of a new ROI selection.

The port table is a spatial count sensitivity analysis. It does not determine whether the comparatively rare multi-photon temporal windows are affected more or less than the total count. That requires the next tab.

---

## 15. Port Occupancy Sensitivity

**UI tab:** `Port Occupancy Sensitivity`  
**Prerequisites:** load port ROI definitions; enable localization capture and **Capture sparse alternatives for occupancy sensitivity** before reconstruction.  
**Source:** `analysis/port_occupancy.py`, `ui/occupancy_panel.py`.

### 15.1 Purpose: counts are not the whole story

The spatial sensitivity intervals in the IFM Port Diagnostics tab answer how many accepted photons could be added or removed under a candidate-energy criterion. A photon-number-resolving experiment also depends on *when* those photons occurred. A small change in total count can have a relatively large effect on the rare two-photon windows. This tab measures the sensitivity of the detected occupancy distribution to uncertain representative-pixel assignments. It is not a correction of the exported photon list.

### 15.2 Candidate memberships and the three scenarios

Let U be the union of all checked port rectangles in one captured ROI layout. For each export-selected event use the candidate positions C_ε defined in Section 13. Its membership is evaluated in three scenarios:

| Scenario | Inclusion criterion |
| --- | --- |
| Strict | Nominally inside and no eligible candidate outside U (all candidate positions are inside). |
| Nominal | The production representative pixel is inside U. |
| Inclusive | At least one eligible candidate, including the representative, is inside U. |

A cluster that can be assigned to either Port 2 or Port 5 remains one event when both ports are selected. If all candidate locations are in the selected union, it is strictly inside, even though its individual-port assignment might be ambiguous. If a candidate is in an unselected port or outside all ports, that location lies outside U. This is why separate per-port strict/inclusive counts must not be naively added. Unusable nominal assignments are held fixed where applicable, and separately reported; the actual captured export selection excludes unresolved constituent-energy failures.

The strict subset is contained in the nominal set, which is contained in the inclusive set. This ordering bounds *counts* under the specified model. It does not in general bound ratios of occupancy probabilities. For instance, adding a photon to a previously empty bin can raise the single-photon conditional probability, while adding a photon to an already singly occupied bin can lower it. Neither operation is monotone in the probability. Treat the three curves as sensitivity scenarios, not a statistical confidence band or rigorous extreme over all possible assignments.

### 15.3 What is retained during reconstruction?

After the normal clustering is complete the individual constituent list is normally discarded. The optional sparse observer retains only the smallest energy gap to each different ROI category (outside all ports or port 1–6, separately for each layout) where the gap is no larger than the maximum captured tolerance. Each record identifies an acquisition-local cluster ordinal and a category. Repeated hits in that category do not create additional competing records. These sparse records can be matched to the nominal sorted event array; the analysis cross-checks nominal counts against the port observer. No extra per-event fields are written to HDF5, and the QA JSON retains aggregate results rather than the sparse records.

The capture has a limit of two million alternative-category records across acquisitions, with conservative allocations to worker sections. If the limit would be exceeded the code raises an explicit error instead of silently dropping alternatives. Reduce the capture energy/time interval or maximum energy tolerance, process fewer files or reduce workers, or disable the optional sparse capture if you do not need this diagnostic. Turning it off leaves port-boundary aggregate counts available, but the alternative-event timing analysis is then unavailable.

### 15.4 Temporal bin definition and exposure

The diagnostic uses nonoverlapping complete windows within each known configured active exposure. For acquisition a with aligned start o_a and configured duration T_a, intersect `[o_a,o_a+T_a)` with the captured time selection. If this interval is [l_a,h_a), choose integration width Δ in seconds and fractional phase φ with `0 <= φ < 1`. The first full bin starts at `b_a = l_a + φ*Δ`; subsequent bins start at `b_a + k*Δ`. Retain only bins ending no later than h_a. The bins are half-open, so an event on the upper boundary belongs to the next bin, not both. Leading/trailing partial windows are omitted. Do not create bins that join separate acquisitions or treat inter-acquisition pauses as live empty windows.

The three scenarios use the same bin origin, widths, phase, active-exposure bounds and original nominal timestamps. In-memory timestamps are float64, so comparisons exactly at bin edges are subject to finite arithmetic. Testing several phases helps reveal such sensitivity as well as the physical sensitivity to window alignment. A fractional phase of 0.5 shifts the window grid by half its width; it does not add 0.5 ns or alter individual event times.

An acquisition with unknown configured duration contributes to selected-event counts but is omitted from occupancy, rather than guessing its exposure from its last recorded photon. An acquisition that supplies zero complete windows contributes no probability denominator. Unknown values are explicitly unavailable, not zero. Count intervals include every captured event; occupancy uses only events falling within complete windows. Accordingly, the number of photons in occupancy windows can be smaller than the corresponding selected event count. This is not a reconstruction loss.

A 300 s acquisition binned at 20 ns would have roughly 15 billion full windows if aligned exactly. The code does not allocate a dense array of that length: it calculates bin indices for events, counts runs of equal occupied indices, and computes empty windows analytically from the total number of complete bins. This makes short-window statistics feasible without iterating over every empty bin.

### 15.5 Occupancy definitions and numerical example

For the selected scenario, let W_n be the number of complete windows containing exactly n reconstructed events. The implementation reports W_0, W_1, W_2 and W_3+ (three or more), plus total windows W and total photons in complete windows. The aggregate sums counts across acquisitions before dividing; it does not average individual percentages without weighting.

```math
W=W_0+W_1+W_2+W_{3+},\qquad W_{\rm nonempty}=W_1+W_2+W_{3+}.
```

```math
P(N=1)=W_1/W,
\qquad P(N=1\mid N\ge1)=W_1/W_{\rm nonempty},
\qquad P(N\ge2\mid N\ge1)=(W_2+W_{3+})/W_{\rm nonempty}.
```

The unconditional single probability measures the fraction of all active bins containing exactly one event, whereas the conditional probability measures single-event purity among nonempty bins. They can differ by orders of magnitude. Example: for 1,000,000 complete windows with W_0 = 990,000, W_1 = 9,990, W_2 = 10 and W_3+ = 0, the unconditional single probability is 0.999%, the conditional single probability is 99.9%, and the conditional multiphoton probability is 0.1%. These are example counts, not actual experimental results. The 99.9% conditional value does not imply that the detector registers every incident photon or that every window contains one photon.

The three-or-more category does not resolve individual probabilities P(N=3), P(N=4), etc. in the displayed grouped diagnostic; the event list itself remains available to the downstream program. If a denominator is zero, the corresponding probability is undefined (`null` / `n/a`). If probabilities appear equal after rounding, compare full reported numerical counts. When single probabilities are all close to 100%, plotting the conditional multiphoton probability on a log scale often reveals smaller changes more clearly.

### 15.6 Controls and subtabs

1. Select the captured object-out or object-in layout and one acquisition or all acquisitions. Choose the matching physical state; no acquisition is automatically assigned a state by the software.
2. Check one or more defined ports for the union. Unavailable ports are disabled.
3. Select a captured **Energy margin (keV)** from the dropdown. The margin cannot exceed the capture list. New capture thresholds require a new reconstruction.
4. Enter comma-separated **Integration windows (ns)**. Defaults: `10.4, 20, 30, 50, 100, 150, 200`. Use finite positive values and the widths relevant to the experiment.
5. Enter **Window phase (fraction, 0 ≤ phase < 1)**, initially 0. Use a new calculation for another phase.
6. Click **Calculate sensitivity**. These parameters are post-capture settings; no raw reconstruction is required for this operation.

The **Occupancy counts** subtab presents the counts/probabilities for each width and scenario. Check counts of nonempty windows and multiphoton windows, exposure coverage, and the number of selected events versus photons in complete windows. The **Occupancy sensitivity plot** overlays the chosen metric (`P(N=1 | N≥1)`, `P(N≥2 | N≥1)`, or `P(N=1)`) against integration width. The Strict, Nominal and Inclusive checkboxes change curve visibility. `Log y-axis` changes presentation; a true zero cannot appear on a log scale. `Plot settings…` changes only figure text. The **Guide** subtab describes the conventions and limits. The **Save aggregate sensitivity JSON…** button saves aggregate and per-acquisition occupancy data, count bounds, capture cuts, ROI geometry and hash, calibration hash and other settings (suggested filename `port_occupancy_sensitivity.json`). It does not save individual alternative events.

### 15.7 Scientific use and limits

Use the intended six-port union or a specific dark/bright port, the same exposure selection for all scenarios, and at least the scientifically relevant integration widths. Repeat at several captured energy tolerances and phases. If strict/nominal/inclusive values are sufficiently similar relative to the statistical precision needed, this supports robustness to the *tested localization model*. It does not prove PNR; all three scenarios share the same nominal cluster formation and earliest timestamp and cannot recover merged or missed photons. The downstream IFM analysis may use a different temporal binning convention and an incident-photon loss correction (Section 20.7). Compare detected-to-detected statistics with matched bin definitions rather than expecting numerical identity between dissimilar quantities.

---

## 16. PNR Validation

**UI tab:** `PNR Validation`  
**Source:** `analysis/pnr_diagnostics.py`, `ui/pnr_panel.py`.

### 16.1 Purpose and prerequisites

Even if localization were perfect, two independent photons might generate spatially connected hit patterns within the charge-sharing link window. They could be assigned a single energy sum and one timestamp. One photon can also be incorrectly split into multiple clusters. Such errors distort photon-number statistics. This tab investigates indirect indicators of accidental merging and a simple model of local coincidence opportunities. It does not measure a ground-truth merging fraction, identify every cluster's physical multiplicity, or modify nominal events.

After reconstructing and refreshing the main preview, select an acquisition or all acquisitions and click **Calculate merging diagnostics**. Most calculations use the existing reconstructed arrays; they do not require repeating clustering. Repeated physical-pixel hit counts reuse optional localization capture and cannot be inferred from final cluster sizes alone. Per-port summaries use the loaded ROI definitions (or captured fallback geometry if none is loaded). For these post-reconstruction nominal assignments you can change the ROI file without recreating constituent membership; there is no claim of new boundary validation.

### 16.2 Inputs and populations

| Control | Default / behavior |
| --- | --- |
| Acquisition | All acquisitions or one selected file. |
| Population | All reconstructed clusters or current refreshed export selection. Both are calculated. |
| High energy ≥ (keV) | 39.75, inclusive; 1.5 × the illustrative 26.5 keV beam energy. |
| Energy bin (keV) | 1. |
| Energy plot max (keV) | 80; histogram starts at zero. |
| Span bin (ns) | 5. |
| Span plot max (ns) | 250 initially, updated to a multiple of 5 covering the nominal maximum span when data are loaded. |
| Forward coincidence model window (ns) | Initialized from nominal charge window. A model parameter, not a reconstruction change. |
| Log counts / color scale | Checked initially; applies to the relevant spectrum/map. |
| Hit-count group checkboxes | 1, 2, 3, 4 and 5+, affecting the energy-by-size plot. |

All-cluster counts include nominal clusters with failed energies, whereas energy histograms and high-energy flags require valid energy. The export population additionally applies the current refreshed inclusive time/energy cuts. High-energy counts are not necessarily limited to the displayed histogram maximum; read overflow counts. If the production energy range is 20–26 keV, a threshold at 39.75 keV necessarily yields zero high-energy events in the export population. That zero is a selection consequence and cannot demonstrate the absence of merged events. Always inspect the all-cluster population too. Histogram ranges and bin widths are adjustable, and underflow/overflow and invalid span/energy counts are reported separately.

### 16.3 Subtab: Plots — Energy by cluster size

The energy spectra of 1, 2, 3, 4 and 5+ constituent hits are displayed using common edges and a dashed marker at the chosen high-energy threshold. For a monochromatic beam of energy E_γ, a cluster containing two fully collected photons would ideally deposit approximately 2E_γ. At 26.5 keV this is 53 keV. Actual recorded sums may differ because of calibration, charge loss, threshold, incomplete collection, fluorescence escape or background. The default 39.75 keV flag simply identifies a population above the main energy scale; it is not a validated discrimination boundary. For another beam energy adjust it deliberately. Use the exact-size main or spatial spectrum tools for individual sizes beyond the grouped 5+ curve here.

A high-energy excess in larger clusters may support the hypothesis of accidental merging. A single hit with high energy can also indicate an electronic or calibration issue, or more than one physical deposition at one pixel. The spectrum alone cannot distinguish these explanations. Compare span, representative locations and reconstructed counts as the charge window varies. The absence of an obvious second peak is not proof that merging is negligible: some merged events could be lower in recorded energy or rejected by validity cuts.

### 16.4 Subtab: Plots — Energy vs temporal span

The 2D histogram has reconstructed cluster energy on x, earliest-to-latest span on y, and cluster count as color. Fully valid-energy clusters with eligible span enter the histogram. The log color scale reveals rare combinations. Energy and span tails can be censored by the chosen plot ranges or the maximum cluster span; inspect their separate counts. A high-energy, long-span population is particularly interesting because it may contain independently arriving photons that were linked through adjacent pixels. However, long-span single-photon charge sharing and detector delays are also possible. No event is classified as definitely merged by a region of this heatmap. A vertical ridge near the beam energy with a broad span may represent ordinary charge sharing. A cluster with span 0 could be a singlet or simultaneous recorded constituent times, not proof of a precise timestamp.

### 16.5 Subtab: Plots — Detected event rate map

For each acquisition with known valid active exposure T_a and event count n_i assigned to representative pixel i, compute `r_i = n_i/T_a`. For all acquisitions the rate map is pooled using exposure-weighted counts rather than averaging maps equally. The unit is reconstructed events per second per representative pixel. It differs from the raw hit rate in the Dead Time and Local Flux tab because a multipixel cluster counts once here. It also differs from incident photon flux because the detector and reconstruction can miss, split or merge events. Acquisitions lacking usable exposure, or failing the exposure consistency checks for the model, are omitted from the rate/model calculation and reported; their event counts can still enter aggregate count/spectrum diagnostics.

A detector-wide average can be misleading when nearly all photons hit a few small port ROIs. Use this map to identify the most locally loaded representative pixels and compare port-specific rates. A bright region can yield an increased coincidence opportunity even when the average rate across 131,072 pixels is low. Examine the local model and dead-time maps as separate diagnostics.

### 16.6 Subtab: Plots — High-energy cluster map

Each pixel's color gives the number of valid-energy reconstructed clusters at that representative coordinate meeting the high-energy threshold. It is a count map, not a rate-normalized fraction. Compare with the representative rate map and local spatial spectra: many high-energy flags at a bright beam spot may simply reflect many total events, whereas high flags at an otherwise dark location could indicate an unusual pixel or background. A zero-valued map in the narrow export population is expected when the selection excludes the high-energy range. Use the all-cluster map and keep its cut/range definition with the figure.

### 16.7 Subtab: Plots — Expected forward pairs map

This plot evaluates a simplified independent stationary Poisson model for accidental forward-neighbor opportunities, using measured nominal reconstructed rates. For each pixel i define

```math
S_i=\sum_{j\in\mathcal N(i)}r_j,
```

where the neighborhood contains the eight distinct adjacent same-chip positions; fewer neighbors are available at a detector/chip edge. It excludes the initiating pixel itself and cross-chip neighbors. For a forward time window w in seconds, the number of neighboring events expected per initiating event is w S_i. The probability of at least one neighbor under independent Poisson arrivals is

```math
p_i=1-\exp(-wS_i).
```

The expected number of forward pairs initiated at pixel i in the acquisition is

```math
M_i=n_i\,wS_i=T_a r_i\,wS_i.
```

A chronological pair is counted once, with its earlier event as initiator. The map colors M_i at initiating representative coordinates. The total expected forward-neighbor pair opportunities are the sum of M_i across pixels and acquisitions. The model also reports the expected number of initiators with at least one forward neighbor, `sum(n_i*p_i)`, and divides by modeled initiator count to obtain the event-weighted probability. Pair count and initiator count need not agree when multiple neighbors are possible. No state or pairs cross acquisition boundaries. A port's initiating event may have a neighbor outside its rectangle; such neighbors are included. The two ROI layouts are reported separately and must not be added as if they represent different acquisitions.

For illustration, an initiating pixel surrounded by eight pixels each registering 1,000 nominal events/s has S_i = 8,000/s. With w = 190 ns, w S_i = 0.00152 and the model probability is about 0.152%. This is an assumed model example, not measured loss. The actual implementation uses each measured pixel rate, not an equal-neighbor approximation.

### 16.8 Subtab: Counts / model / ports

This numerical page is essential to interpret the plots. It provides per-size counts, valid-energy counts, high-energy counts and percentages of valid energy, energy underflow/overflow and invalid/overflowing span counts. It also reports repeated-pixel clusters and extra hits from captured localization where available. For repeated-hit statistics in the selected population, the captured cuts must match the current selection; otherwise they are marked unavailable. Repeated-hit counts are not inferred per port from group totals.

The model summary gives the number of modeled acquisitions and aggregate rates, expected pairs, estimated number and probability of initiating events with a neighbor, and relevant denominators. Port rows include assigned clusters, valid-energy and high-energy counts, detected rate, expected forward pairs and modeled forward-neighbor probability. The acquisition audit lists modeled exposure and omission reasons. Use those coverage fields when comparing reports; a result from only one file is not evidence for an entire experimental run. The **Guide** subtab explains model assumptions. `Save diagnostics JSON…` saves `pnr_merging_diagnostics.json` with the aggregate histograms, maps, settings, ROI geometry, provenance and warnings. `Plot settings…` applies to the currently displayed plot.

### 16.9 What the model does not include

The simple Poisson proxy uses measured reconstructed-event rates, which may already be biased by merging or splitting. Real charge footprints can span several pixels, so interactions with overlapping footprints can merge even when representative pixels are not immediate neighbors. Same-pixel losses, threshold losses, fluorescence, readout congestion, finite exposure edge effects, temporal nonstationarity and synchrotron bunch structure are not represented by the proxy. A low expected pair count is therefore neither a rigorous upper bound nor a direct estimate of lost photons. Do not subtract the modeled pairs from data or use this model as an efficiency correction. Use it together with the actual charge-window sweep, raw dead-time analysis and independent experimental checks. The purpose is a transparent sensitivity/risk estimate under explicitly stated assumptions.

---

## 17. Charge Window Sensitivity

**UI tab:** `Charge Window Sensitivity`  
**Source:** `analysis/window_sensitivity.py`, `ui/window_sweep_panel.py`.

### 17.1 Purpose: test the actual clustering rule

A short link window can leave delayed constituents of one photon in separate clusters. A long link window can join independent neighboring photons. Both effects influence the number of reconstructed events and the sum-energy distribution, and hence the fraction passing the experiment's energy cut. The maximum cluster span remains another independent constraint. This diagnostic deliberately reruns the same existing reconstruction code at different link windows, holding the nominal maximum span and all other settings fixed. It is a sensitivity experiment on the algorithm, not a new production clustering method.

### 17.2 Controls and setup

Reconstruct nominal events and refresh the intended QC selection first. The original raw acquisitions, metadata and calibration must remain accessible. Select one acquisition initially to assess resource use.

| Setting | Default / meaning |
| --- | --- |
| Acquisition | All or a selected file. |
| Object-out / object-in ROI layout | Layout used for selected port union and displayed port counts, if ROIs are loaded. |
| P1–P6 | Defined ports contributing to the selected occupancy union. |
| Charge-sharing windows (ns) | `100,150,170,190,210,230`; adjustable, positive, no larger than the nominal maximum span. |
| Occupancy integration windows (ns) | `10.4,20,50,100,200`; separate from link widths. |
| Occupancy phase [0,1) | 0; fractional temporal bin phase. |
| High energy ≥ (keV) | 39.75; diagnostic flag only. |
| Spectrum bin (keV) | 1. |
| Spectrum max (keV) | 80. |
| Population | All reconstructed clusters or current export selection. Both are calculated. |
| Scope | Detector or selected port union for occupancy plots. |
| Width dropdown | Select a tested occupancy width for the conditional-occupancy-versus-link-window plot. |
| Log y | Display option. |
| 1/2/3/4/5+ hits | Select groups in cluster-size distribution and summed size-selected energy spectra. |

The actual nominal link window is always included, even if omitted from the requested list. The nominal maximum span is inherited from `ProcessedData` and held fixed. If a proposed width exceeds that span, revise the requested list rather than assuming the application increases the span. Without loaded ROIs the detector scope remains available and port results are unavailable. The **Run reconstruction window sweep…** action requests confirmation because it can be CPU/RAM intensive. The ordinary production dataset remains in memory.

### 17.3 Computational method and reproducibility safeguards

For each selected acquisition, the sweep reads the original raw file with the unchanged timing and clipping conventions, then calls the existing calibration/clustering wrapper once per tested width, at fixed nominal maximum span, fallback and worker settings. It does not approximate alternative clusters by applying a filter to the nominal event arrays. It recalibrates hits through the original wrapper for each alternative, prioritizing preservation of the production implementation over maximum efficiency. A nominal rerun must reproduce all nine existing event arrays for the acquisition (x, y, ToA, energy, ToT sum, size, bad-energy count, span and chip) under matching alignment. The comparison uses the exact same original acquisition offsets. A mismatch rejects the report rather than silently comparing incompatible results.

The code checks original calibration SHA-256, selected metadata, raw sizes, ordering and stability during the operation. Historical raw-file hashes are not stored, so this is not a cryptographic verification of original raw bytes; a raw change that preserves nominal output may escape that particular identity check. Keep the original inputs immutable. Alternative arrays are aggregated and discarded rather than written as a set of alternative HDF5 files. Results compare a controlled alternative to the unchanged nominal reconstruction.

### 17.4 Subtab: Plots — Relative photon count

The horizontal axis is the tested link window in ns, and the vertical axis is `100*N(w)/N(w_nominal)` for the chosen population. A value of 100% is the nominal count by definition (unless the denominator is zero, when the ratio is undefined). The nominal window is marked by a vertical dotted line. Inspect both the all-cluster and selected populations; the former includes invalid-energy clusters, the latter applies the current refreshed validity/time/energy cuts to each alternative. These curves need not move in the same direction. Example: a 23 keV cluster split into 6 and 17 keV hits increases the all-cluster count by one while removing the original event from a 20–26 keV population. Conversely a merged pair might have high summed energy excluded by the export filter, reducing both counts. The span constraint and traversal order mean strictly monotonic behavior is not guaranteed for all selections.

Look for a range of window values over which the relevant count changes are acceptably small. A stable plateau is evidence of robustness over that range, not proof of correct cluster formation. All choices could share a systematic bias; independently compare energy, span, occupancy and model diagnostics.

### 17.5 Subtab: Plots — Cluster-size distribution

Each enabled group (1, 2, 3, 4, 5+) gives its absolute reconstructed cluster count versus link window. A shorter link window may create more small clusters, whereas larger windows may permit larger connected clusters. Changes in group counts explain why the total changes. Do not interpret `5+` as exactly five or as a number of independent photons. The plotted groups are retained here for efficient comparative aggregation; the main exact-size spectrum can be used to examine a nominal rare size in more detail. The total count can be stable while size distribution shifts; check both.

### 17.6 Subtab: Plots — Energy spectra

The x-axis is reconstructed summed energy; y is valid-energy cluster count per bin. For each tested link window, one curve is the sum of histograms of the checked size groups. Selecting only singlets compares singlet spectra across all tested windows; selecting all groups compares the whole valid-energy spectra. The population selection still applies. Common bin edges allow a direct bin-by-bin comparison. A short window may create low-energy fragment peaks, and a longer window may build higher-energy candidates. This is especially informative before the production energy cut. Do not treat changes in histogram peak positions as independent absolute calibration corrections; they arise from a change in clustering of the same raw hits. Use common bins and inspect selected population counts.

### 17.7 Subtab: Plots — High-energy fraction

For each link width, the fraction of valid-energy clusters meeting the adjustable high-energy threshold is plotted as a percentage. This differs from relative count and from a fraction of all clusters when failures exist. It can increase as more spatially adjacent independent events merge, but other factors can contribute and selection can suppress the tail. If the export upper bound is below the high-energy threshold, the selected fraction is zero when there are valid selected events. Investigate the all-cluster result; no high-energy flags are used to automatically correct counts or choose a production window.

### 17.8 Subtab: Plots — Port photon counts

If ROI definitions were supplied, the plot gives the nominal-localization photon counts for each defined port in the chosen layout versus tested link width. The underlying report retains both alternative ROI layouts separately and the selected union. The checkbox selection defines the union for occupancy, not a decision to omit other defined ports from the per-port plot. A change in accepted count can result from cluster splitting/merging, different representative positions, changed summed energy, or changed earliest timestamp relative to the cuts. This is an actual alternative reconstruction comparison rather than a localization-only tolerance test. In particular, a tiny absolute count change in a dark port may be relatively important. Do not sum object-in and object-out layout counts for one acquisition.

### 17.9 Subtab: Plots — Conditional occupancy vs link window

Select detector or port-union scope and an integration width from the width dropdown. The y-axis is detected `100*P(N=1 | N≥1)` and the x-axis is the link window. All widths use complete half-open bins inside each acquisition and the same phase, selection bounds and exposure rules described in Section 15. Unknown configured duration is omitted from occupancy. This directly tests whether the nominal claim about a single-photon regime depends on the clustering window. An apparent improvement for a longer link window might come from merging two photons into one event, so high conditional purity alone is not a criterion for selecting a window.

### 17.10 Subtab: Plots — Conditional occupancy vs integration window

Here the axes are reversed in purpose: x is photon-statistics integration width, y the detected conditional single probability, and each curve represents one alternative link window. Compare the curves at the scientifically relevant widths. This shows whether the inference of temporal occupancy is robust over both the reconstruction and analysis time scales. The fixed maximum span can constrain the effect of increasing link width. Consider the count changes and high-energy population simultaneously; a flat occupancy curve may conceal an appreciable selection change.

### 17.11 Subtabs: Counts and occupancy; Guide; export

The numerical summary lists the nominal window and fixed span, tested link widths, span-rejected links, coverage of occupancy, cluster and valid-energy counts, high-energy counts, grouped sizes, relative counts and (when supplied) per-port and union counts. It reports W_0/W_1/W_2/W_3+ and photons in complete bins for each integration width and scope. Some count/spectrum records can be available even when exposure-dependent occupancy is not. The Guide page outlines assumptions and safeguards. `Save aggregate JSON…` writes `charge_window_sensitivity.json`, including acquisition coverage, settings, hashes, all tested values, aggregate spectra and occupancy. `Plot settings…` changes the active display labels. The nominal event dataset and production HDF5 remain unchanged. To adopt a different link window deliberately, enter it in the main reconstruction sidebar, reconstruct a new nominal dataset and repeat the matching captures.

---

## 18. Dead Time and Local Flux

**UI tab:** `Dead Time and Local Flux`  
**Source:** `analysis/dead_time_diagnostics.py`, `ui/dead_time_panel.py`.

### 18.1 Why this requires raw hits

Pixel electronics can be occupied by a hit even if that hit is later rejected by photon energy calibration or a reconstructed-energy filter. Dead time is a hardware/electronics issue, not a clustering parameter. A photon arriving while a pixel is busy may not be recorded independently. The software cannot recover that missing electronic hit. This tab therefore rereads original raw hit files with the unchanged timestamp decoder and computes per-pixel loading, time intervals, model consistency and estimated loss of *pixel hits*. It does not use reconstructed photon energy as a filter, and a dead-time loss estimate is not an estimate of lost incident photons.

### 18.2 Recovery model and controls

The implemented nominal recovery model is the recorded ToT pulse duration plus fixed overhead. The source code cites T. Poikela et al., Timepix3, JINST 9 C05013 (2014), <https://doi.org/10.1088/1748-0221/9/05/C05013>, for the nominal ToT + 475 ns description. The parameters are adjustable; the software has not independently measured the actual recovery curve of this specific camera. For raw hit q:

```math
\tau_q=(T_q\,c_{\rm tick}+c_{\rm overhead})\ \mathrm{ns},
```

where T_q is raw ToT in counts, default c_tick = 25 ns, and c_overhead = 475 ns. For example, ToT = 30 yields nominal busy duration 1,225 ns = 1.225 µs. This is different from the 1.5625 ns ToA increment and the 190 ns example charge window. A per-pixel dead time of order a microsecond does not mean all pixels are simultaneously dead; independent pixels can continue registering distinguishable events.

| Control | Default / purpose |
| --- | --- |
| Acquisition | All or one file. |
| Population | Full raw exposure or preview time cut (no energy cut). Both calculated. |
| Fixed overhead (ns) | 475. |
| Raw ToT tick (ns) | 25. |
| Gap bin (ns) | 25. |
| Gap maximum (ns) | 10000. |
| Flag tolerance (ns) | 3.125; accounts for small comparison discrepancies when flagging, not for shortening busy intervals. |
| Calculate raw hit diagnostics | Rereads raw hits, calculates both populations and maps. |
| Log count / color scale | Initially enabled. |

Gap maximum must be an integral multiple of width with 1–20,000 bins. Positive finite overhead, clock tick and histogram sizes and nonnegative tolerance are required. Run after normal reconstruction and a preview refresh, leaving source files and `.info` metadata accessible. There is no energy inversion or new photon clustering in this operation. The original acquisition ordering and metadata/file-size checks are used. Unlike the contiguous production reader clipping, the diagnostic rereads without tail clipping, audits raw records outside configured exposure, and applies its own half-open full/time-cut intervals to the analysis; pre-cut hits are kept to establish history.

### 18.3 Time populations and per-pixel state

For the full raw population use `[0, configured duration)` in each file's local time. For the preview time population intersect that active interval with the refreshed aligned start/end cut translated into acquisition-local time. Both are half-open; no energy cut is applied. With unknown duration, counts and measured gaps remain available but exposure-dependent busy fractions/rates/loss proxies are not inferred from the last timestamp. State is reset for each acquisition. The model assumes pixels initially live at the acquisition start because no prior history is recorded.

The sorted raw stream is traversed once, keeping previous arrival time and modeled interval endpoint for each of the 131,072 physical pixels. The raw pixel index is mapped to global detector coordinates for display. For a new hit at time t, the preceding same-pixel gap is t minus the preceding recorded hit's time. A hit before the selected lower time bound can contribute a preceding gap and busy time extending into the selected interval. Do not simply crop the stream before building the dead-time state.

### 18.4 Subtab: Plots — Same-pixel inter-hit gaps

The x-axis is time since the previous registered raw hit on the same physical pixel (ns); y is raw gap count. Only gaps associated with a hit in the analyzed interval enter the histogram. The first observed hit of a pixel with no earlier hit does not have a measurable gap. Values beyond the histogram range are counted as overflow. This is not the adjacent-pixel histogram in Section 9: it explicitly uses the same pixel, not neighbors. The gap distribution reveals short separations inconsistent with an assumed recovery interval, and long gaps reflecting local rates. Its shape also depends on source timing and pixel illumination. A histogram of pooled gaps is not a direct measurement of the hardware dead-time distribution because ToT and flux vary by pixel and hit.

For each hit, compare the measured gap to the previous hit's assumed busy duration. A short-previous-gap flag occurs if the gap plus tolerance is shorter than that duration. A busy-overlap flag occurs if the new hit begins before the end of the accumulated busy interval, beyond tolerance; this can reflect an earlier long pulse even when the immediately preceding interval is shorter. These are model-inconsistency indicators, not automatically rejected raw records. The tolerance only affects flags. Increasing it to hide substantial incompatibilities is not validation of the model.

### 18.5 Subtab: Plots — Raw hit counts and Raw hit rate

The raw hit count map records every raw hit in the population at its physical pixel, regardless of its subsequent role in any photon cluster. Multiple pixels in a charge-sharing event each contribute. This is a different spatial observable from the representative-photon Detector image and PNR rate map. The raw hit rate map uses known exposure hit counts divided by total known positive exposure; unknown-exposure files still contribute to raw counts and gaps but not to exposure-dependent rates. Rates are events/s per physical pixel, and port totals sum the raw-hit rates of physical pixels in their rectangles. Pixel loading can be much higher than the representative-photon rate because each photon can trigger multiple electronics channels.

Compare the maximum raw pixel rate with the nominal busy duration. A very high local rate can yield appreciable electronics loading even when the full detector average is small. Spatial hot spots may reflect genuine illumination or detector artifacts; use spectral and timing information to investigate. Raw rate is neither true incident flux nor a photon-number statistic.

### 18.6 Subtab: Plots — Modeled busy fraction

Each recorded hit q on pixel p creates an assumed busy interval

```math
B_{p,q}=[t_q,t_q+\tau_q).
```

Clip the **union** of these intervals to the selected active exposure before calculating total busy time. Overlap must not be counted twice. Example: intervals [100,200) ns and [150,250) ns cover 150 ns, not 200 ns. When selecting [175,300) ns, their intersection with the exposure covers 75 ns; pre-cut history is therefore important. Define `f_p = busy time / exposure`. The map displays 100 f_p as percent, with exposure-weighted pooling over available acquisitions. A pixel with zero recorded busy intervals can have a modeled busy fraction of zero, but this does not imply unit detection efficiency or prove that no photons were missed for other reasons.

The modeled busy fraction describes time occupied by recorded pulses under the assumed recovery model. It is not a measured lost-photon percentage. The mean busy fraction of a port averages across its pixels; its maximum pixel busy fraction identifies the most loaded pixel in the pooled map. An average can conceal an intensely illuminated center pixel, so examine maximum and spatial distribution.

### 18.7 Subtab: Plots — Busy-overlap flags

The color shows the number of recorded hits beginning inside a previously modeled busy interval beyond tolerance, at the relevant physical pixel. Short-gap and overlap counters are both reported in the underlying numerical data. Overlaps contradict an ideal nonparalyzable interpretation of the assumed intervals, so the program excludes affected pixel/acquisition histories from the loss model. It also treats saturated ToT (1023) as problematic because a saturated measurement may not identify the true pulse duration. A saturated or inconsistent pulse before the selected interval ends, including pre-cut history, conservatively invalidates the loss estimate for that pixel/acquisition even when the specific hit is outside the selected lower bound. The data themselves are not removed or corrected. Investigate clock ordering, ToT behavior and manufacturer specifications if flags are widespread.

### 18.8 Subtab: Plots — Estimated lost pixel hits

For each model-eligible pixel/acquisition with known exposure T, observed hit count n and modeled busy fraction f < 1, the code estimates the unrecorded would-be *pixel* triggers under a stationary independent Poisson and nonparalyzable-response approximation:

```math
\hat L=n\frac{f}{1-f}.
```

The idea is that a stationary arrival stream samples the live fraction 1 − f, so an estimated underlying count is `n/(1-f)` and the difference is the proxy loss. This formula is a model, not a direct observation of missed hits. For example, n = 10,000 and f = 0.01 gives approximately 101 modeled lost pixel hits, not 100% reliable knowledge of 101 missing photons. Values are estimated expectations and need not be integers. The calculation is per pixel and per acquisition, then summed; do not apply the nonlinear formula to a simple average fraction over heterogeneous pixels. Pixels with no remaining live time, invalid histories or unknown exposure are omitted from the corresponding model estimate. The report includes eligible observed hit counts and an estimated loss fraction relative to `eligible_hits + estimated_lost_hits`, where defined.

The map of estimated lost hits masks pixels with no model-eligible exposure. This prevents an unavailable estimate from being presented as a measured zero. Nevertheless, an apparently zero loss value can mean genuinely low loading, no hits, or partial coverage; inspect the eligibility map. In a CdTe detector, losing one constituent raw hit of a charge-sharing cluster can distort its energy/position without entirely losing a photon. Conversely, two photon deposits can produce a single electronic response. It would be incorrect to subtract or add the lost-pixel proxy directly to photon-event counts. No automatic correction is applied.

### 18.9 Subtab: Plots — Model-eligible exposure

The color represents summed eligible pixel-seconds for each physical pixel (seconds of accepted exposure for that pixel, not hit count). This is distinct from the raw exposure, modeled busy fraction and probability of a new photon arrival. A pixel with reduced eligible exposure may be absent from some acquisition-specific model estimates even though it contributed recorded raw hits. The report also gives a coverage fraction based on eligible hits versus known-exposure hits; exposure coverage and hit coverage are not interchangeable. Use this map to assess whether a small estimated loss is actually supported by adequate model coverage.

### 18.10 Subtabs: Counts / ports / model and Guide

The numerical summary includes raw hits, gaps and overflow, short/overlap flags, saturated hits, model-invalid-history counts, known exposure hits and acquisitions, configured exposure, average/maximum busy fractions, eligible hits/exposure, modeled loss and loss/coverage fractions. ROI rows list each alternative layout and port, raw counts, total raw-hit rate, mean and maximum busy percentage, lost pixel-hit proxy and eligible hit fraction. Read percentages in their labeled units; the coverage fraction is reported as a fraction in the text/JSON. The acquisition audit lists raw record totals, records outside configured exposure and timing warnings. The Guide states assumptions and model exclusions. `Save report JSON…` writes `dead_time_diagnostics.json`, with aggregate maps and per-acquisition information. `Plot settings…` changes only the selected plot.

### 18.11 Interpretation and hardware limitations

The simple dead-time model assumes independent stationary would-be raw pixel triggers, a nonparalyzable response, initially live pixels, and the chosen ToT/overhead convention. Synchrotron bunching, correlated charge-sharing hits, readout congestion, threshold effects, saturated/incomplete pulses, time walk, timing errors, unobserved previous history and nonstationarity can violate these assumptions. A reported low modeled loss does not prove that photons were detected with unit efficiency; a large estimate is evidence to investigate the operating regime, not an experimentally measured loss correction. Separate hardware dead time from the event separation achievable by spatially multiplexed pixels. Compare actual local rate and coverage for both bright and dark ports; do not rely solely on a detector-wide average.

### 18.12 Spot stability and physical loading

**Source** — `analysis/dead_time_diagnostics.py`, `analysis/spot_stability.py`, `ui/dead_time_panel.py`, `ui/loading_panel.py`, `ui/loading_plots.py`.

**Maps only** retains the two original raw populations and their port summaries. For segmented results load the port JSON and choose **Maps + Object Out spots** or **Maps + Object In spots** before clicking **Calculate raw hit diagnostics**. The extra calculation shares the map reread. It covers every defined port in that layout. Loading the geometry after reconstruction is sufficient for these post-reconstruction statistics.

| Control | Meaning |
| --- | --- |
| Acquisition | All selected files or a single filename for both map and pixel calculations. |
| Segment (s, 0 = file) | Default 10. Enter 1, 10, 30, 60 or another positive duration, or 0 for the selected part of each acquisition. Restart at each file's selected gate. Retain the last partial segment with its actual exposure. |
| Extra padding (px) | An integer 0–32 on each side of each ROI. Zero gives the original boxes. With padding 2 the region list includes both P1 and P1 +2, and similarly for other defined ports. Clip at the assembled image edges. Overlapping padded boxes are independent views. Never sum their counts as disjoint ports. |
| Photons · preview energy / valid, no range / all clusters | Selection for **representative localizations only**, using the three energy conventions in Section 9.5. No raw hit disappears because of this selector. |
| Spot stability → region and plot | Change the cached port, padding choice and view. **Use peak pixel** copies the observed global winner to the pixel controls. |
| Numbers and coverage | Read totals, physical coordinates, chip and zero-based local matrix index, hit shares, rates, coverage and flagged histories. The segment list includes start, end, coordinates, unreliable leads, two rates and centroid. |
| Save report JSON… / Save JSON / CSV… | The map button and spot JSON both save the full dead-time report with all computed regions. CSV on the spot view gives a pixel table for maps, segment-by-pixel rows for time views, or rate-group counts and fractions for distribution views. |

**Spots and Pixel recovery always use refreshed preview time**. The Full raw exposure / Preview time cut switch on **Plots** only changes the original maps, pooled gap view and their summary. The spot calculation intersects each configured file exposure with the half-open preview. It uses that same half-open gate for representative photons so that the two segment tables align. A photon exactly at the upper time cut is therefore excluded here even though the production HDF5 cut is inclusive. Neither energy validity nor a port membership test on a cluster filters raw hit counts. Inspect clock warnings even if nominal durations are known. Without usable exposure a spot time series is unavailable.

For each region of M pixels let Hₚ be the physical records at pixel p, H their total and A the sum of intersected exposures. The individual rates are Hₚ/A, the total rate is H/A and the per-pixel mean is H/(MA). The median and maximum use all M rates, including zeros. The winner maximizes observed Hₚ. Its fraction is Hₚ/H. The same calculation on each segment uses its own exposure and total. For every pixel the report stores a separate count and rate of photon candidates whose **representative** pixel is p. These populations can differ for charge sharing, finite energy selection and changes in representative position. A neighboring hit might affect a cluster assigned inside the aperture. A spatial coincidence alone cannot identify such a constituent.

**Tracing the peak to the physical records**

1. `core/t3p_reader.py::load_advacam_t3p` returns acquisition-local times, raw ToT and physical matrix indices. `analysis/dead_time_diagnostics.py::raw_files` selects the files and supplies the exposure and preview gates. `capture` collects physical counts, gaps and the union of modeled busy intervals clipped to the gate. Earlier hits in the same file can contribute recovery history without adding to the selected hit count.
2. In `analysis/spot_stability.py`, `SpotAccumulator.add` passes those original indices to `_raw_bins` and verifies the summed segment counts against `capture`. Its separate `_photons` path collects representative positions. `SpotAccumulator.finish` computes physical rates and calls `stability`, which uses `hottest` on pooled and per-segment raw counts. The segment wins, hit fractions and centroid all use those physical counts. The maximum count and maximum rate identify the same pixel because all pixels in the box share the exposure.
3. **Use peak pixel** calls `LoadingView.winner` for the selected region, including any chosen padding. `DeadTimePanel.pick` copies that winner's physical x,y into **Pixel recovery**. `analysis/pixel_recovery.py::pixel_report` inspects hits for the selected matrix index in each acquisition. Model eligibility affects the loss estimate only. A flagged pixel can still win.
4. `comparison_input` and `compare_spots` preserve each measurement's raw winner and look up both physical coordinates in both raw maps. To verify a winner visually choose the same acquisitions and preview in **Detector image → Raw physical pixel hits**, then inspect the appropriate box. A representative photon peak can be elsewhere.

| Plot | How to read it |
| --- | --- |
| Raw hit rate map | Hz of physical triggers observed at each detector x,y. Check the nominal box and its padded neighbor pixels. A compressed response can change which pixel appears brightest. |
| Representative photon rate map | Hz of representative cluster positions under the selected photon rule. Compare spatial support with the physical map. |
| Hottest segment frequency | Number of nonempty segments won by each pixel. A partial segment has one vote. Ties are resolved in increasing y then x order and flagged. |
| Hottest coordinates | Separate x and y versus aligned segment midpoint. Red crosses flag uncertain leads. Empty segments have no winner. |
| Hottest and global peak rate | Segment maximum Hz and rate at the one pixel that maximizes the pooled raw counts. A change in their separation can indicate motion, tied peaks or noise. |
| Pixel hit fractions | Each column is one chronological segment. Each row gives a physical pixel's share of the region's raw hits. Empty columns are undefined. Up to 32 rows use x,y labels, otherwise use the zero-based y-then-x table order. Use the exported start/end times to locate file gaps. |
| Raw centroid | Two axes show ΣHₚ xₚ/H and ΣHₚ yₚ/H per segment at aligned midpoints. These are weighted means of detector coordinates, sensitive to clipping and background. Empty segments have no centroid. |
| Raw and representative rates | H/segment duration and representative candidates/segment duration, both in Hz. Changes in hit multiplicity or energy acceptance can move one series without an equivalent change in the other. |
| ToT by ROI raw rate | Raw pulse population in groups of 16 ToT counts, starting at count 0. Multiply group edges by the configured clock tick. |
| Cluster size by ROI raw rate | Representative clusters in sizes 1 through 9 and an inclusive 10+ category. |
| Energy by ROI raw rate | Valid reconstructed summed energies in 1 keV bins on [0,60), with underflow and overflow. In all-cluster mode unresolved candidates enter localization and size counts but cannot supply a valid energy. A narrow cut can conceal changes outside the accepted band. |

The last three plots use equal-width groups of the observed segment rate, up to ten groups (one for a constant rate). Pool the counts of all segments in a group and divide by the column sum to compare shapes. Empty columns are blank. The group counts and number of segments are exported. In the CSV, group indices start at zero. For energy, 0 is underflow, 1 through 60 are [0,1) through [59,60), and 61 is overflow. Sorting by an observed rate shares counting noise with the response. Differences in beam population, phase, selection, spot drift and charge collection can all mimic nonlinearity. No other port supplies calibrated incident flux. Aligned start/end and acquisition index allow a later independent flux record to be joined to these segment counts with a verified time origin, exposure and attenuation.

**Uncertain leads.** Let a and b be the highest and second-highest observed counts. A lead `a − b ≤ 2√(a+b)` is flagged using the scale of a difference of independent Poisson counts. An empty segment is flagged without assigning a winner. This screening convention ignores the selection of the maximum among many pixels, correlations, shared charges and departures from Poisson behavior. It gives no calibrated confidence level. A persistent lead can coexist with saturation. Compare centroid, absolute rates, coverage and neighboring shares before attributing apparent motion to optics.

### 18.13 Investigating a low eligible-hit fraction

The recovery model in Sections 18.6–18.9 is unchanged. If a single saturated ToT of 1023 or a single accumulated-interval overlap beyond tolerance occurs before the gate closes, the model excludes **all selected hits on that pixel in that acquisition**. A large population thus gives many opportunities to fail the history check. For example, a single incompatible overlap on a pixel contributing 80% of one port's hits can remove that entire 80% from that file's model estimate. The example illustrates the rule, without assigning a cause to a real dataset. The pixel continues to contribute to observed rate, busy union and spot stability.

Read **Spot stability → Numbers and coverage**. For every excluded pixel and file compare saturation/overlap flags through the cut with the flags inside the cut, the number of selected hits and the busy seconds versus gate duration. The four disjoint `excluded_hits` categories count all affected **hits**, grouped by saturation history alone, overlap history alone, both flags, or no positive live time without either flag. `pre_cut_flags_only` is a subset where the flags were entirely before the selection and positive modeled live time remained. Do not add this subset twice. Hit coverage is eligible selected hits divided by selected hits. The original map reports eligible seconds separately. The two can differ dramatically for a concentrated beam. Look for repeated coordinates and compare the same physical channel between files, without relaxing a tolerance to force a higher coverage number.

### 18.14 Pixel recovery

Choose **Detector x** (0–511) and **Detector y** (0–255), click a pixel in a detector map under **Plots** or a coordinate map under **Spot stability**, use **Use peak pixel**, or copy a comparison peak as in Section 18.16. Disable Pan and Zoom before picking. The optional **trigger Hz** is an external estimate of an underlying single-channel trigger rate. Leave it blank if unknown. Click **Inspect pixel · preview time**. This separate background reread inspects that physical channel on the **current** dataset, even when the coordinates came from a different saved measurement. It works without a port file. Save each result before changing pixel, rate, acquisition, model parameters, segment length or preview.

The gate and initial history follow Section 18.3. For successive recorded hits i and i+1 on this channel in one file, assign the gap to the segment containing i+1. Use the **preceding** ToT.

```math
\Delta t_i=t_{i+1}-t_i,\qquad
\tau_i=\mathrm{ToT}_i\,c_{\rm tick}+c_{\rm overhead},\qquad
t_{\rm live,i}=\Delta t_i-\tau_i .
```

All three quantities use ns in the export. A negative available time means the next recorded hit preceded the modeled recovery. The previous-pulse test and accumulated-union-overlap test are distinct, with the same flag tolerance as before. An incoming gap and part of a busy interval may originate before the time cut. Segment boundaries retain history, file boundaries reset it. The last hit supplies a pulse duration but cannot supply an outgoing gap without an observed successor.

**Numbers and coverage** includes hit count, observed rate, busy fraction, gap mean, 1st, 5th, 50th, 95th and 99th percentiles, mean/median ToT and recovery, overlap/short-gap/saturation totals, eligible hits and seconds, both coverage fractions, file warnings and model predictions. Percentiles use linear interpolation between order statistics and include gaps beyond the display limit. Up to 500,000 gaps are handled directly per accumulator. Above that, multiplicities at distinct native tick separations give the same order statistics without a growing list of hits. The new gap statistics, density and available times round differences to the nearest 1.5625 ns to remove floating subtraction noise. The original histogram and consistency flags retain the original floating comparison rules.

| Plot | Population, axes and purpose |
| --- | --- |
| Raw hits by segment | Counts versus midpoint. A short final segment can have fewer counts at the same rate. Segment Hz is in the export. |
| Inter-hit gaps | Existing same-pixel bin width and maximum applied to this channel. Switch **Log gap** to use a logarithmic x-axis through positive bin centers. **Log y / density** changes counts or the density color scale. Inspect overflow in the summary. |
| ToT pulse / Nominal recovery | Counts at each of the 1,024 possible pulse durations or the same durations shifted by the overhead. The maximum code is retained and flagged. |
| Available time after recovery | Counts of signed available times on a symmetric log time axis. Negative values occupy linear bins down to minus the longest nominal recovery, nonnegative times have a first bin to one tick then logarithmically spaced bins. Bin widths vary, so a constant density would not plot as flat counts. Exponential curves integrate over those same bins. |
| Recovery vs subsequent gap | 128 × 128 count density, recovery ns on x and subsequent gap ns on y up to the configured gap maximum. Long separations outside this display are included in the percentiles. |
| Busy fraction | Union length inside each segment divided by segment exposure. A pulse can occupy more than one segment even when the later segment contains no hits. |
| Gap percentiles | 5th, median and 95th percentile in ns versus midpoint, undefined without an incoming gap. |
| ToT by pixel raw rate | Same 16-count groups and rate grouping as Section 18.12 for this physical channel. |
| Additional trigger prediction | Hit-weighted model probabilities from Section 18.15. Missing estimates are omitted. |

**Save JSON / CSV…** in this view saves `ifm.pixel_recovery` with parameters, files, coordinates, segment tables, pulse and gap statistics and model scope, or the table underlying the displayed plot. Nonnegative timing curves use actual bin boundaries in the CSV. Without configured exposure the raw hit and gap summaries remain usable but exposure-dependent trends and rates are unavailable.

### 18.15 Probability of a further potential trigger

Under independent homogeneous Poisson arrivals at a pixel, the probability of at least one potential additional trigger in a nominal recovery of τᵢ seconds is `1 − exp(−λ τᵢ)`. Evaluate this over **all recorded ToTs** in the selected gate using the exact per-file pulse histogram, including the final hit's full nominal duration. Busy fractions instead clip the union at gate boundaries. With nₐₖ hits at ToT code k in file a,

```math
\bar P=\frac{\sum_{a,k}n_{ak}\,[1-\exp(-\lambda_a\tau_k)]}{\sum_{a,k}n_{ak}}.
```

In general this differs from evaluating the formula at mean ToT. A saturated code can underrepresent the true duration. The histogram is itself conditional on a recorded hit. Results use the following rates.

| Key | Definition and coverage |
| --- | --- |
| `observed_reference` | Recorded physical hit count divided by selected known file exposure. A reference approximation, potentially depressed by losses. |
| `supplied` | Optional external Hz used for each acquisition. The underlying input remains an assumption even when the nominal recovery model fails. |
| `inferred_nonparalyzable` | For an eligible pixel/file with hits and no timing warnings, use n/(A−B) = λobserved/(1−f), with A in seconds, B clipped union busy seconds and f = B/A. This is consistent with the original n f/(1−f) loss proxy. |

The inferred rate treats the observed live exposure as available to a stationary Poisson process and assumes missed triggers do not prolong recovery. No inferred rate is reported with unknown exposure, incompatible history, no live time or any file timing warning. The original eligibility statistics remain visible even where the stricter timing check suppresses inference. A pooled prediction cannot silently discard unsupported files with hits. No hits gives no pulse-weighted prediction. Inspect the individual file rates before interpreting a pooled result. Very little live time or very few hits can make the estimate unstable even when computable.

For model consistency, a positive rate λ predicts exponential waiting after recovery. In each nonnegative interval [a,b) in seconds the reference count is the number of observed nonnegative waits in that file times `exp(−λa) − exp(−λb)`. Sum the file contributions. Negative waits remain visible but receive zero expected count. There is no finite-gate censoring correction, formal fit significance or independent estimate of missed triggers. The synchrotron bunch pattern, time walk, saturation, unknown prehistory, changing rates and readout constraints can invalidate this approximation. A deficit of short recorded gaps can arise precisely because a channel was unavailable. It cannot exclude additional incident photons. Loss of a constituent may change energy, localization or cluster acceptance without eliminating the reconstructed photon. No correction is applied to any production count.

### 18.16 Compare JSON and performance

Save one **Dead Time** JSON with spot statistics for each physical configuration. Open **Compare JSON**, click **Load A JSON…** and **Load B JSON…**, and choose a common region. Use the standalone map/spot reports, not a consolidated QA or single-pixel JSON. Check the source filenames, chosen layout, acquisition exposure, model and photon cuts. The comparison displays each observed winner and whether the detector coordinates match. Empty regions have no comparable winner. Different coordinates produce two groups of bars. Each group compares the raw rate of **that very same pixel** in A and B, using the full time-cut maps even outside the other ROI. The table adds absolute hits, busy fractions and eligibility. **Use A peak** and **Use B peak** copy coordinates for detailed inspection on whichever dataset is currently reconstructed. **Save comparison…** writes the selected comparison as JSON. Matching coordinates do not prove equal incident populations or linear response. Different coordinates can arise from motion, ROI definitions, fluctuations, saturation or defects.

The loader retains compact comparison summaries and numerical maps without retaining either raw acquisition. The map/spot scan and individual-pixel scan each read and sort one original file at a time. Spot histograms and pixel distributions aggregate in bounded chunks. The spot and pixel segment limit is 5,000 per acquisition. Spot storage is guarded at eight million segment cells, counting selected physical pixels plus 136 histogram groups per displayed rectangle per segment. If the guard trips, increase segment length or reduce padding. **Cancel raw scan** takes effect between file reads, compiled capture passes or chunk operations. A read, sort, compilation or current pass may need to finish. Reports with full maps can be tens of megabytes. Use a distinct filename for each state and configuration.

---

## 19. ROI Size Sensitivity

**UI tab:** `ROI Size Sensitivity`  
**Source:** `analysis/roi_size_sensitivity.py`, `ui/roi_size_panel.py`.

### 19.1 Scientific purpose

The IFM experiment treats a 4 × 4 pixel selection as a software-defined slit/aperture. Choosing a smaller region can reject signal photons and reduce detected occupancy; choosing a larger region can accept more signal, scattered photons and background. A change in the conditional single-photon probability with aperture size is therefore not automatically a reconstruction error. It may be a physical consequence of changing the spatially selected population. The purpose of this diagnostic is to quantify that dependence, and separately assess the localization boundary ambiguity for each aperture.

Unlike the Spatial Energy Spectra tab, which uses only nominal representative positions, this tool needs constituent-hit information to calculate the candidate membership intervals for resized regions. The nominal clustering must therefore be repeated with different diagnostic ROI masks. All reruns use the original reconstruction settings; the production positions, timestamps, energies and event list are not changed. The alternative apertures do not overwrite the main ROI JSON or become a permanent export filter.

### 19.2 Geometry, center and validation

The selected source layout must consist of nominal 4 × 4 rectangles (or undefined ports), with each rectangle within one chip. For a nominal half-open box `[x0,x1,y0,y1]`, its pixel-center coordinates are

```math
x_c=(x_0+x_1-1)/2,\qquad y_c=(y_0+y_1-1)/2.
```

For an even square side s, set the new lower bounds to `(x0+x1−s)/2` and `(y0+y1−s)/2`, and the exclusive upper bounds to lower plus s. This preserves exactly the center of the original selection. Odd side sizes are not allowed because they would require shifting the center by half a pixel. The nominal side 4 is always included. Every resized port must remain within the detector and original chip, and all defined ports in that layout must remain disjoint. Invalid sizes are rejected rather than silently clipping, shifting, or overlapping masks.

Example using the supplied Port 2 definition `[114,118,207,211]`:

| Side length | x integer pixels | y integer pixels | Nominal physical side at 55 µm pitch |
| --- | --- | --- | --- |
| 2 | 115–116 | 208–209 | 110 µm |
| 4 | 114–117 | 207–210 | 220 µm |
| 6 | 113–118 | 206–211 | 330 µm |

The center remains (115.5,208.5). A two-hit cluster at `(117,208)` and `(118,208)` with equal energies lies wholly outside the 2 × 2 aperture, crosses the 4 × 4 boundary and lies wholly inside the 6 × 6 aperture. The same raw cluster can therefore have different port-membership ambiguity for different aperture dimensions without any change to its reconstructed position. This is why a count-only spatial rebin cannot replace the boundary sweep.

### 19.3 Controls and limits

Load a valid main ROI JSON, reconstruct nominal events, refresh the intended cuts, and choose the layout and acquisition(s). Start with a single acquisition to establish runtime and memory requirements.

| Setting | Default / interpretation |
| --- | --- |
| Acquisition | All or one selected acquisition. |
| Object-out / object-in ROI layout | One source layout to resize; alternatives are not added together. |
| Ports in union | Check one or more defined ports for union results. |
| Centered square sides (pixels) | `2,4,6`; positive even integers, up to 256, subject to actual geometry constraints. At most 12 distinct sizes including 4. |
| Candidate energy margins (keV) | `0,0.1,0.5,1`; up to 32 distinct finite nonnegative values including zero. These are independent of the earlier localization capture list. |
| Integration windows (ns) | `10.4,20,50,100,200`; up to 30 positive finite values. |
| Occupancy phase [0,1) | 0; fractional bin phase. |
| Spectrum bin (keV) | 1. |
| Spectrum max (keV) | 80; must contain an integral 1–2000 bins. |
| Population | All reconstructed clusters or current export selection; default export selection. |
| Scope | P1–P6 or Selected port union. Default union. |
| Margin | Choose a tested energy tolerance for the boundary plots and numerical details. |
| Window | Choose a tested integration width for occupancy-versus-size. |
| Log y | Display option; not a change to calculation. |

Click **Run centered ROI sweep…** and confirm the expensive operation. The tool rereads each selected raw acquisition and invokes the unchanged nominal reconstruction with the existing boundary observer for each size. The raw-to-calibration hash, file metadata, nominal offsets and array equality safeguards are the same principle as in Charge Window Sensitivity. Every nominal rerun must match all nine production event arrays. Geometry is evaluated only for the selected source layout; an internal duplicate of that layout for the observer is not counted twice. The original source ROI file hash is recorded separately. For each size, it accumulates count, valid spectrum, under/overflow, active-exposure count, rate, occupancy and per-port boundary metrics. Alternative arrays are discarded. Capture need not have been previously performed for these alternative sizes, because the tool collects new information in its controlled reruns.

### 19.4 Subtab: Plots — Photon count

The x-axis is square aperture side s (in pixels), the y-axis is the number of reconstructed events in the chosen scope and population. For nested valid regions and fixed reconstruction/cuts, the nominal count cannot decrease with increasing side length. This makes the plot a useful check of whether the aperture captures the main beam footprint. A dark port's count may be sensitive to small amounts of background accepted by a larger region. The count is not normalized by aperture area or exposure. Consider separately the selected port and the union: the union deduplicates events inside multiple selected regions, although geometry validation prevents overlaps here.

### 19.5 Subtab: Plots — Relative photon count

The y-axis is `100*N(s)/N(4)` using the same scope and population for each size. The nominal 4 × 4 value is 100% when its denominator is nonzero. This presentation makes bright/dark port changes easier to compare, but a large percentage based on very few nominal dark-port events can be unstable. If the nominal count is zero, the ratio is undefined. A plateau at 4 × 4 and larger sizes may indicate that most measured signal is contained in the chosen aperture, but does not by itself distinguish signal from background or establish the true beam width.

### 19.6 Subtab: Plots — Boundary ambiguity (%)

Select an individual port and a captured margin. The y-axis is the percentage of fully usable clusters touching that port whose candidate positions cross its resized boundary. It is recalculated from the original constituent-hit set at every aperture size. The denominator changes with aperture size, so a lower percentage can arise from a different touching population as well as fewer ambiguous cases. Compare exact counts in the summary. The port union does not have a combined boundary-ambiguity fraction in this implementation; select an individual port when the plot requests it. A different tolerance can be selected from the results without rerunning the entire sweep, as long as it was included in the sweep configuration.

### 19.7 Subtab: Plots — Count sensitivity interval

For the selected individual port and margin, the nominal-count line is accompanied by a shaded interval from `N_nominal − inside_to_outside` to `N_nominal + outside_to_inside` for each size. Unusable nominal assignments remain fixed and are reported; the interval is conditional on the candidate-energy model. It is not a measured uncertainty bar or a confidence level. It is not available for the union in this tab. This plot allows you to determine whether moving the aperture boundary away from the beam center reduces the number of candidate assignments straddling the boundary. Use both absolute interval width and relative interval size when deciding whether a specific port count is robust.

### 19.8 Subtab: Plots — Detected rate (Hz)

The y-axis is the number of nominally accepted events within known positive active exposure divided by that exposure, pooled over the applicable acquisitions. The count used for rates may differ from the inclusive total count because rate exposure is half-open and acquisitions without known exposure are omitted. The report records rate coverage and the exposure count. The rate is detected reconstructed events/s, not raw hit rate or incident flux. A larger aperture can raise this rate by adding photons/background; it does not indicate a higher intrinsic detector efficiency. A reduced aperture may yield lower rate at the cost of lost accepted signal.

### 19.9 Subtab: Plots — Energy spectra

Common energy edges give valid-energy cluster histograms for each tested size, for the chosen port or selected union. The all-cluster population includes invalid-energy clusters in overall counts but excludes them from these spectra. Comparing spectra can indicate whether expanded regions admit a larger low-energy background or a high-energy tail. Increasing a nested aperture adds nominal events; if normalized shapes are needed for arbitrary pixel groups, use the Spatial Energy Spectra tab with the corresponding explicit rectangles. The ROI-size spectrum here is a count histogram rather than independently normalized area density. Check the common energy bounds and overflow/underflow counts before comparing apparent peak amplitudes.

### 19.10 Subtab: Plots — Occupancy vs aperture size

For a selected integration width and phase, the plot shows detected conditional single probability `100*P(N=1 | N≥1)` versus side length. The nominal localization rule, not strict/inclusive alternatives, defines membership for this tab. The complete-bin, per-acquisition exposure convention is shared with the other occupancy diagnostics. Unknown configured durations are omitted. Use the absolute accepted count and rate alongside this plot: a small aperture may appear to improve single-photon purity simply by rejecting more events. Conversely, if a large aperture admits two spatially independent events in the same window, the occupancy statistics can be different for a physically valid reason.

### 19.11 Subtab: Plots — Occupancy vs integration window

The x-axis is integration-window width and the y-axis detected conditional single probability; each curve corresponds to one tested aperture size. This compares occupancy behavior over several temporal resolutions at each fixed spatial aperture. A difference in the curves can reflect changes in accepted local flux and background. The 4 × 4 curve is the nominal geometry comparison, not a calibration of detector timing. Use the Port Occupancy Sensitivity tab for strict/nominal/inclusive candidate-membership scenarios at the original captured aperture, rather than interpreting this aperture sweep as those scenarios.

### 19.12 Subtab: Plots — ROI layout

The plot shows the geometry of all defined ports at every tested square size, with the nominal outlines distinguished from alternatives and the chip boundary marked. It is independent of scope and not a count image. Inspect the nested outlines and original center before interpreting numerical comparisons. The line through the nominal size in the scalar-versus-size plots is a reference marker only; it does not indicate an optimization output. Use this geometry view and exact bounds rather than assuming an enlarged region is centered correctly by visual inspection of the beam.

### 19.13 Subtabs: Counts and occupancy; Guide; report export

The numerical page lists the selected layout and union, tested sizes, current displayed population, exposure coverage, event counts, relative counts, valid-energy counts and rates for each defined port and union. For individual ports it reports exact boundary ties, ambiguous events at the selected margin, usable touching denominator, percentage, count interval and unusable touching population. For the chosen integration width it lists W_0/W_1/W_2/W_3+ and conditional single probability where defined. The full aggregate JSON retains all evaluated margins, widths and scopes rather than just the currently displayed choice. The Guide explains geometry and physical interpretation. `Save aggregate JSON…` writes `roi_size_sensitivity.json`; `Plot settings…` modifies display labels.

The correct conclusion is sensitivity to the tested software-defined apertures under a fixed reconstruction. It is not a recommendation that the smallest aperture is best, a direct measurement of subpixel accuracy, or a validation of PNR on its own. The main ROI remains the original 4 × 4 unless you deliberately change the experiment's actual definition elsewhere.

---

## 20. Exported files and reproducibility

### 20.1 Which files should a user save?

The application has two different output purposes. The HDF5 is the nominal reconstructed event list with compatible auxiliary fields and legacy QC arrays. JSON reports document the detector-reconstruction validation, capture settings, counts and warnings. A saved figure is useful for inspection or publication, but cannot by itself reproduce the numerical definitions or provenance. Retain the original raw files and calibration along with the exact processing settings. Suggested filenames are not mandatory; use state-, date- or acquisition-specific filenames to avoid overwriting separate results.

| Output | Where to save | Contents |
| --- | --- | --- |
| `<dataset_label>_parsed.h5` | Main sidebar, Export reconstructed HDF5… | Selected nominal photon-event datasets, provenance, original QC histograms. |
| `<h5 path>.photon_timing_diagnostics.json` | Attempted automatically after HDF5 export if timing capture exists | Captured timing histograms/statistics, provenance and warnings. |
| `photon_timing_diagnostics.json` | Timing dialog, Save compact JSON | Same timing analysis, independently saved. |
| `photon_timing_before.png`, `photon_timing_after.png` | Timing dialog, Save both PNG plots | Two 6-panel figures. |
| `localization_diagnostics.json` | Localization Diagnostics | Aggregate localization capture. |
| `port_localization_diagnostics.json` | IFM Port Diagnostics | Port-boundary counts and geometry. |
| `port_occupancy_sensitivity.json` | Port Occupancy Sensitivity | Scenario count intervals and temporal statistics. |
| `raw_adjacent_pairs.json` or `.csv` | Adjacent-pixel time-walk → Spatial / time selection | Aggregate raw pair series, region and acquisition metadata. |
| `photon_pairs.json` or `.csv` | Photon-Pair Timing and Resolution | Aggregate counts, rates, expected counts, ratios and definitions. |
| `signed_ports.json` or `.csv` | Photon-Pair Timing and Resolution → Exclusive signed ports + output D | Signed pair series, companion tests, rates, warnings, output ratio and definitions. |
| `output_ratio.csv` | Output D | Acquisition and time-resolved counts, D and counting uncertainty. |
| `blocked_arm.json` or `.csv` | Blocked arm · model | Independent hypothetical flux predictions. |
| `pnr_merging_diagnostics.json` | PNR Validation | High-energy/span/size histograms, maps and coincidence model. |
| `charge_window_sensitivity.json` | Charge Window Sensitivity | Alternative-link-window results and nominal consistency checks. |
| `dead_time_diagnostics.json` | Dead Time and Local Flux | Raw maps and coverage plus optional spot, segment, rate and eligibility statistics. |
| `pixel_recovery.json` or `.csv` | Pixel recovery | One physical channel, actual pulse histogram, gaps, eligibility, inferred and reference predictions. |
| `spot_comparison.json` | Compare JSON | Both observed peak coordinates evaluated on both physical maps. |
| `roi_size_sensitivity.json` | ROI Size Sensitivity | Centered aperture geometry, counts, spectra and occupancy. |
| `<dataset_label>_photon_reconstruction_diagnostics.json` | Main sidebar, Export consolidated QA report… | Snapshot of available diagnostic reports and selection/provenance comparison. |
| Figure image | Matplotlib toolbar | Current view of selected plot, not a full data export. |

The exact-size and spatial-energy-spectrum UI additions are display/aggregate in-memory tools; the legacy HDF5 spectrum datasets remain total/1/2/3+. The consolidated QA writer does not include a separate exact-size table or spatial-spectra subreport. Save/copy their relevant visual/numeric outputs and settings separately if needed; do not claim the consolidated report contains every visual plot in the application.

### 20.2 Export procedure and selection

1. Check the actual reconstruction settings in the summary. Restore or select the desired main time and energy range, click **Refresh all QC plots**, and record the selected event count.
2. If timing capture settings do not match the current fields, the exporter refuses the operation until you restore them or reconstruct. For localization mismatch, it warns but can still export using current cuts; the old diagnostics do not automatically describe that export.
3. Click **Export reconstructed HDF5…**, choose a destination with adequate disk space, and save a unique filename. The dataset label is used to suggest a safe filename; it does not classify the measurement's physical state.
4. The worker writes one-dimensional aligned event fields in chunks, applying the same validity/time/energy selection to all photon columns. The completion dialog reports exported events, events in the time interval, configured exposure, file size, time taken, and timing sidecar status where applicable.
5. Check the actual HDF5, not only the suggested filename. If you select a very narrow range with no eligible events, the export can be empty. A diagnostic ROI selection or visibility checkbox has no effect on which photon rows are exported.

The primary physical event tuple is `(x,y,toa_s,energy_keV)`. Retaining some detector-specific legacy fields preserves downstream compatibility. New localization, sparse membership, dead-time, and alternate-reconstruction arrays are not added to the photon datasets. The application does not remove existing legacy fields or generate alternative HDF5 populations. Event times are aligned seconds, not absolute UTC, and energies are reconstructed calibrated sums, not corrected incident energies.

### 20.3 HDF5 format and event schema

The exporter in `data_export/hdf5_export.py` retains `format_name = "IFM parsed photon events"` and `format_version = "1.1"`. The root also contains the inherited preprocessor version; that identifier alone does not distinguish all UI/diagnostic additions. Use a Git commit identifier and the exact project release to distinguish versions. All photon datasets have the same length and row correspondence; they are not separate independently sorted columns. The export uses LZF compression and shuffle for nonempty photon datasets with chunked writes. Empty arrays use the appropriate empty dataset. Each field carries units and description attributes.

| HDF5 path | Stored dtype | Units and meaning |
| --- | --- | --- |
| `/photons/x` | uint16 | Pixel, zero-based global x of representative. |
| `/photons/y` | uint16 | Pixel, zero-based global y of representative. |
| `/photons/toa_s` | float64 | Seconds, earliest constituent timestamp plus acquisition offset. |
| `/photons/energy_keV` | float64 | keV, summed constituent energies; only valid selected clusters written. |
| `/photons/tot_sum` | uint32 | Raw constituent ToT count sum; not a second calibrated energy. |
| `/photons/cluster_size` | uint16 | Number of constituent hit records; historical units/description refer to pixels. |
| `/photons/cluster_span_ns` | float32 | ns, latest minus earliest constituent ToA. |
| `/photons/bad_energy_pixels` | uint16 | Unresolved constituent energy count; zero for export-eligible rows. |
| `/photons/chip_id` | uint8 | Representative chip index, 0 or 1. |
| `/photons/acquisition_index` | uint32 | Zero-based index into `provenance/t3p_files` if acquisition indices exist (normal pipeline supplies them). |

The float32 span storage is not the precision used to compute photon energy or event ToA. Numeric storage precision is distinct from physically validated accuracy. The `/px5/toa_s` float64 dataset is a compatibility field; the current trigger-free T3P reconstruction initializes it empty. It must not be interpreted as a measured external trigger train. Legacy H5 file/heartbeat provenance fields also do not imply such timing information was recovered.

### 20.4 Provenance and metadata

Important root attributes include dataset label, source folder, calibration file path and SHA-256, charge window and maximum span, recommended window, threshold fallback flag, alignment mode, time/energy cut values, inclusive-energy and fully-calibrated-cluster flags, counts before/after cuts, rejected-geometry and span-rejected-link counts, coordinate convention, energy definition, ToA reference and timing-review status. The creation timestamp is normal metadata and differs between repeated equivalent exports.

The `/provenance` group contains selected `t3p_files`, legacy `h5_files`, raw pixel counts, file sizes, heartbeat/anchor fields, legacy durations, active-window starts and ends, `acquisition_metadata_json`, and `calibration_audit_summary_json` where available. The acquisition metadata includes configured durations, offsets, original `.info` fields, clock diagnostic warnings, per-chip rollover information and per-file calibration/root counts. `configured_exposure_in_export_window_s` is the sum of intersections of known configured active durations with the export interval. Unknown durations are not made up; check metadata coverage. Do not infer live exposure from the difference between minimum and maximum event timestamps. Gaps in wall-clock mode are not active exposure.

The calibration file has an original recorded hash. The earlier raw files do not have stored historical content checksums in this project, so file-size/metadata/nominal-array safeguards are not a cryptographic guarantee of original bytes. For a scientific archive, additionally record your own raw-data hashes and Git commit before analysis. For example, in a Linux shell in your immutable measurement folder:

```bash
sha256sum *.t3p *.t3p.info > acquisition_sha256.txt
```

This is a suggested external archiving step, not a button or an operation performed automatically by the existing preprocessor. Store the calibration and ROI files or their hashes as well. Avoid modifying these files after reconstruction.

### 20.5 Legacy QC group

The `/qc` group contains the numeric QC arrays for the export selection and the all-hit neighbor timing diagnostic. The energy histograms use `energy_edges_keV`, `energy_counts`, `energy_counts_singlet`, `energy_counts_doublet`, `energy_counts_multiplet`. The last is grouped sizes 3 and larger. The exact-size main UI curves do not replace this format. The timeline arrays are `timeline_edges_s`, `timeline_counts`. The detector map `hit_map` has shape (512,256) in x,y index order, uint64 counts; plotting code transposes it for a standard image with y as row coordinate. The neighboring-pixel arrays are `neighbor_dt_edges_ns`, `neighbor_dt_counts`, `neighbor_dt_fine_counts`, with fine timing step metadata; they refer to all processed qualifying neighboring hits, not just exported photons. QC group attributes describe cuts, bin widths, recommendation and count totals. This structure preserves the compatibility of earlier analysis scripts.

For the main energy selection, the sum of the total energy histogram and sum of the **reconstructed** detector image should each equal the selected photon count, and the three legacy grouped energy arrays sum bin-by-bin to the total. The optional raw view counts physical records and has no effect on this check. Do not compare the neighboring-pair histogram sum directly to the number of photons. Its entries are raw pairs, which have a different denominator.

### 20.6 Consolidated scientific QA report

The main sidebar's **Export consolidated QA report…** gathers available results from the current in-memory nominal reconstruction. The exporter identifies the format by `schema = "ifm.photon_reconstruction_diagnostics"` and `schema_version = 1`, records creation time, dataset label, current selection, selection counts, acquisition/reconstruction provenance, calibration audit, warnings and a `diagnostics` dictionary. Each diagnostic entry contains a scope, `matches_current_cuts`, `matches_current_roi`, `status`, and the report (or null). The sections are:

| Diagnostic key | Description |
| --- | --- |
| `timing` | Captured photon timing dialog data. |
| `localization` | Captured global localization statistics and sparse nonzero ambiguity-map coordinates/counts. |
| `port_boundary` | Captured aggregate boundary metrics, both alternative layouts. |
| `port_occupancy` | Last completed strict/nominal/inclusive temporal calculation. |
| `merging` | Last completed PNR indicator and coincidence model report. |
| `charge_window` | Last completed link-window sweep. |
| `dead_time` | Last completed raw-hit calculation including optional spot analysis. |
| `pixel_recovery` | Optional last completed single-channel inspection. Save earlier pixels, two-state comparisons and blocked-arm predictions separately. |
| `roi_size` | Last completed aperture-size sweep. |
| `raw_adjacent_pairs`, `photon_pairs` | Optional, present only for completed, still cached pair calculations. See Section 9 for the separate CSV/JSON exports. |

Each entry has one of three statuses:

- `available`: payload exists and applicable selection and ROI comparisons do not indicate mismatch. It does **not** mean all acquisitions were included, all models were eligible, or PNR has been scientifically validated.
- `not_computed`: capture/calculation was not performed, or its cached report was invalidated by a setting change. Missing results are null, not inferred zero.
- `different_selection`: payload exists, but the current relevant time/energy cuts or ROI file do not match. Inspect captured/reported settings or perform a matching calculation.

Raw-only dead time, single-channel inspection, raw pairs and photon pairs without an energy range compare time cuts only. Spot results using the preview energy range also check the energy selection. Each subreport retains its specific acquisition subset, layout, margins, widths, population definitions and model coverage. A matching time/energy selection does not require that all reports used the same acquisition subset, threshold, phase, or diagnostic window; inspect these explicitly. The QA report recomputes the current export-eligible count independently of whether an HDF5 has actually been saved. It does not launch expensive missing analyses or alter nominal events. The strict JSON writer uses an atomic temporary file and replaces the destination only after successful serialization; NaN is not written as a numeric result. Unavailable quantities should be null. Large maps and histogram arrays can make JSON files large.

A few internal report keys and in-application guide strings retain historical implementation numbering. They are format identifiers and do not imply that a user must operate the tabs in that sequence. This manual is organized by scientific task rather than development history.

### 20.7 Downstream IFM program compatibility and occupancy conventions

The project retains the schema expected by the earlier `ifm_parsed_analysis_tk(2).py` reader: the one-dimensional x, y, ToA and energy datasets (optionally `bad_energy_pixels`), HDF5 version 1.x, sorted times and detector-bound validation. The downstream code can use the reconstructed photon stream without recasting raw detector hits. It performs its own aperture selection and experiment-specific photon analysis. That downstream script is not included in the final preprocessor ZIP.

The established downstream implementation and preprocessor diagnostic occupancy conventions are not identical in all cases:

| Feature | Preprocessor diagnostics | Earlier downstream IFM analysis |
| --- | --- | --- |
| Photon event fields | Nominal reconstructed detected events | Reads same HDF5 event fields |
| Time/energy selection | Inclusive event cuts | Inclusive event cuts |
| ROI geometry | Half-open integer bounds | Same half-open geometry |
| Binning | Complete half-open windows within each known active acquisition | Continuous selected interval anchored at its start |
| Across acquisition boundaries | No bins join different files | Bins may span a boundary or gap |
| Widths | User-entered explicit list | Geometric integration-width grid |
| Phase | One chosen fractional phase per calculation | Optional multiple bin offsets |
| Detection correction | None; detected occupancy | Also supports incident-photon estimation through Bernoulli detection-efficiency unfolding |

For a single contiguous interval with matched width, phase and boundaries, the uncorrected statistics should agree away from floating-point bin-edge ambiguities; arbitrary multi-acquisition comparisons need not agree. The downstream inferred incident-photon distribution is a distinct model-dependent physical estimate and must not be equated to preprocessor detected probabilities. The preprocessor's diagnostic count intervals do not apply automatically to downstream unfolded incident statistics. Neither implementation was silently changed in the final update.

### 20.8 Minimal detector-independent HDF5 consumer example

The following example illustrates reading photon coordinates, times and energies in chunks and counting events in one port. It is an optional user-written analysis snippet, not an additional implemented feature or the IFM efficiency program. It uses nominal representative positions and does not do any detector reconstruction.

```python
import h5py
import numpy as np

path = "Bomb_Out_parsed.h5"
roi = (114, 118, 207, 211)  # half-open, example only
x0, x1, y0, y1 = roi
count = 0
with h5py.File(path, "r") as f:
    p = f["photons"]
    assert f.attrs["format_name"] == "IFM parsed photon events"
    n = len(p["toa_s"])
    for lo in range(0, n, 1_000_000):
        sl = slice(lo, min(lo + 1_000_000, n))
        x, y = p["x"][sl], p["y"][sl]
        inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        count += int(np.count_nonzero(inside))
    print("Nominal selected port photons:", count)
```

A rigorous downstream occupancy calculation also needs the intended active-exposure windows, integration-bin convention, and any explicitly justified detection-efficiency model. The example deliberately does not infer exposure from first/last arrival time or treat the event count as true incident flux.

---

## 21. Recommended experimental workflow

This section is a practical order of operations for a researcher approaching a new dataset. It is not a requirement to perform every diagnostic on every dataset. Choose tests according to the scientific claim, preserve the applicable settings, and distinguish unavailable measurements from measured zeroes.

### 21.1 Establish a reliable nominal reconstruction

1. Identify the detector board, sensor conditions, actual acquisition state, expected beam energy, calibration source and exposure durations. Keep matching `.info` files. Use separate datasets for object-present and object-absent conditions.
2. Start with one complete acquisition. Verify that the selected file list and the calibration correspond to the intended measurement. Select contiguous or wall-clock alignment deliberately.
3. Choose the nominal link window, span, and fallback setting based on prior validated analysis or a preliminary study. For the ESRF example, use the recorded settings for the actual reconstruction. The supplied single-acquisition and pooled recommendations differ. The diagnostic markers follow the stored reconstruction, even when a single file is selected within a pooled run. An example working selection is 13–32 keV with a 250 ns maximum span. If the incident beam was set to 26.5 keV, retain that distinction in the scientific record.
4. Load the correct ROI file. Set the intended export cuts before reconstruction if collecting timing/localization diagnostics. Enable timing, localization and sparse occupancy capture when they are relevant. Verify the intended time interval and metadata duration.
5. Reconstruct and review the calibration/root audit, file-level warnings, raw/cluster totals and actual production settings. Do not accept a result solely because the pipeline ran without an exception. If the timestamp checks raise concerns, inspect the raw timing and metadata before interpreting short-window occupancy.

### 21.2 Evaluate detector energy and spatial behavior

Use a broad energy range in the main spectrum during exploratory work or the independent spatial-spectrum range for local studies. Compare exact cluster sizes, their rarity and largest size, including groups excluded by the production cut. Inspect detector image and photon timeline to identify beam spots, drift or background. Use spatial spectra to compare individual representative pixels, the six ports and selected neighboring regions. If the known beam energy does not match the main reconstructed peak, examine per-size and local differences, calibration/root statistics, threshold/fallback use and independent vendor/software measurements. Do not correct the energy scale based solely on one expected peak.

Check that port geometry corresponds to actual spots. For 4 × 4 regions, confirm the exclusive upper bounds produce exactly 16 pixels each. Use the correct state-specific layout. A lower count in a dark port may be scientifically expected; a port with zero counts does not automatically indicate a faulty ROI. Compare geometry and full detector image rather than adjusting aperture to obtain a desired answer.

### 21.3 Evaluate temporal and spatial ambiguity

Compare the observed pair categories in Section 9 for Port 1, Port 2, Port 5 and the P2 + P5 union. Save the selected and all-cluster reports separately. Examine the raw neighbor-pair distribution, active and recommended windows, and the optional timing dialog before and after energy selection. Distinguish temporal spans from measured jitter. Inspect the exact-tie and near-tie counts and repeated-pixel clusters, then port-boundary ambiguity and count intervals at several reasonable candidate margins. Calculate strict/nominal/inclusive occupancy for the intended port union, several integration widths and phases. Record selected events, exposure coverage, W_1 and W_2+ alongside percentages. Determine what change in counts or occupancy is materially important for the specific experimental uncertainty and rare-event inference. There is no universal pass threshold coded into the tool.

### 21.4 Evaluate the reconstruction and hardware operating regime

Use PNR Validation on the entire reconstructed population as well as the narrow selection; a narrow energy cut can hide suspicious high-energy clusters. Examine cluster energy/size/span and local representative rate maps; consider the Poisson forward-pair proxy only with its assumptions. Run a controlled charge-window sweep around the nominal setting at fixed maximum span, checking all-cluster and selected counts, spectra, port counts and conditional occupancy. A stable range is useful robustness evidence but not ground truth.

Run Dead Time and Local Flux on the original raw hits. Inspect same-pixel gap distribution, saturated/overlap flags, average and maximum busy fractions and model coverage. Treat modeled lost pixel-hit estimates separately from reconstructed photon-number losses. Run ROI Size Sensitivity if aperture robustness matters, comparing rates, spectra, boundary counts and occupancy under different even centered sizes. Investigate the specific port populations; the entire detector average cannot characterize concentrated beam spots.

### 21.5 Prepare a reproducible analysis package

Refresh the final production cuts and ensure captured diagnostics describe them. Save individual QA reports when relevant, or the consolidated QA JSON after all selected analyses are complete. Check status and coverage for every subreport, including mismatches. Retain the exact-size/spatial-spectrum plot data or text/figures separately, as they are not extra consolidated subreports. Export the nominal HDF5 and verify that its event count matches the refreshed QC selection. Save input filenames, hashes, calibration file, ROI file, actual reconstruction parameters, detector and beam settings, project commit, and chosen occupancy bin definitions. Repeat the procedure separately for the other physical measurement state. Keep the nominal dataset unchanged during diagnostic sweeps, and document any deliberate new production reconstruction as a distinct version.

When presenting results in a paper, report observed counts and uncertainty-relevant denominators, model assumptions, acquisition coverage, selection and thresholds rather than simply citing a software validation checkbox. For example, describe an ambiguity interval as the maximum count change allowed by the selected candidate model, not a confidence interval for the true incident photon count. Report the detected conditional occupancy at a specified integration width/phase and region, not an unqualified "single-photon probability". Do not represent the Poisson or dead-time proxies as direct measured loss fractions. If independent timing or calibration validation is unavailable, state that limitation explicitly.

### 21.6 Complete 900-second object-in and object-out reports

Use this procedure for the 26.5 keV six-output experiment. It assumes three verified 300 s acquisitions **per state** and the recorded 185 ns link window, 250 ns maximum span and 13–32 keV selection. Other illustrative window values earlier in the manual do not override those settings. The following diagnostic bin sizes are starting choices for comparison, not calibrated detector parameters.

1. Start with one state, for example object-in. **Choose T3P files…** and select only its three files. Keep the matching `.t3p.info` and XML available. Verify the order, set a distinct dataset label and choose **Contiguous 300 s blocks**. Use **0** and **900** seconds for start/end. If using wall clock instead, span the actual three active intervals including their pauses. The expected sum of active durations is still 900 s.
2. Set **Charge window** to **185** ns and **Maximum span** to **250** ns. Keep the production calibration and threshold fallback choice. Set **Energy min** to **13** and **Energy max** to **32** keV. Load the validated six-port 4 × 4 ROI JSON. Leave the automatically enabled localization capture on. Select the optional timing and sparse occupancy observers before reconstruction if needed for the original cross-checks. Sparse alternatives use additional memory.
3. Click **Reconstruct photons** and then **Refresh all QC plots**. Check the actual settings, three configured durations, active offsets, clock warnings, calibration and detector image. Verify P1 and the P2/P5 spots in the correct layout. Do not apply the recommended-window action when reproducing the production reconstruction. Export the nominal HDF5 separately if required.
4. In **Photon-Pair Timing and Resolution** choose **All acquisitions**, **Current energy selection**, the matching layout and **Exclusive signed ports + output D**. Start with i = 2, j = 5, negative extent and maximum delay both 1,000 ns, bin width 1.5625 ns, full window 20 ns (centered ±10 ns), D integration 10 s and rate block 0. **Calculate photon pairs**. Confirm 900 s selected exposure and all three filenames. Inspect counts with the independent overlay, g², both companion denominators and **Output D**. Save `in_signed_2_5.json`, the pair CSV and the D time-bin CSV. Repeat with a separate filename for a slower-rate comparison such as 10 s blocks, single acquisitions, reversed conditioning or no energy selection. Use the same choices for object-out.
5. In **Dead Time and Local Flux**, select **All acquisitions**, **Maps + Object In spots**, the preview photon energy rule, **10** s segments and **2** padding pixels. Verify the actual model values (nominal overhead 475 ns, ToT tick 25 ns, tolerance 3.125 ns). **Calculate raw hit diagnostics**. Check full and cut exposure. Inspect **Spot stability** for each port, prioritizing P1, P2 and P5 and their padded counterparts. Verify 90 segments for exact 10 s division. Check weak leads, model exclusions and absolute rate maps. **Save report JSON…** as `in_spots.json`. Preserve the most informative CSVs and figures. Repeat for shorter or longer segments if indicated.
6. Select P1 in **Spot stability**, click **Use peak pixel**, verify the coordinates and **Inspect pixel · preview time**. Record coverage, negative available times, predicted probabilities, waiting curves and timing warnings. Leave the optional underlying trigger rate blank without an independent value. Save a pixel JSON named with state, port and coordinates. Repeat for P2 and P5 and any competing hot neighbors. If most gaps overflow, save the current result before widening the maximum and bin width together. Model or segment edits invalidate cached results.
7. Run the existing charge-window, ROI-size, occupancy, timing and localization checks needed for the study. Return to the desired nominal diagnostic choices and recalculate any invalidated reports. **Export consolidated QA report…** while that state is in memory. It includes only the latest cached result of each type. Keep the separate files for alternative settings and earlier pixels.
8. Repeat steps 1–7 with only the three object-out files, its matching layout, **Maps + Object Out spots** and an `out_` prefix. In **Compare JSON** load `in_spots.json` and `out_spots.json`. Compare P1 through P6 by physical coordinates and save each required comparison. When peaks differ, inspect **both** coordinates on the current dataset with **Use A peak** and **Use B peak**. To obtain full gap distributions for both coordinates in the other state, reconstruct that state again and reuse the saved coordinates. The cross-file rate comparison itself needs no second reconstruction.
9. Keep the external blocked-arm model separate until flux and attenuation estimates are available. Before interpreting the single-photon regime, compare inter-chip timing with an independent reference and test the relationship between measured rates and independently varied incident illumination. Look for changes in raw loading, energy, cluster size and localization at fixed coordinates. Quantify sensitivity of the P1 normalization and IFM efficiency downstream. Neither agreement of the output ratio nor a small modeled electronic loss alone establishes the absence of saturation.

---

## 22. Interpretation, limitations and troubleshooting

### 22.1 Common conceptual confusions

| Quantity A | Quantity B | Why they must be distinguished |
| --- | --- | --- |
| 1.5625 ns ToA increment | Absolute detector time resolution | Digitization alone does not bound time walk, sensor drift or jitter. |
| Charge-sharing link window | Photon-statistics integration width | The former controls clustering; the latter counts events within a temporal bin. |
| Maximum cluster span | Pixel dead time | The former is an algorithmic constraint; the latter is a hardware recovery model. |
| Constituent cluster hit count | Physical photon multiplicity | One photon can generate several hits, and two photons can merge into one cluster. |
| Highest-energy representative pixel | True interaction position | A measured-energy heuristic, not guaranteed physical truth or subpixel localization. |
| Raw hit rate | Reconstructed event rate | Charge sharing changes counts and localization; raw hits load electronics. |
| Reconstructed energy | Incident photon energy | Sensor losses, threshold and calibration can distort energy sums. |
| Exact floating-point tie | Physical ambiguity | Near ties may be physically indistinguishable even without exact equality. |
| Ambiguous port assignment | Actual misassignment | Candidate sensitivity quantifies possibilities, not measured physical errors. |
| Detected conditional P1 | Incident probability P1 | Detection and reconstruction can lose or merge events; unfolding has assumptions. |
| Busy fraction / lost-hit proxy | Actual photon detection efficiency | A lost constituent hit need not mean a photon is wholly lost; other loss mechanisms are omitted. |
| Model eligible coverage | Complete known exposure | A file can have known duration but model-invalid pixels or histories. |

### 22.2 Troubleshooting by symptom

| Symptom | Likely interpretation and next action |
| --- | --- |
| Application fails to import PyQt6, Numba, Matplotlib, h5py | Install requirements with the same Python interpreter used by `main.py`. Check the project interpreter in PyCharm. |
| No GUI/display or Qt platform errors on a remote Linux shell | Run within a graphical session or appropriate Qt/display environment. The numerical tests do not substitute for a working graphical backend. |
| File selection or reader rejects packet size/flag/index | Verify trigger-free 16-byte format and complete acquisition. Do not delete arbitrary bytes to bypass the check. |
| Multiple files cannot be combined | Check matching metadata, board ID, positive durations and strictly increasing nonoverlapping starts. Select one file for initial analysis; continuous fragments are not the supported independent-reset mode. |
| Rollover warning or timing inconsistency | Inspect per-chip final cycles, first raw counter, large time jumps, sparse intervals and configured duration. A clock cannot be independently recovered through a completely silent missed cycle. |
| Reconstruction stalls or system memory becomes constrained | Start with one file and fewer workers; disable optional capture not needed for that run. Avoid fine huge bin grids. Inspect status and RAM; first-run Numba compilation can be expensive. |
| ROI file rejected | Check version, geometry, integer half-open bounds, exactly six entries per layout, no overlaps within layout and matching shared definitions. |
| Port diagnostic tab has no data | Load ROIs and enable localization capture *before* reconstructing. Loading a file afterward alone cannot recover constituent positions. |
| Occupancy sensitivity button disabled | Check sparse capture was enabled, a valid captured ROI layout exists and nominal reconstruction succeeded. |
| Capture exceeds sparse-record or histogram limit | Reduce maximum margin, captured interval, number of files/workers or resolution, or disable sparse capture for an ordinary count study. Limits raise errors rather than silently dropping records. |
| No positive spectrum/log plot is empty | Check time interval, selected valid-energy counts, visible region/size checkboxes and energy range. A zero count has no finite log coordinate. |
| Large cluster sizes listed but no curves | They may have zero selected counts or be unchecked. Inspect full-dataset rarity and widen the displayed range if appropriate; do not infer they were deleted. |
| Spatial spectrum region appears dark on map | The map uses the main QC energy/time selection, which may exclude its events. Typed coordinates remain valid. Set independent spatial spectrum bounds and calculate. |
| Clicking spatial map does not add a region | Turn off pan/zoom, choose map pick mode, click inside axes, then press Add pixel group / Add ROI to commit the populated field. |
| Selected port spectrum seems unexpectedly identical to another | Verify unique region names and coordinates, chosen ROI layout and whether normalized curves are being compared. Overlapping regions intentionally share events. |
| Captured diagnostic mismatch warning | Main cuts or loaded ROI changed. Restore matching captured settings or reconstruct. For post-reconstruction tools, refresh and recalculate. Do not label stale diagnostics as current. |
| HDF5 export refused due to timing configuration | Restore the exact frozen timing cuts/bin configuration or reconstruct with new values; the exporter checks them. |
| High-energy fraction is zero in export-selected PNR results | Compare high threshold with export energy maximum. If threshold lies above the maximum, the zero is forced by the cut; inspect all clusters. |
| Missing rate, dead-time or occupancy results | Configured exposure missing/nonpositive, model-invalid data, zero complete windows or zero probability denominator. Inspect coverage and omission reason, do not replace unavailable with zero. |
| Strict/inclusive occupancy curves do not bracket nominal | Expected possibility: nested event sets bound counts, not conditional probability ratios. Compare actual scenario counts and bin occupancy. |
| Nominal rerun differs during a sweep | Verify unchanged raw files, metadata, calibration and nominal reconstruction settings. Do not accept alternative results until the identity guard passes. |
| ROI sweep refuses odd/large sizes | Center preservation requires even sides, valid 4 × 4 nominal source boxes, no chip crossing or port overlap. Choose a smaller valid side rather than changing geometry implicitly. |
| Many dead-time flags or missing loss proxy for pixels | Investigate assumed ToT clock/overhead, timing tolerance, saturated pulses and metadata; model invalidation is intentional. Do not suppress flags just to obtain a loss value. |
| Downstream photon-number statistics differ | Match exposure, aperture, bin phase/width, complete-window convention, selected population and detected-vs-incident correction. Continuous multi-file bins differ from per-acquisition bins. |
| QA report section is unavailable | The calculation was not run, or its cached report was invalidated. Export does not run missing diagnostics automatically. |
| Downloaded patch does not apply | Confirm checkout baseline and previous patch history using `git status`; apply the correct cumulative patch once. Install the replacement README after applying it. |

The program does not implement a GUI cancellation button for an active heavy reconstruction/sweep; the main window prevents normal closing during a worker operation. For recurring resource errors, choose smaller workloads rather than forcibly interrupting a write to HDF5 or JSON.

### 22.3 Interpreting physically suspicious observations

A shifted monochromatic peak can be caused by inaccurate/mismatched calibration, threshold losses, incomplete charge collection, charge sharing, fluorescence and escape processes, pile-up, source/background composition or detector response. A correct algebraic inverse is insufficient evidence that the curve maps the actual recorded ToT to the correct energy. Inspect raw-to-coefficient indexing and seek independent calibration validation rather than implementing an arbitrary scale factor. Likewise, a localized high-energy excess can indicate a multi-photon or electronic effect, but does not label individual clusters with their true multiplicity.

The diagnostic evidence is strongest when several independent checks agree: energy/size patterns are plausible, local timing spread is characterized, localization changes do not materially affect port counts or occupancy under tested tolerances, reconstruction results are stable around the nominal window, local loading estimates are small with high coverage, and results remain stable under reasonable aperture/phase changes. Nevertheless, all these checks can share systematic assumptions. No algorithm can recover unseen below-threshold hits or establish true PNR solely from self-consistency of already reconstructed events. External measurements or a validated physical response model remain necessary for claims beyond the observed data.

### 22.4 Performance and memory management

The design deliberately separates fast display-only operations, read-only aggregate calculations, and raw reconstruction sweeps. The nominal pipeline holds NumPy arrays for raw input and reconstructed photons; it is CPU/Numba-based. Large acquisitions may need considerable RAM, especially when multiple acquisitions are retained and concatenated. Optional observers allocate additional arrays and sparse records. Post-reconstruction spectra and many QA calculations use bounded chunks, but do not guarantee a fixed memory footprint for the entire application. Sweeps retain the nominal data plus the raw acquisition and temporary alternative arrays; repeating multiple settings can multiply computation even if only one alternative is retained at a time. The code contains explicit guards (for example 256 MiB localization allocation budget, two million sparse alternative records, 32 spatial regions, eight million spatial histogram cells, and limits on bin counts). Those guards are not a global peak-RAM limit.

To establish resource use, process one acquisition with representative settings, monitor resident RAM and CPU utilization externally, and compare times with optional observers off/on. Use sensible histogram bins and diagnostic window lists. Then scale up only if adequate resources remain. Do not infer performance from the synthetic tests. No full-data throughput or peak-RAM guarantee is supplied. The original measurement may have tens of millions of hits per file, for which repeated calibration and clustering can be expensive. If a test is not necessary for a particular scientific claim, leave it optional rather than running it indiscriminately.

---

## 23. Software architecture and verification

### 23.1 Project layout

The project is modular: core scientific code is separate from visualization, and the HDF5 exporter maintains its original contract. For maintainers, the following table describes the actual modules and the main data flow. The original reference implementation in `legacy/` is retained for historical comparison, not called by the current GUI. Internal helper functions are not stable public APIs; use the GUI or carefully inspect function signatures before scripting analyses directly.

| Path | Responsibility |
| --- | --- |
| `main.py` | CLI entry point, worker argument, QApplication and MainWindow creation. |
| `requirements.txt` | Runtime Python package list. |
| `core/t3p_reader.py` | Acquisition selection/order, metadata, packet format validation and dispatch to clock handling. |
| `core/clock.py` | Independent per-chip counter unwrapping, fine-time conversion, timing warnings and stable sorting. |
| `core/calibration.py` | XML coefficient loading, raw-to-global pixel mapping, inverse energy calibration, fallback and calibration/root audits. |
| `core/charge_sharing.py` | Original Numba queue clustering, parallel section management, output arrays and optional read-only observer calls. |
| `core/reconstruction.py` | Coordinates per-acquisition pipeline, nominal offsets, final sorting, provenance and observer aggregation. |
| `core/models.py` | `ProcessedData` dataclass: nominal photon arrays, metadata, histograms and optional diagnostic accumulators. |
| `analysis/histograms.py` | Inclusive selection masks, ordinary QC energy/timeline/map and neighboring-pair display rebinning. |
| `analysis/pair_histograms.py`, `analysis/pair_timing.py` | Bounded-window counters, discrete reference, selection and acquisition reporting. |
| `ui/pair_panel.py`, `ui/pair_plot.py` | Shared region controls, worker dispatch and cached pair plots. |
| `data_export/pair_export.py` | Aggregate pair CSV and JSON export. |
| `analysis/port_correlation.py`, `analysis/counting_models.py` | Signed port selection, file and block statistics, companion definitions, output ratio and Poisson calculations. |
| `analysis/spot_stability.py`, `analysis/pixel_recovery.py` | Physical occupancy, spot and rate statistics, saved map comparison and single-channel analysis. |
| `analysis/raw_image.py`, `ui/detector_image.py` | Physical hit map, selected active duration, reuse of matching Dead Time maps and detector image controls. |
| `ui/loading_panel.py`, `ui/loading_plots.py`, `ui/blocked_arm_panel.py` | Cached comparisons, physical-channel views and independent flux model. |
| `ui/diagnostic_controls.py`, `data_export/loading_export.py` | Shared report controls and tabular exports. |
| `analysis/cluster_size_spectra.py` | Exact-size whole-detector spectra and rarity table populations. |
| `analysis/spatial_spectra.py` | Arbitrary integer-pixel masks and local/union exact-size histograms. |
| `analysis/timing_diagnostics.py` | Raw neighbor-pair histogram, window recommendation, optional intra-cluster timing observer and report/figure builder. |
| `analysis/localization_diagnostics.py` | Exact distinct-pixel tie, margin/fraction, repeated-hit and ambiguity-map observer. |
| `analysis/port_diagnostics.py` | Validated ROI JSON, membership maps, captured boundary categories and aggregate counts. |
| `analysis/port_occupancy.py` | Sparse alternative categories, count bounds and complete-bin occupancy calculation. |
| `analysis/pnr_diagnostics.py` | Post-reconstruction energy/span/size diagnostics, local rate and stationary forward-neighbor proxy. |
| `analysis/window_sensitivity.py` | Controlled clustering-window reconstruction sweeps and nominal identity checks. |
| `analysis/dead_time_diagnostics.py` | Raw same-pixel intervals, busy-time union, recovery flags and model-dependent lost-hit calculation. |
| `analysis/roi_size_sensitivity.py` | Centered aperture validation, nominal reruns and aggregate per-port/union comparisons. |
| `data_export/hdf5_export.py` | Chunked original-format selected photon-event and QC export. |
| `data_export/diagnostics_export.py` | Atomic consolidated QA snapshot with selection/status checks. |
| `ui/main_window.py` | Sidebar and main tabs, input validation, dataset/capture state, refresh, background operations and exports. |
| `ui/plots.py` | Main QC Matplotlib figures and labels. |
| `ui/cluster_spectrum_controls.py`, `ui/energy_spectrum.py` | Exact-size table, independent display controls and rendering. |
| `ui/timing_window.py` | Optional timing dialog, two 6-panel figures and report/PNG export. |
| `ui/spatial_spectrum_panel.py`, `ui/spatial_spectrum_plot.py` | Spatial mask entry/picking, region list, local spectra and map rendering. |
| `ui/localization_panel.py`, `ui/port_panel.py` | Global and port localization figures/tables and JSON saves. |
| `ui/occupancy_panel.py` | Port union and candidate scenario occupancy controls/results. |
| `ui/pnr_panel.py`, `ui/window_sweep_panel.py` | Merging indicators and link-window sensitivity interfaces. |
| `ui/dead_time_panel.py`, `ui/roi_size_panel.py` | Hardware loading and aperture sensitivity interfaces. |
| `ui/workers.py` | Qt worker callback, progress, completion and error signals. |
| `tests/` | Numerical regression, synthetic acquisition and rendering tests. |
| `legacy/` | Original reference preprocessor, not used as the modern entry point. |

A maintainer should preserve event-column alignment when changing reconstruction. A new quality observer should not change queue membership, traversal order, calibrated energies, representative coordinates, earliest timestamps, or original export fields unless the physical algorithm itself is intentionally being revised and independently validated. Avoid copying an approximate clustering implementation into a diagnostic; alternative analyses reuse the original kernel. Use explicit denominators, exposure and validity flags. New diagnostic-only arrays should remain in aggregate or temporary data structures rather than changing the detector-independent event interface without a clear scientific need.

### 23.2 Automated tests

From the project root with the configured interpreter:

```bash
python -m unittest discover -s tests -v
python -m compileall -q analysis core data_export ui tests main.py
```

Test coverage is divided by numerical responsibility rather than by the order of development:

| Test module | Scope |
| --- | --- |
| `test_pair_timing.py` | Independent pair and tick-slot enumeration, exposure, bin and cut boundaries, raw file regression, QA and HDF5 invariance. |
| `test_port_correlation.py` | Signed cross counts, reference flags across chunks, exposure and block edges, companion windows, output ratios and blocked-arm probabilities. |
| `test_loading.py`, `test_loading_panel.py` | Synthetic raw files, stability, history, probabilities, exact percentiles, HDF5 invariance, Qt plots, cancellation and report comparison. |
| `test_raw_image.py` | Different raw and representative peaks, multi-pixel clusters, failed calibration, time cuts, file alignment, exposure, map agreement, Qt controls and production invariance. |
| `test_pair_panel.py` | Qt worker, cancellation, ROI layout, plots, cached visibility, markers and export. |
| `test_localization.py` | Exact/near ties, repeated hits, invalid energies, inclusive selection, capture configuration, compiled multi-section identity and timing coexistence. |
| `test_ports.py` | ROI validation, independent candidate comparison, exact/near boundary behavior and parallel wrapper aggregation. |
| `test_occupancy.py` | Full/partial bins, alternative memberships, union without duplicate events, independent acquisitions and parallel sparse capture. |
| `test_pnr.py` | Neighbor-rate model against independent reference, reconstructed diagnostic report and config validation. |
| `test_window_sensitivity.py` | Binary T3P end-to-end alternative reconstructions, consistency guard and unknown exposure. |
| `test_dead_time.py` | Independent busy-interval union, known modeled loss, raw end-to-end processing and unknown exposure. |
| `test_roi_size.py` | Centered geometry, boundary/overlap guards, rerun equality and unknown-exposure/input-change handling. |
| `test_integration.py` | Full QA snapshot, HDF5 export invariance, unknown-exposure safeguard, optional original-baseline and downstream compatibility comparison. |
| `test_cluster_size_spectra.py` | All observed exact sizes, bin-by-bin sum, rarity, empty and refreshed selections, numerical plot rendering. |
| `test_spatial_spectra.py` | Individual pixels, overlapping masks and union, coordinate/energy edges, empty regions and plot rendering. |

For an optional high-memory check, run `PYTHONPATH=. python tests/loading_stress.py` from the project root on Linux. This generates 108 million records in three temporary 300 s files, reconstructs them, verifies a known +50 ns lag that straddles fixed 100 ns boundaries, checks 900 spot segments and 35,999,997 file-local gaps, and writes a temporary spot report. Budget roughly 1.8 GB temporary space and substantial free RAM (about 14 GiB process peak in a development run, plus temporary file storage and system overhead). The regular input and simple calibration exercise scale and boundaries. They do not simulate the synchrotron or predict throughput on actual data. This script is outside normal unit-test discovery.

The integration test can also use optional external copies of the exact original root-audit project and earlier downstream analysis source. Set `IFM_BASELINE` to the extracted baseline directory (containing its `main.py` and packages) and `IFM_DOWNSTREAM` to the original downstream Python script when those files are available. These comparisons are optional because the reference projects are not part of the final source archive. Use an actual matching baseline, not a random intermediate version.

```bash
export IFM_BASELINE=/path/to/original/IFM_Preprocessor_PyQt6
export IFM_DOWNSTREAM='/path/to/ifm_parsed_analysis_tk(2).py'
python -m unittest discover -s tests -v
```

The previously verified cumulative code patch was prepared against `IFM_Preprocessor_PyQt6_root_audit.zip`, which already includes the earlier calibration and quadratic-root audit updates. It is not a replacement for those earlier updates. The final exact-size/spatial additions do not change the core reconstruction or HDF5 writer relative to the preceding release. Applying a compatible code patch and replacing README afterward preserves the scientific code; version control can show the separate documentation change.

### 23.3 First real-data acceptance test (recommended)

The supplied synthetic tests establish implementation behavior and regression equality for their test cases, not ground truth on real detector data. A live graphical interface test, actual ESRF data results, full acquisition performance and independent calibration/timing validation are still needed. Use a controlled one-file acceptance test:

- Compare nominal reconstructed event count, timestamps, positions and energies with the previously established trusted reconstruction at identical inputs/settings. Compare dataset contents rather than creation timestamps.
- Verify that selecting/deselecting spectrum curves, adding spatial regions, switching a diagnostic layout and calculating a sweep do not change the nominal HDF5 event selection. Refresh cuts deliberately when testing export changes.
- Check the PyQt6 controls, map picking, zoom/save toolbar and all diagnostic plot selectors on the target operating system. Verify all expected subtabs appear and reports can be saved.
- Run one small candidate-margin and link-window test and inspect counts for known boundary examples where possible. Compare local region counts with an independent NumPy or downstream coordinate mask.
- Record actual resource consumption and time on one full acquisition before scaling up. Compare raw count, calibration validity, modeled exposure and diagnostic coverage to the data logs.
- Preserve the original input/nominal output files and document any discrepancies, including possible calibration matrix correspondence or energy-response issues. Do not hide discrepancies by changing physical assumptions without independent evidence.

### 23.4 Source traceability and documentation scope

This manual follows the modular project source and the supplied IFM ROI geometry. Formula definitions are tied to the named implementation modules, with the nominal hardware recovery reference retained from the code. The explanation does not claim the GUI was live-tested during manual creation, that new experimental data were processed, or that manufacturer-specific calibration uncertainties were resolved. The original example operating parameters are illustrative of the current experiment; actual selected settings and file metadata take precedence. Scientific extensions proposed as external validation steps or examples are clearly distinguished from existing UI functionality. Revisions to the program should update this manual when behavior, units, default values, populations, report formats or assumptions change.

---

## 24. Glossary and reference formulas

| Term | Definition |
| --- | --- |
| AdvaPIX Timepix3 | Pixelated detector system supplying Timepix3 hit data; this project targets its verified two-chip trigger-free T3P mode. |
| ToA | Recorded time-of-arrival counter, converted to local and aligned seconds. |
| FToA | Fine timing code used in the inherited coarse-counter conversion; nominal step 1.5625 ns. |
| ToT | Time-over-threshold counter. A per-hit energy proxy after calibration; raw electronics loading also depends on it. |
| Rollover | Wrap of the 28-bit counter at 6.7108864 s; corrected using original packet order per chip. |
| Calibration coefficients a,b,c,t_c | Pixel-specific parameters of the nonlinear ToT response; t_c is a formal pole, not automatically hardware threshold. |
| Fallback | Assigning a nominal threshold energy to an eligible failed low-ToT inversion; approximation, not independent measurement. |
| Charge sharing | One interaction produces signals in multiple pixels; clustering attempts to reconstruct one event from them. |
| Singlet/doublet/triplet | One/two/three constituent hit records in a cluster. |
| Link window w | Maximum temporal separation for a candidate neighboring hit link. |
| Maximum span S | Maximum earliest-to-latest timestamp difference for a complete cluster. |
| Representative pixel | Nominal coordinate selected by largest usable individual calibrated hit, with deterministic traversal tie behavior. |
| Energy margin ΔE | Difference between leading energy and largest energy at another physical location. |
| Candidate tolerance ε | Test margin defining possible competing locations; not a calibrated physical probability. |
| ROI | Region of interest; integer half-open rectangle for IFM port definitions, arbitrary union of pixels/rectangles for spatial spectra. |
| Port | Interferometer output identified by a chosen software aperture; correct in/out layout must be selected. |
| Acquisition | One independently processed raw T3P file with its metadata/clock reconstruction. |
| Active exposure | Known configured live acquisition interval, distinct from time span of recorded events. |
| PNR | Photon-number-resolving capability within justified spatial and temporal operating limits. |
| Occupancy | Number of nominal or diagnostic-selected events in a defined complete time bin. |
| Conditional single probability | Fraction of nonempty windows with exactly one reconstructed event. |
| Strict / nominal / inclusive | Candidate-membership sensitivity scenarios; nested counts, not probability bounds. |
| Dead time | Interval during which electronics may not independently register another hit; modeled per pixel. |
| Forward-neighbor proxy | Expected adjacent representative event-pair opportunities under independent stationary Poisson rates. |
| QA | Quality-assurance diagnostics and provenance; not a certificate that the true photon stream is known. |
| HDF5 | Binary hierarchical file used for nominal event and legacy QC export. |
| SHA-256 | Content hash used for calibration and ROI identity; not a test of calibration correctness. |

### Reference equations

| Calculation | Expression / convention |
| --- | --- |
| Counter rollover period | `2^28 / 40e6 = 6.7108864 s` |
| Local hit time | `(unwrapped_ToA - FToA/16)/40e6` seconds |
| Forward energy response | `T = aE + b - c/(E-t_c)` |
| Quadratic inverse | `A=a; B=b-a*t_c-T; C=T*t_c-b*t_c-c; E=(-B±sqrt(B²-4AC))/(2A)` |
| Admissible energy root | `finite(E) and E > max(0,t_c)` |
| Neighbor link | Same chip, distinct 8-neighbor pixels, absolute Δt ≤ w, resulting cluster span ≤ S |
| Nominal event energy | Sum of individually calibrated/assigned usable constituent energies; export requires all usable |
| Nominal event time | Earliest constituent ToA + file offset |
| Localization energy margin | `E_max - E_second_at_distinct_pixel` |
| Candidate pixels | `E_max - E_p <= ε` |
| Maximum-energy fraction | `E_max / E_cluster` |
| Port membership | `x0 <= x < x1 and y0 <= y < y1` |
| Port count interval | `[N_nominal - ambiguous_inside, N_nominal + ambiguous_outside]` |
| Exact size rarity | `N_k / N_population` |
| Conditional detected single probability | `W1 / (W1 + W2 + W3plus)` |
| Conditional detected multiphoton probability | `(W2 + W3plus) / (W1 + W2 + W3plus)` |
| Unconditional single probability | `W1 / W_total` |
| Representative rate | `n_i / T_known` |
| Forward-neighbor probability (model) | `1 - exp(-w * sum_neighbor(r_j))` |
| Expected forward pairs (model) | `sum_i(n_i * w * sum_neighbor(r_j))` per acquisition |
| Nominal pixel recovery (model) | `(25*raw_ToT + 475) ns` with adjustable tick/overhead |
| Busy fraction (model) | Length of union of assumed busy intervals clipped to exposure, divided by exposure |
| Estimated lost raw hits (model) | `n*f/(1-f)` per eligible pixel/acquisition |
| Relative sweep count | `100*N(alternative)/N(nominal)` |

All probabilities and ratios require their relevant nonzero denominators. An undefined result should remain unavailable, not be replaced with zero. The formulas are not substitutes for reading the corresponding population, acquisition and model definitions.

---

**End of manual.** The governing design principle is to reconstruct a nominal detector-event stream once, characterize its reliability through transparent diagnostics, retain the required provenance, and keep the downstream experiment analysis independent of camera-specific reconstruction. The validity of the final photon-number-resolving measurement must be demonstrated under the real experimental conditions rather than assumed from the successful operation of the software.
