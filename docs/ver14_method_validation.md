# VER-14 acoustic output: method validation and engineering notes

This is the engineering record behind the VER-14 procedure
(`docs/ver14_protocol.md`, rev. 6, 14 Dec 2026). It explains how the script
measures and cleans each record, and the method-validation steps (`acq`,
`rfcheck`, `pickup`, `pulse`, `train`) that are run **once per tank set-up
and hydrophone** into a method-validation session, not on each unit. The
per-unit VER run takes their results from
`openlifu_verification/ver14_method.json`, which holds the values of the
session `development_20261211`. After a new method validation, update that
file, or pass the new session with `run --method-session <folder>`.

Up to rev. 5 (10 Dec) this file was the VER-14 protocol itself; Peter's
review on 14 Dec split it: the per-unit procedure moved to
`docs/ver14_protocol.md`, and the radiation-force balance work (power,
stability, balance linearity, full pulse, mains by analysis, displayed
values) moves to its own VER. Sections below still describe those manual
parts as they stood on 11 Dec.

Method-validation session (on the AIMS PC, SONIQ at 14 bits, hydrophone in
the tank, array mounted):

```powershell
$m = "runs\ver14\method_20261214"
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py session --session $m --preset $p --operator PH
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py depth --session $m
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py align --session $m
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py acq --session $m --acq-skip-train
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py rfcheck --session $m
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py pickup --session $m
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py pulse --session $m --pulse-steady-min-us 100
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py train --session $m
```

Bench findings that set the script's defaults (11-14 Dec): the trigger
jitters by about 150 ns rms, so SONIQ averaging reads low and every record
is single (`--averages 1`); SONIQ fails on a 20 ms record at 25 samples per
cycle, so whole-train records use 10 samples per cycle with each peak
refined by a parabola; the scope needs about 1 s to arm. `rfcheck` failing
is accepted (the maps log it as CHECK) and `pickup` is expected to say
CHECK (Peter, 10 Dec); `train` must pass for the run to use train mode.

## 1. What changed and why

1. **The real preset, not a model of it.** Every acquisition fires rows of
   the released clinical preset file (delays and apodization exactly as
   released, loaded through the same SDK register build the firmware image
   uses). The script never computes its own focus delays. The preset file
   path and SHA-256 are recorded in the session.
2. **The released preset is 3.35 mm at 35 mm.** Fitting the preset's own
   delays to geometric focusing gives an exact fit (0.00 ns RMS at
   1500 m/s): a centre focus at (0, 0, 35.0) mm and 15 foci on a 3.35 mm
   ring at z = 35.0 mm, 24° apart, focus 2 at (+3.35, 0). Each focus uses its
   own disk of 32–37 elements. The file's `depth_mm` field says 33, and
   SPEC-2 item 5 says 2.96 mm at 33 mm, but neither is what the delays
   encode. **Decided (Peter, 8 Dec): the released delays are correct;**
   SPEC-2 item 5, the preset's `depth_mm` (the displayed depth) and anything
   else that says 33 mm / 2.96 mm change to match. The dry-run `foci` step
   used 2.96 mm; nothing in this procedure does.
3. **Drive at the app's voltage.** The script sets the voltage the released
   application would: preset voltage × preset sensitivity ÷ the array's
   sensitivity from its user config (SDK `adjusted_voltage`), refused
   outside the preset's 25–35 V range.
4. **Short pulses, clinical intensity.** The hydrophone never sees the 50 ms
   clinical pulse. Each record is a 100 µs pulse (40 cycles) at the clinical
   drive. The `pulse` step fires 20, 50, 100, 200 and 500 µs pulses at the
   focus. For a steady pulse the pulse intensity integral (PII) is a straight
   line in pulse length D:

   PII = I_body × (D − shortfall)

   The slope is the body intensity and the intercept gives the ring-up /
   ring-down shortfall. The mean intensity over the clinical pulse D_c is then
   I_body × (1 − shortfall / D_c), so the clinical time-average per focus is
   I_body × (50 ms − shortfall) / 100 ms. The step also follows I_PA through
   the 500 µs pulse (emission window, pickup subtracted, records averaged as
   many times as `pickup` says) to look for drift. What the hydrophone
   cannot do is bound drift over 50 ms: even ±0.5 % per ms of slope
   uncertainty is ±12 % over the clinical pulse. The radiation-force balance
   sees the clinical pulse itself, so `analyze` compares the 11 mm plane-sum
   power (built from short pulses) with the balance power
   (`plane_sum_vs_balance_pct`); that comparison is the check on drift over
   the clinical pulse.
5. **Train mode: all 16 foci in one record.** The preset is loaded whole and
   fired as one 16-pulse train per record, cycling profiles at pulse
   boundaries exactly as the released preset does, but with 100 µs pulses
   1.25 ms apart (the firmware needs 1 ms to switch profiles). Each pulse is
   cut out of the record and cleaned on its own. This makes the full maps
   about 16× faster: about 2.3 h instead of about 29 h, so the grids can be
   bigger than the v5 draft's. The `train` step must show train and
   single-focus firing agree before the maps use it; `--mode focus` is the
   fallback.
6. **Every point cleaned the verification-tank way.** Baseline from the
   pre-emission samples, clean window after transmission stops, band-pass
   0.05–2.0 MHz, PNP/PPP as medians of per-cycle peaks, intensity as mean p²
   over whole cycles / ρc. The low edge was 0.2 MHz; that is close enough to
   400 kHz that the filter ripples the burst by ±4 % within 2–5 µs of its
   start and end, which is where a short clean window sits. At 0.05 MHz the
   ripple is under 0.5 %.
7. **The transmit pickup is switching noise; near the array the clean
   window is short, not missing.** The pickup is a spike at every level
   change of every transmitter (up, ground, down, ground: four per cycle at
   66 % duty), shifted by each element's delay, so for a focused pulse it
   looks like noise. It is not repeated from pulse to pulse. So:
   - It stops shortly after the last element stops switching. The clean
     window runs from then until the first element's sound starts to fall:
     about the one-way time of flight less the longest element delay. With
     no margins that is 3.1 cycles at 11 mm, 3.6 at 13 mm and 9.5 at the
     focus (foci 1 and 2). The first draft's fixed 3 µs + 3 µs margins
     (2.4 cycles) are what made it look missing near the array.
   - The start margin is measured, not guessed: `rfcheck` fires a short
     pulse with the hydrophone at 65 mm, where there is about 30 µs between
     the last switching edge and the sound, and times how long the
     band-passed pickup takes to fall back to the quiet level before
     emission. The longest of 16 records plus 0.25 µs, rounded up to
     0.25 µs, becomes the start margin for the method-validation session.
     The end margin is half a cycle (1.25 µs).
   - The per-unit `run` does not use the measured margin (0.5 µs in
     `development_20261211`). It uses 2 µs (Peter, 23 Dec), the margin both
     arrays were measured with on 18 and 23 Dec, unless
     `--clean-start-margin-us` is given.
   - Intensity needs one whole cycle of clean window, not three. `rfcheck`
     shows a single cycle at either end of the window reads the same as the
     whole window wherever it holds 3 or more, on axis from 18 to 35 mm.
     Points with 1–3 cycles are marked `clean_short`.
   - How much the start margin matters: on the 11 mm plane (±40 mm, worst
     focus at each point), a 1 µs margin leaves every point at least 1.26
     cycles; 2 µs leaves 60 of 289 points under one cycle, 3 µs 74.
   - Because the noise is not repeated, its power can be subtracted while
     elements still switch (the emission-window reading, and the
     effective-pulse-length correction), and averaging lowers it.
     `rfcheck` measures both: the noise while switching with no sound yet,
     in the mean of 1, 2, 4 … 16 records (it should fall as 1/√n), and the
     emission-window reading against the clean window at each depth.
   - Where a point still holds under one clean cycle (mostly the 11 mm
     plane), the emission-window reading (averaged, noise power subtracted)
     stands in for I_PA, marked `emission`. Decided 10 Dec (Peter): the
     11 mm plane accepts that reading with its uncertainty; the effort goes
     into the clean-window values at the treatment depth. On the bench
     (10 Dec, 32 records averaged, reporting band) the emission window read
     between −2.3 % and +5.5 % of the clean window in I_PA, and within 2.4 %
     in PNP, at 35–65 mm. `pickup` records the largest difference for the
     session (`emission_window_spread_pct`) and the report quotes it. PNP is
     only taken from the clean window.
   - Rev. 2's dithering (records at z ± λ/3, correlation-averaged) assumed
     a pickup locked to the drive. It is removed.
8. **Repeats through SONIQ's own averaging.** SONIQ's API has no segmented
   (rapid-block) capture like the mini tank's PicoScope driver; its only
   built-in repeat mode is waveform averaging, which collects N scope
   triggers inside one DigitizeWaveform call (with optional correlation
   alignment, or a median). So each record is one fire that sends N pulses
   (focus mode, 50 ms apart) or N whole trains (train mode, 100 ms apart),
   and SONIQ averages the N records it triggers on, the same pattern as the
   mini tank's sequence trigger with rapid block. One DLL round trip and one
   transfer per N shots instead of per shot. Default N = 4. The `acq` step
   checks it before anything uses it: averaged records must read within 2 %
   of single records, need no more fires than a single record (else SONIQ
   is missing pulses at that spacing), and leave the scope at 14 bits. It also
   measures the trigger jitter; SONIQ's correlation alignment is turned on
   only if the jitter is over 5 ns (`--soniq-correlation`), because on these
   records it would line up on whatever is biggest, which near the array is
   the pickup.
9. **The hydrophone–array echo (bench, 9–10 Dec).** Sound reflected
   from the hydrophone back off the array face reaches the hydrophone again
   2z/c after the first arrival and builds a weak standing wave. Through a
   200 µs pulse the amplitude settles to a steady level at about that time,
   and the early part differs from the steady part by an amount whose sign
   changes every half wavelength of depth: on axis at 49, 49.5, 50, 50.5, 51
   and 51.5 mm the emission window read −2.3, +3.7, +4.2, −1.4, −0.6 and
   +3.3 % of the clean window in I_PA (period about 1.85 mm, λ/2). It is
   not drive droop (the sign changes with depth, and the last 100 µs are
   flat at every depth). The echo is about 2 % of the direct wave in
   pressure, so every hydrophone reading carries about ±2 % in pressure
   (±4 % in intensity) that depends on the exact depth and water
   temperature. It is an uncertainty-budget entry (Q14-24, Q14-26), not a
   correction; reducing it (tilting the hydrophone a few degrees, or an
   absorber collar) is follow-up work.
10. **Machine axes only.** SONIQ's beam coordinates set through its DLL read
   back as set but do not tilt the stage's moves (bench probe, 10 Dec). The
   fixture holds the array square to the stage, so `align` measures the tilt
   and flags a mount over 1°; nothing is corrected.
11. **More data where it is cheap.** 4 averaged records of 4 at each focus
   peak (16 shots; was a single trace), 4 × 4 at each pulse length, raw
   records kept for every peak and every 20th map point. Decided 10 Dec
   (Peter): SONIQ averaging is used only at fixed points (`acq`, `rfcheck`,
   `pulse`, `train`, `peaks`), where `acq` shows it agrees with single records
   and `pickup` shows it lowers the pickup. The maps (the raster) take single
   records; `--map-averages` changes that.

## 2. Equipment

- Onda AIMS III tank with SONIQ 5.3 or later, PicoScope set to **14 bits by
  hand** (the SONIQ API cannot set resolution; the `session` step refuses to
  continue below 12 bits), channel B on the transmitter trigger.
- Onda HNR-0500 hydrophone with its calibration .txt loaded in SONIQ
  (Setup / Measurement Setup / Load Text), traceable at 400 kHz.
- Thermometer and dissolved-oxygen meter for the water (degassed, DO
  recorded before and after).
- The array under test on its console, with the released firmware, and the
  released clinical preset file from the installed release package
  (`preset_settings/clinical/diathermy_soft_tissue/diathermy_soft_tissue_settings.json`).
- The AIMS PC checkout of OpenLIFU-verification-tank on branch
  `feature/ver14-soniq-protocol` (see Bench instructions).

## 3. Prerequisites

1. Array face clean and bubble-free (check with a light after filling;
   the 8 Dec bubble cut the signal visibly).
2. Water temperature stable within ±1 °C over 30 min; record temperature and DO
   (`session --water-temp-c --water-do-mg-l`). Both are required for a
   report session; without them `session` warns, `depth` estimates the
   temperature from the speed of sound, and the report says NOT MEASURED.
3. SONIQ: hydrophone calibration loaded, Invert off, Subtract mean off,
   channel probe 1×, 14 bits.
4. Hydrophone roughly on the array axis, about 40 mm from the face, by eye
   and ruler (the `depth` and `align` steps find the exact place).
5. SPEC-2 version recorded; `docs/ver14_spec2_nominal.json` edited to that
   version's values (the shipped file holds the v8 placeholders, Q14-3).
6. Uncertainty budget in `docs/ver14_uncertainty_budget.json` derived (the
   shipped file holds planning numbers; the guarded criteria are not final
   until it is).

## 4. Procedure

All steps write into one session folder per array mounting. Each step is
safe to re-run; `maps` and `peaks` resume where they stopped. Every step
prints `OK` or `CHECK:`/`ERROR` lines; do not go on past an ERROR.

| Step | What it does | Pass condition | Time |
|---|---|---|---|
| session | Reads the transmitter and console serial numbers, hardware IDs and firmware versions from the connected devices' user configs (no typing); records operator, water, preset file and SHA-256, the fitted focus table, drive voltage, SONIQ and firmware versions; 3 focus-1 records to check resolution. | Scope ≥ 12 bits (14 expected); drive adjusted for the array's sensitivity. | 1 min |
| depth | Plane waves (8 µs, 30 V) at SONIQ z 30, 40, 50 mm, 16 shots each; fits arrival time against z for the speed of sound and the z offset; relabels SONIQ z to the true distance from the array face. | Fit residual ≤ 100 µm RMS; speed of sound 1450–1530 m/s. | 2 min |
| align | In SONIQ's machine axes (every step stays in them): finds the focus-1 (centre) peak by z, x, y line searches, coarse then fine; relabels SONIQ x/y = 0, 0 there. Tilt check: foci steered onto the array axis at 25, 40 and 55 mm with focus 1's 32 elements (not preset rows); each one's x and y beam centre at its own focal depth (Gaussian fit to the main lobe, ±4 mm scans, two passes); a straight line through those three and the focus-1 peak gives the axis direction, with its standard error. No correction is made: the fixture holds the array square to the stage, and SONIQ's beam coordinates do not take effect when set through its DLL. Later steps repeat a failed tilt check. | Level within 1° on each axis at two standard errors. Otherwise CHECK: over 1° means check the array in its fixture; under 1° but scattered means rerun with more depths. | 6 min |
| acq | At the focus-1 peak: 16 single records (time per record, trigger jitter), then 4 records each with SONIQ averaging 4 and 16 (one fire = 4 or 16 pulses 50 ms apart), then 2 single records to read the resolution again; then 4 single trains against 2 trains averaged 4 (100 ms apart). | Averaged I_PA and PNP within 2 % of single records (train: I_PA within 3 % per focus); no more fires per averaged record than per single record; scope still ≥ 12 bits. Jitter reported (SONIQ correlation only if over 5 ns). | 3 min |
| rfcheck | (1) Focus 1 at 65 mm, a 10 µs pulse, 16 single records: time from the last switching edge until the pickup falls to the quiet level; sets the clean-window start margin for the session. (2) Foci 1 and 2 at their own x/y, z = 10, 11, 13, 15, 18, 22, 28, 35 mm, averaged records: clean-window I_PA and PNP, the same from the first and the last single cycle of the window, and the emission-window reading. | Settle time measured in every record; where the window holds 3+ cycles, one cycle (first and last) within 2 % of the whole window in I_PA and PNP, at 3 depths or more. Reported: clean cycles at each depth, emission window vs clean. | 3 min |
| pickup | Focus 1 on axis at 35, 50 and 65 mm (long clean windows), 100 µs pulse, 32 single records each. Offline, records are averaged in disjoint groups of 1, 2, 4 … 32 and each group mean is band-passed 0.05–2.0 MHz (the reporting band), 0.05–1.0 and 0.3–0.5 MHz. Per group, the steady body read while elements still switch (emission window) against the clean window of the same record: I_PA raw, I_PA with the pickup's mean square (measured before the sound arrives) subtracted, the same over the last 10 cycles before switching stops, and the median PNP and PPP. Also, from the same records: pickup rms while switching with no sound yet (reporting band), in the mean of 1, 2, 4 … 32 records. | Noise vs averages at each depth: not repeated pulse to pulse if the mean of 32 is under 1.5/√32 of one record. Reported per band: the fewest records averaged for which every group at every depth reads within 2 % of the clean window in I_PA (subtracted), PNP and PPP (OK if the reporting band gets there with 32 or fewer; CHECK otherwise, as on the bench, because of the echo), and the largest emission vs clean difference with 32 averaged, which is the uncertainty of the `emission` points. | 2 min |
| pulse | At the focus-1 peak: 20, 50, 100, 200 and 500 µs pulses, 4 averaged records each. Clean-window body intensity at the end of each pulse; PII from the mean of the records; straight-line fit of PII against length (body intensity, shortfall, mean intensity over the clinical pulse); I_PA through the 500 µs pulse in 10-cycle slices and its slope; working frequency by zero crossings over the 500 µs body. | Body ISPPA within 3 % of the 500 µs value at every length; PII within 2 % of the line at every length (3 lengths or more); I_PA changes by under 1 % through the 500 µs pulse (or by less than twice its standard error); frequency 360–440 kHz. Reported: drift in % per ms and how far that range could move the mean over the clinical pulse. | 3 min |
| train | At 4 points (centre peak, focus 2 and its opposite ring focus at the peak depth, centre 15 mm deeper): 4 averaged train records and 4 averaged single-focus records of each focus. | Per focus within 6 dB of the strongest at that point: I_PA within 3 %, PNP within 3 %; the strongest focus at each point the same in both; each pulse's pickup in its slot. | 10 min |
| peaks | For each of the 16 foci: line searches from the preset's own focus position (z ±15 mm step 1, x/y ±3 mm step 0.25, then fine; single records), then 4 averaged records at the peak. | Reported: position against the preset, PNP (median, SD), PPP, ISPPA, MI in water and derated. | 40 min |
| maps | Train mode, single records (`--map-averages 1`, the default). Axial xz and yz planes (±12 mm step 1, z 10–65 mm step 2.5); the z_peak plane (±15 mm step 1, out to ±75 mm step 5); the 11 mm plane (±20 mm step 1, out to ±40 mm step 5); the post-target plane at z = 58 mm (as z_peak). Points with a 1–3 cycle clean window are marked `clean_short` (need `rfcheck` run; a failed `rfcheck` is logged as CHECK); points with under one are read from the emission window and marked `emission`. | All points taken; flags reviewed. | about 2.5 h (`--estimate-only` gives it from the `acq` timing) |
| analyze | Offline. Everything in section 5. | Acceptance table. | 1 min |

Total immersion about 3.5 h with single-record maps (the v5 draft planned
about 11 h for single traces). `--map-averages 4` takes the maps to about
4 h, 8 to about 6 h.

Grid sizes are in the script (`DEFAULT_PLAN`) and can be overridden with
`--plan plan.json`; `maps --estimate-only` prints the record count and time
before anything moves.

## 5. Analysis (`analyze`)

For each map point the time-averaged intensity of the clinical sequence is

    I_TA = (pulse length / pulse interval) × (1/16) × Σ_k I_PA,k × (1 − shortfall / pulse length)

with I_PA,k the cleaned body intensity of focus k at that point (16 foci,
one 50 ms pulse each every 100 ms). From the I_TA maps and the peaks:

- **Spatial-peak ISPTA**, water and derated (0.3 dB/cm/MHz over z − 8 mm,
  the tissue path below the pad).
- **Per focus** (peaks step): PNP, PPP, ISPPA, MI = PNP/√f, water and
  derated (MI derated over z − 8 mm and over z, both reported); the maxima go
  to acceptance. Focus positions against the preset: lateral error, depth
  offset, ring radius and rotation.
- **Depth**: at each z of the axial planes, I_TA (water) averaged over a disc
  of 5 mm radius on the beam axis (x = y = 0, set by `align`). The two planes
  give four radial cuts, each standing for a quarter of the disc: mean
  = 2/R² ∫ I(r) r dr. The depth is the maximum of that average (parabolic fit),
  minus 8 mm (below the pad). The report compares the cuts with the whole-plane
  average on the three lateral planes.
- **z_peak**: depth of the highest I_TA (parabolic fit on the largest I_TA per z
  across the axial planes). It places the z_peak plane, where the beamwidth is
  read; it is reported, not judged.
- **Axial length** where I_TA ≥ 50 % of the peak (−3 dB) and ≥ 25 % (−6 dB):
  reported, not judged.
- **Beamwidth** at z_peak where I_TA ≥ 25 % of its peak (−6 dB in
  pressure), in x and y through the peak, and the −6 dB area.
- **Off-axis**: largest I_TA at any mapped point outside a cylinder of 10 mm
  radius on the beam axis, on every map (three lateral planes, and the axial
  planes' outer 2 mm at every z), as a fraction of the spatial-peak I_TA. The
  ring from 5 to 10 mm is in neither this check nor the depth average.
- **Post-target**: largest I_TA on the z = 58 mm plane / spatial-peak ISPTA.
- **11 mm plane (IEC 60601-2-5 equivalents)**: the measured points are
  interpolated to a 1 mm grid; A_BCS from the rose fit, ERA-equivalent
  = 1.354 × A_BCS, plane power (sum of I_TA × area), effective intensity
  = power / ERA (from the balance power when `--balance-power-w` is given,
  and from the plane sum; the larger goes to the ≤ 3 W/cm² limit), BNR.
  With a balance power, the plane-sum power against it
  (`plane_sum_vs_balance_pct`): the plane sum is built from 100 µs pulses,
  the balance sees the 50 ms clinical pulse, so this is the check that the
  pulse stays steady over the clinical length.
- **TIS**: IEC 62359 non-scanning form, max over z ≥ z_bp of
  min(P_α(z), I_TA,α(z) × 1 cm²) × f / 210 mW·MHz, with z_bp = 1.69 √A_aprt
  and A_aprt from the mean active element count × 25 mm². The value over all
  z is reported too (Q14-16).
- **Single fault** (drive at the top of the range, 35 V; Q14-2): ISPTA,
  effective intensity, power × (35 / V_drive)², MI × 35 / V_drive.

Acceptance uses the decision rule of the VER-14 draft: simple acceptance for
SPEC-2 nominal values and geometry, guarded (value + expanded uncertainty
k = 2 within the limit) for the PRODREQ-12 hard limits.

Outputs in `<session>\analysis\`: `report.md`, `acceptance.csv`,
`results.json`, and figures of each plane, the axial profile and the
per-focus peaks.

## 5a. Results in use: `development_20261211`

Run on the AIMS PC on 11 Dec; `pulse` and `train` were repeated on 14 Dec.
Only `train` passed. The other checks failed as shown, and the report prints
them (except `acq`). **The last column is a proposal; Peter has not accepted it yet.**

| Check | Result | Why it failed | Effect on VER-14 (proposed) |
|---|---|---|---|
| `acq` | Failed | SONIQ's averaged records read 12–20 % low in intensity, because the trigger jitters by 150 ns rms. | None: the script takes single records and does not use SONIQ's averaging. |
| `rfcheck` | Failed | One narrow miss: a single cycle at either end of the window read up to 2.5 % off the whole window in intensity (limit 2 %; pressure passed). | The run now skips 2 µs instead of the measured 0.5 µs. The check has not been repeated at 2 µs. |
| `pickup` | Failed | The emission window stays up to 2.4 % off the clean window (limit 2 %), from the hydrophone–array echo. In `rfcheck` it was up to 6.2 % off. | Expected. The uncertainty budget should use the larger figure wherever the emission window is read. |
| `pulse` | Failed on one of three parts | The straight line through 50, 100, 200 and 500 µs misses the 50 µs point by 10 % (limit 2 %). | Very small: with 100, 200 and 500 µs only, as the command above asks for (`--pulse-steady-min-us 100`), the line fits within 1 % and the intensities agree within 0.4 %. A 10 µs error in the shortfall changes the 50 ms pulse by 0.02 %. |
| `train` | Passed | – | Intensity within 1.4 % and pressure within 0.8 % of single-focus firing. |

To close this properly, repeat `rfcheck` with `--clean-start-margin-us 2` and
`pulse` with `--pulse-steady-min-us 100`, then update `ver14_method.json`.

## 6. Records

The session folder is the raw record: `session.json` (configuration and
every check), and one folder per step with `log.txt`, `results.csv` (one row
per record or per focus per record), `records*.npz` (raw volts with the scope
settings and timing of each), plots, and the maps' per-grid CSV files. Keep
the whole folder with the test record. SONIQ's own PNP/PPP of each record are
in the rows beside the cleaned values.

## 7. Manual parts (after the script)

Every step that needs a person comes after the script has aligned and
mapped everything (Peter, 11 Dec), apart from mounting the array at the start,
and except `analyze`, which runs last because it needs the balance power. In
order:

1. Pulse timing is no longer a manual part: the `timing` step fires the
   clinical preset at 15 V with the hydrophone at the centre-focus peak and
   reads it through SONIQ. The release's `lowv` file is not needed; it
   differs from the clinical file only in voltage, voltage range and label.
2. On the radiation-force balance: the console drive voltage from the
   treatment log, power at 120 V mains (P_120 goes into
   `analyze --balance-power-w`), stability over a full treatment, and the
   balance-linearity runs. Mains variation is shown by analysis of the
   external medical-grade 24 V supply's datasheet, not by test.
3. The leak and visual check of the face and housing after all immersion.
4. `analyze`, then effective intensity from balance power, and the displayed
   values on Home.

## 8. Bench instructions

On the AIMS PC, in the checkout on branch `feature/ver14-soniq-protocol`:

```powershell
cd C:\Users\lab\Documents\openlifu-verification-tank; git pull
```

```powershell
.\.venv\Scripts\python -m pip install -e .
```

Rehearse on the simulated tank first (about 10 minutes; three foci and one
map plane to keep it short):

```powershell
$f = "runs\ver14\fake"; foreach ($st in "session","depth","align","acq","rfcheck","pickup","pulse","train","peaks") { .\.venv\Scripts\python scripts\ver14_acoustic.py $st --fake --session $f --water-temp-c 22 --water-do-mg-l 3 --foci 1-3 --peak-repeats 2 --train-repeats 2 }
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py maps --fake --session runs\ver14\fake --grids axial_xz axial_yz
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py analyze --session runs\ver14\fake
```

The simulated array is a set of point sources, so its numbers (focus depth,
widths, power) mean nothing; it only exercises the steps and files.

Then, with the tank wet and SONIQ at 14 bits, one session folder per array
mounting (replace the water values and preset path; the serial numbers are read from the devices):

```powershell
$s = "runs\ver14\20261210_bench1"; $p = "C:\path\to\release\preset_settings\clinical\diathermy_soft_tissue\diathermy_soft_tissue_settings.json"
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py session --session $s --preset $p --operator PH --water-temp-c 21.5 --water-do-mg-l 2.8
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py depth --session $s
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py align --session $s
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py acq --session $s
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py rfcheck --session $s
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py pickup --session $s
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py pulse --session $s
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py train --session $s
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py peaks --session $s
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py maps --session $s --estimate-only
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py maps --session $s
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py analyze --session $s --balance-power-w 1.52
```

Notes:

- Only `session` (and `run`) needs `--preset`, and a real one won't start without it; later steps take it from the session and
  refuse a different file.
- If `train` fails, run the maps with `--mode focus`; start with the axial
  planes only (`--grids axial_xz axial_yz`) and check the time estimate.
- If `acq` fails, read why before going on. "More fires per averaged
  record than per single record": SONIQ is missing pulses at that spacing; rerun `acq` with a
  larger `--shot-interval-ms` (and `--train-repeat-ms`) and pass the same
  values to every later step. "Bits": SONIQ's averaging setting knocked the
  scope back to 8 bits; set 14 bits by hand and use `--averages 1` for the
  session. With `--averages 1` everything still runs, with single records.
- If `rfcheck` fails, the maps still run (logged as CHECK); send me the
  `rfcheck` folder. If only the last-cycle comparison fails,
  the sound starts to fall earlier than the arrival geometry says: rerun
  `rfcheck` with `--clean-end-margin-us 2.5` and pass the same to later
  steps. `--clean-start-margin-us` overrides the start margin (the measured one in
  these steps, 2 µs in `run`).
- `pickup` will usually say CHECK on the bench (the hydrophone-array echo
  keeps the emission window a few % off the clean window). That is expected;
  it records the spread for the report and the maps go on.
- For a development run without a thermometer, leave out `--water-temp-c`
  and `--water-do-mg-l`; `depth` estimates the temperature from the speed
  of sound and the report says NOT MEASURED.
- To stop a long step, Ctrl+C. `peaks` and `maps` resume at the next
  focus/point when run again; `--redo` retakes.
- A first short real run is worth doing before the full maps:
  `maps --session $s --grids axial_xz` takes about 12 minutes.

## 9. Assumptions to review

- The released preset is the authority on the focus pattern; SPEC-2 item 5
  is reported against, not used.
- 100 µs pulses at clinical drive give the clinical body intensity (checked
  by the `pulse` step at the focus for 20–500 µs; not checked at every map
  point). The pulse stays steady from 500 µs to 50 ms: the hydrophone cannot
  show this; the plane-sum power against the balance power does.
- Offline means of single records stand for SONIQ-averaged records in
  `pickup` (true if the trigger jitter `acq` measures is small).
- Train firing reproduces single-focus firing (checked by the `train` step
  at four points).
- SONIQ's averaging of N triggers equals the mean of N single records
  (checked by `acq` at the focus, in focus and train mode).
- The pickup dies away as quickly after the last edge at every hydrophone
  position as it does at 65 mm (it is electrical; `rfcheck` measures it once
  per session, at 65 mm, where there is room to see it).
- A single clean cycle reads the same as many wherever the field is steady
  (checked by `rfcheck` on axis at 18–35 mm; at 10–13 mm there are under 3
  cycles to compare with).
- The array frame is set by the centre focus: x/y = 0 at its peak, z from
  the plane-wave depth fit, in SONIQ's machine axes. The fixture holds the
  array square to the stage; `align` checks the tilt is under 1° (at 1°,
  65 mm is about 0.6 mm off the axis). A focus steered to (0, 0, z) peaks on
  the array axis, so the steered foci trace it.
- On the 11 mm plane, points with under one clean cycle are read from the
  emission window, within the spread `pickup` measured (up to 5.5 % in
  intensity on the bench, 10 Dec).
- Derating path is z − 8 mm (the pad is not tissue); the z value is also
  reported.
- A_aprt for TIS is approximated by the active elements' pitch area.

## 10. Open questions

- **Q14-11 decided: the delays are right.** SPEC-2 item 5 becomes 15 foci on
  a 3.35 mm ring at 35 mm (Matrix wording to approve), and the preset's
  `depth_mm` 33 → 35 in the diathermy application (a new preset file; real
  sessions take it with `--preset`, and the copy in this repo is for the
  simulator and tests only).
  The corrected simulation (Q14-8, Q14-13) used 3.35 mm at 35 mm, so its
  values describe the released beam.
- **Train mode in firmware.** 100 µs pulses 1.25 ms apart with the profile
  cycling at each pulse is not something the clinical image does at that
  spacing. The `train` step checks it on the bench; if it fails, focus mode
  works but takes about 29 h for the full maps.
- **Short clean windows on the 11 mm plane.** On axis there are about 3.1
  cycles before margins; off axis the window is shorter, and how many
  points keep a whole cycle depends on the measured start margin (all of
  them at 1 µs, about a fifth under one cycle at 2–3 µs). Those points use
  the emission-window reading if `rfcheck` clears it. Acceptable for ERA,
  BNR and I_E? `maps --estimate-only` gives the count before anything moves,
  and the analysis reports how many points used each method.
- **Is the switching noise really not repeated?** If `rfcheck` finds it
  partly repeated (averaging leaves a floor), the emission-window reading
  and the effective-pulse-length correction are biased by that floor; the
  clean-window results are not affected.
- **Pickup on the bench.** The simulated tank's pickup is small (about
  10 kPa rms in one record), so `pickup` passes there with 4 records
  averaged; the real level decides. With a larger pickup (unit test, about
  150 kPa rms) one record reads I_PA 13 % high raw, and the peaks 19 % high:
  subtracting the pickup's mean square removes the intensity bias, but
  nothing removes the peak bias except averaging records. The narrow
  0.3–0.5 MHz band also spreads the sound into the window where the pickup
  is measured, so it over-subtracts slightly; it is there to compare, not
  to report.
- **Drift over the clinical pulse.** How close must the plane-sum power be
  to the balance power before the short-pulse extrapolation counts as
  checked? Both carry the hydrophone and balance uncertainties.
- **SONIQ averaging spacing.** 50 ms between pulses and 100 ms between
  trains are guesses at SONIQ's re-arm time; `acq` shows whether they hold,
  and shorter spacing would cut the map time.
- **Derating distance**: z − 8 mm (used) or z.
- **TIS method**: the formula above against the openlifu-python routine
  that produced SPEC-2's 1.81 (Q14-16).
- **Uncertainty budget**: the JSON holds planning numbers; the guarded
  results are provisional until it is derived.
- **Sample size** (Q14-4): with about 3.5 h per array, mapping every DV
  array is now practical.
