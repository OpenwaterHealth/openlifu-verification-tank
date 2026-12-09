# VER-14 acoustic output — scripted procedure on the AIMS tank

Draft, 8 Dec 2026 (rev. 2: no absorber, SONIQ averaging, dithered
correlation averaging near the array), for Peter's review. Replaces the hand-run ONDA/SONIQ
procedure (P14 in the VER-14 v5 draft) for everything measured with the
hydrophone. The balance, mains, stability, pulse-timing, display and drive-log
parts stay manual and are listed in [Manual parts](#manual-parts-unchanged).

Script: `scripts/ver14_acoustic.py`. Analysis: `openlifu_verification/ver14_analysis.py`.
Templates: `docs/ver14_spec2_nominal.json`, `docs/ver14_uncertainty_budget.json`.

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
   drive. The `pulse` step shows the body intensity does not depend on pulse
   length (50–500 µs), so the clinical time-average is built from the body
   intensity × (50 ms − ring-up shortfall) / 100 ms per focus.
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
   0.2–2.0 MHz, PNP/PPP as medians of per-cycle peaks, intensity as mean p²
   over whole cycles / ρc. For the effective pulse length (ring-up
   shortfall), the pickup is fitted as a sinusoid at the drive frequency and
   its 2nd and 3rd harmonics over the stretch where it is alone and steady
   (every element transmitting, no sound yet) and removed while the elements
   transmit, instead of subtracting its power.
7. **Close to the array: dithered correlation averaging, no absorber.**
   Near the array (the 11 mm plane, the shallow end of the axial planes) the
   sound is still arriving while the elements transmit, so the pickup-free
   window holds under 3 cycles, and the steady part of the sound overlaps the
   transmit pickup. The pickup is an electrical copy of the drive: same
   frequency, locked to it, so it cannot be treated as noise and its power
   subtracted (the first draft did that; it is wrong for a coherent signal:
   a pickup 30 % of the sound's amplitude reads anywhere from −50 % to +70 %
   in intensity depending on phase). Instead the point is taken three
   times, at z − λ/3, z and z + λ/3 (λ ≈ 3.7 mm, so ±1.24 mm). The sound
   moves with the hydrophone (by about ±0.83 µs); the pickup does not move.
   The records are lined up on the sound by cross-correlating the falling
   edge of the sound after the last element stops (pickup-free), then
   averaged: the sound adds in step, and the pickup, now 120° apart in the
   three records, cancels. What the average does not explain is taken as
   the pickup, removed from each record, and the average retaken (three
   times), which also removes the pickup's harmonics. On simulated records
   this recovers the intensity within 0.1 % with a pickup as large as the
   sound, and with the sound changing 10 % per mm over the offsets. Which
   points need it is decided from the arrival geometry (clean window under
   3 cycles). The `rfcheck` step tests it on the bench against the clean
   window wherever both exist (15–35 mm), before any map uses it.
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
9. **More data where it is cheap.** 4 averaged records of 4 at each focus
   peak (16 shots; was a single trace), 4 × 4 at each pulse length, every map
   point an average of 4, raw records kept for every peak and every 20th map
   point.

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
2. Water temperature stable within ±1 °C over 30 min; record temperature and DO.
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
| session | Records array, console, operator, water, preset file and SHA-256, the fitted focus table, drive voltage, SONIQ and firmware versions; 3 focus-1 records to check resolution. | Scope ≥ 12 bits (14 expected); drive adjusted for the array's sensitivity. | 1 min |
| depth | Plane waves (8 µs, 30 V) at SONIQ z 30, 40, 50 mm, 16 shots each; fits arrival time against z for the speed of sound and the z offset; relabels SONIQ z to the true distance from the array face. | Fit residual ≤ 100 µm RMS; speed of sound 1450–1530 m/s. | 2 min |
| align | Finds the focus-1 (centre) peak by z, x, y line searches, coarse then fine; relabels SONIQ x/y = 0, 0 there. Tilt: the focus-1 lateral peak at 5 mm before and 10 mm past the peak. | Tilt ≤ 1.5° in x and y (about 0.4 mm over 15 mm). | 4 min |
| acq | At the focus-1 peak: 16 single records (time per record, trigger jitter), then 4 records each with SONIQ averaging 4 and 16 (one fire = 4 or 16 pulses 50 ms apart), then 2 single records to read the resolution again; then 4 single trains against 2 trains averaged 4 (100 ms apart). | Averaged I_PA and PNP within 2 % of single records (train: I_PA within 3 % per focus); no more fires per averaged record than per single record; scope still ≥ 12 bits. Jitter reported (SONIQ correlation only if over 5 ns). | 3 min |
| pulse | At the focus-1 peak: 50, 100, 200 and 500 µs pulses, 4 averaged records each. Body intensity, shortfall; working frequency by zero crossings over the 500 µs body. | Body ISPPA within 3 % of the 500 µs value at every length; shortfall within 2 µs across lengths; frequency 360–440 kHz. | 2 min |
| rfcheck | Foci 1 and 2 at their own x/y, z = 11, 13, 15, 18, 22, 28, 35 mm: each point dithered (z − λ/3, z, z + λ/3) and correlation-averaged. Compared with the clean window of the centre record wherever that holds 3 cycles. Reports the pickup's size against the sound at each depth, and the error the uncorrected emission-window reading would have had. | Dithered I_PA and PNP within 3 % of the clean window at every point that has both (at least 3 depths). | 3 min |
| train | At 4 points (centre peak, focus 2 and its opposite ring focus at the peak depth, centre 15 mm deeper): 4 averaged train records and 4 averaged single-focus records of each focus. | Per focus within 6 dB of the strongest at that point: I_PA within 3 %, PNP within 3 %; the strongest focus at each point the same in both; each pulse's pickup in its slot. | 10 min |
| peaks | For each of the 16 foci: line searches from the preset's own focus position (z ±15 mm step 1, x/y ±3 mm step 0.25, then fine; single records), then 4 averaged records at the peak. | Reported: position against the preset, PNP (median, SD), PPP, ISPPA, MI in water and derated. | 40 min |
| maps | Train mode, 4 averages per point. Axial xz and yz planes (±12 mm step 1, z 11–66 mm step 2.5); the z_peak plane (±15 mm step 1, out to ±75 mm step 5); the 11 mm plane (±20 mm step 1, out to ±40 mm step 5); the post-target plane at z = 58 mm (as z_peak). Points with under 3 clean cycles are dithered (3 records). | All points taken; flags reviewed. | about 4 h (`--estimate-only` gives it from the `acq` timing) |
| analyze | Offline. Everything in section 5. | Acceptance table. | 1 min |

Total immersion about 5 h at 4 averages (the v5 draft planned about 11 h
for single traces). `--averages 1` brings the maps back to about 2.5 h;
`--averages 8` takes them to about 6 h. The axial planes now start at 11 mm
so the −λ/3 offset stays above the 9 mm hydrophone limit.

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
- **Depth of the I_TA maximum** (z_peak, parabolic fit on the largest I_TA
  per z across the axial planes), and that minus 8 mm (below the pad).
- **Axial length** where I_TA ≥ 50 % of the peak (−3 dB) and ≥ 25 % (−6 dB).
- **Beamwidth** at z_peak where I_TA ≥ 25 % of its peak (−6 dB in
  pressure), in x and y through the peak, and the −6 dB area.
- **Sidelobes**: largest I_TA at z_peak outside the 10 × 10 mm square around
  the beam axis, as a fraction of the plane's peak.
- **Post-target**: largest I_TA on the z = 58 mm plane / spatial-peak ISPTA.
- **11 mm plane (IEC 60601-2-5 equivalents)**: the measured points are
  interpolated to a 1 mm grid; A_BCS from the rose fit, ERA-equivalent
  = 1.354 × A_BCS, plane power (sum of I_TA × area), effective intensity
  = power / ERA (from the balance power when `--balance-power-w` is given,
  and from the plane sum; the larger goes to the ≤ 3 W/cm² limit), BNR.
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

## 6. Records

The session folder is the raw record: `session.json` (configuration and
every check), and one folder per step with `log.txt`, `results.csv` (one row
per record or per focus per record), `records*.npz` (raw volts with the scope
settings and timing of each), plots, and the maps' per-grid CSV files. Keep
the whole folder with the test record. SONIQ's own PNP/PPP of each record are
in the rows beside the cleaned values.

## 7. Manual parts (unchanged)

These stay as in the v5 draft: radiation-force balance power at 108/120/132 V
mains (P_120 goes into `analyze --balance-power-w`), stability over a full
treatment, pulse timing of the clinical sequence with the 15 V `lowv` preset
on the hydrophone, the displayed values on Home, the console drive voltage
from the treatment log, the pad temperature rise, and the leak and visual
check of the face after immersion.

## 8. Bench instructions

On the AIMS PC, in your existing dry-run checkout:

```powershell
cd C:\soniq-dryrun; git fetch; git switch feature/ver14-soniq-protocol
```

```powershell
.\.venv\Scripts\python -m pip install -e .
```

Rehearse on the simulated tank first (about 10 minutes; three foci and one
map plane to keep it short):

```powershell
$f = "runs\ver14\fake"; foreach ($st in "session","depth","align","acq","pulse","rfcheck","train","peaks") { .\.venv\Scripts\python scripts\ver14_acoustic.py $st --fake --session $f --water-temp-c 22 --water-do-mg-l 3 --foci 1-3 --peak-repeats 2 --train-repeats 2 }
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
mounting (replace the serial, water values and preset path):

```powershell
$s = "runs\ver14\ARRAY-SN_20261209"; $p = "C:\path\to\release\preset_settings\clinical\diathermy_soft_tissue\diathermy_soft_tissue_settings.json"
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py session --session $s --preset $p --array-serial ARRAY-SN --console-serial CONSOLE-SN --operator PH --water-temp-c 21.5 --water-do-mg-l 2.8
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
.\.venv\Scripts\python scripts\ver14_acoustic.py pulse --session $s
```

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py rfcheck --session $s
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

- Only `session` needs `--preset`; later steps take it from the session and
  refuse a different file.
- If `train` fails, run the maps with `--mode focus`; start with the axial
  planes only (`--grids axial_xz axial_yz`) and check the time estimate.
- If `acq` fails, read why before going on. "More fires per averaged
  record than per single record": SONIQ is missing pulses at that spacing; rerun `acq` with a
  larger `--shot-interval-ms` (and `--train-repeat-ms`) and pass the same
  values to every later step. "Bits": SONIQ's averaging setting knocked the
  scope back to 8 bits; set 14 bits by hand and use `--averages 1` for the
  session. With `--averages 1` everything still runs, with single records.
- If `rfcheck` fails, the maps refuse the shallow points; run the other
  grids (`--grids zpeak post`) and send me the `rfcheck` folder.
- To stop a long step, Ctrl+C. `peaks` and `maps` resume at the next
  focus/point when run again; `--redo` retakes.
- A first short real run is worth doing before the full maps:
  `maps --session $s --grids axial_xz` takes about 12 minutes.

## 9. Assumptions to review

- The released preset is the authority on the focus pattern; SPEC-2 item 5
  is reported against, not used.
- 100 µs pulses at clinical drive give the clinical body intensity (checked
  by the `pulse` step at the focus; not checked at every map point).
- Train firing reproduces single-focus firing (checked by the `train` step
  at four points).
- SONIQ's averaging of N triggers equals the mean of N single records
  (checked by `acq` at the focus, in focus and train mode).
- Close to the array the pickup does not change over ±1.24 mm of hydrophone
  depth, and the sound changes smoothly over it (the dithered average
  removes a pickup that stays put and a straight-line change of the sound;
  `rfcheck` checks the result against the clean window at 15–35 mm, and the
  fit residual of every dithered point is kept).
- The array frame is set by the centre focus: x/y = 0 at its peak, z from
  the plane-wave depth fit. A tilt over 1.5° stops the session.
- Derating path is z − 8 mm (the pad is not tissue); the z value is also
  reported.
- A_aprt for TIS is approximated by the active elements' pitch area.

## 10. Open questions

- **Q14-11 decided: the delays are right.** SPEC-2 item 5 becomes 15 foci on
  a 3.35 mm ring at 35 mm (Matrix wording to approve), and the preset's
  `depth_mm` 33 → 35 in the diathermy application (a new preset file, so
  this procedure's bundled copy and its SHA-256 change with that release).
  The corrected simulation (Q14-8, Q14-13) used 3.35 mm at 35 mm, so its
  values describe the released beam.
- **Train mode in firmware.** 100 µs pulses 1.25 ms apart with the profile
  cycling at each pulse is not something the clinical image does at that
  spacing. The `train` step checks it on the bench; if it fails, focus mode
  works but takes about 29 h for the full maps.
- **Dithered correlation averaging on the 11 mm plane.** Acceptable for
  ERA, BNR and I_E once `rfcheck` passes? It can only be compared with the
  clean window from about 15 mm down; at 11–13 mm the check is the fit
  residual and the pickup estimate staying smooth across the plane.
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
