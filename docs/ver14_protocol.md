# VER-14 Acoustic output characterization (hydrophone)

Rev. 6, 14 Dec 2026, draft for Peter's review. Rev. 6 rewrites the
procedure as operator steps: one scripted run per unit, then the report is
checked row by row. The method-validation work (how the data are captured and
cleaned) moved to `docs/ver14_method_validation.md`, and the
radiation-force balance work moved to its own VER.

## Description

This test shows that the acoustic output of the Valdara array is within the
SPEC-2 nominal values and tolerances for pressure and intensity, within the
PRODREQ-12 hard limits for spatial-peak ISPTA and beam non-uniformity in
normal and single-fault condition, and that the targeted field (depth, beam
dimensions, off-axis and post-target exposure) is within PRODREQ-13,
PRODREQ-14 and SPEC-2 item 13.

The array is mounted face down in an Onda AIMS III tank. A released script
drives SONIQ (the tank's software) and fires the released clinical preset
file itself, as short pulses at each of its 16 foci. It finds each focus,
maps the time-averaged field on four planes, computes every VER-14 quantity
and writes a report with an acceptance table. The operator then checks each
row of that table.

Output power and effective intensity are measured on the radiation-force
balance in a separate VER, which uses the ERA-equivalent from this report.

## Equipment and materials

- Onda AIMS III tank with SONIQ 5.3 or later; PicoScope set to 14 bits.
- Onda HNR-0500 hydrophone, calibrated at 400 kHz, calibration file loaded
  in SONIQ.
- Array fixture holding the array face down and square to the stage
  (figure 1: array in the fixture, hydrophone below the face; figure 2:
  cabling).
- Thermometer and dissolved-oxygen meter.
- Console, power supply and array of production-equivalent build; released
  application and clinical preset package (record the release version).
- AIMS PC with the released verification-tank checkout (record the version).

## Prerequisites

- Method validation complete for this tank set-up and hydrophone, with its
  `train` check passed (`docs/ver14_method_validation.md`). Its results are
  kept with the script, in `openlifu_verification/ver14_method.json`. Repeat
  it after changing the hydrophone, scope, cabling or SONIQ version.
- Hydrophone calibration in date.
- SPEC-2 values in `docs/ver14_spec2_nominal.json` match the released SPEC-2
  version; uncertainty budget in `docs/ver14_uncertainty_budget.json` is the
  approved one.

## Procedure

One sample (one array on one console). The number of samples is set by the sampling SOP.

| # | Step | Action | Expected result |
|---|---|---|---|
| 1 | Water | Fill the tank with deionized water and degas it. Measure the dissolved oxygen and the water temperature; record both. | DO ≤ 4 mg/L; temperature 19–25 °C. |
| 2 | Water stable | Wait 30 min and measure the temperature again; record it. | Within ±1 °C of the first reading. |
| 3 | Mount array | Fit the array face down in the array fixture (figure 1), face no more than 10 mm under the water. Shine a light across the face and look for bubbles; wipe any away with a gloved finger. | Array square in the fixture; face immersed; no bubbles. |
| 4 | Cable | Connect: hydrophone directly to PicoScope channel A (no preamplifier); the console's trigger output to PicoScope channel B; the PicoScope and the console to the AIMS PC by USB; the console to its power supply (figure 2). | Cables as listed. |
| 5 | Power | Switch the console on. Do not start the Valdara application on the AIMS PC. | Console power indicator on. |
| 6 | Start SONIQ | Start SONIQ. Load the hydrophone calibration file (Setup > Measurement Setup > Load Text). Set: channel A probe 1×, Invert off, Subtract mean off, PicoScope resolution 14 bits; trigger source channel B, rising edge, 0.5 V. | Calibration loaded; settings as listed. |
| 7 | Position hydrophone | Jog the hydrophone until its tip is under the centre of the array face, about 35 mm from it, by eye and ruler. | Tip under the face centre, about 35 mm away. |
| 8 | Assign position | In SONIQ, Assign the current position as x 0, y 0, z 35 mm. | SONIQ shows 0, 0, 35. |
| 9 | Open PowerShell | On the AIMS PC, open PowerShell in the verification-tank folder and check the script version (Bench instructions). | Version matches the released version in the test record. |
| 10 | Set names | Type the two names for this test: the session folder (date and array serial) and the clinical preset file of the installed release (Bench instructions). | No error. |
| 11 | Start the run | Type the run command with operator initials, water temperature and DO (Bench instructions), and press Enter. Or enter the same values in the VER-14 window and start the run there. | Within a minute the script prints the console and array serial numbers and firmware versions; record them. |
| 12 | Wait for the run | Leave the tank alone while the script runs its stages (table below, about 3.5 h). Do not move the stage in SONIQ. | The last line reads 'run complete'; no error lines. If the script stops on a set-up check, do what its message says and type the same run command again; it resumes. |
| 13 | Remove array | Switch the console off. Raise the array out of the tank and dry it. Inspect the face and housing. | No water inside; no damage. |
| 14 | Open report | Open analysis\report.md in the session folder. Record the report's file name and time in the test record. | Report present, with the serial numbers recorded at 'Start the run'. |
| 15 | Check A1 | In the report's acceptance table, read row A1: Pulse length. Record the value. | Result 'pass': 50 ms ± 1 %. |
| 16 | Check A2 | In the report's acceptance table, read row A2: Pulse interval. Record the value. | Result 'pass': 100 ms ± 1 %. |
| 17 | Check A3 | In the report's acceptance table, read row A3: Train length, first pulse start to last pulse end. Record the value. | Result 'pass': 1550 ms ± 1 %. |
| 18 | Check A4 | In the report's acceptance table, read row A4: Pulses per train. Record the value. | Result 'pass': 16. |
| 19 | Check A5 | In the report's acceptance table, read row A5: Acoustic working frequency. Record the value. | Result 'pass': 360 to 440 kHz. |
| 20 | Check A6 | In the report's acceptance table, read row A6: Maximum per-focus PNP. Record the value. | Result 'pass': 0.4 MPa ± 15 %. |
| 21 | Check A7 | In the report's acceptance table, read row A7: Maximum per-focus MI. Record the value. | Result 'pass': 0.632 ± 15 %. |
| 22 | Check A8 | In the report's acceptance table, read row A8: Maximum per-focus ISPPA. Record the value. | Result 'pass': 5.333 W/cm2 ± 30 %. |
| 23 | Check A9 | In the report's acceptance table, read row A9: Spatial-peak ISPTA. Record the value. | Result 'pass': 0.8907 W/cm2 ± 30 %. |
| 24 | Check A10 | In the report's acceptance table, read row A10: TIS. Record the value. | Result 'pass': 1.81 ± 20 %. |
| 25 | Check A11 | In the report's acceptance table, read row A11: ERA-equivalent. Record the value. | Result 'pass': 10.6 cm2 ± 20 %. |
| 26 | Check A12 | In the report's acceptance table, read row A12: Spatial-peak ISPTA ≤ 3 W/cm2. Record the value. | Result 'pass': ≤ 3 W/cm2 including the expanded uncertainty. |
| 27 | Check A13 | In the report's acceptance table, read row A13: Plane BNR ≤ 8. Record the value. | Result 'pass': ≤ 8 including the expanded uncertainty. |
| 28 | Check A14 | In the report's acceptance table, read row A14: Single fault. Record the value. | Result 'pass': ≤ 3 W/cm2 including the expanded uncertainty. |
| 29 | Check A15 | In the report's acceptance table, read row A15: Depth below the pad where I_TA averaged over a 5 mm radius is largest. Record the value. | Result 'pass': 15 to 35 mm. |
| 30 | Check A16 | In the report's acceptance table, read row A16: -6 dB beamwidth, x. Record the value. | Result 'pass': 6 to 8 mm. |
| 31 | Check A17 | In the report's acceptance table, read row A17: -6 dB beamwidth, y. Record the value. | Result 'pass': 6 to 8 mm. |
| 32 | Check A18 | In the report's acceptance table, read row A18: I_TA outside a 10 mm radius cylinder on the beam axis, all mapped depths, fraction of the I_TA peak (< 0.5). Record the value. | Result 'pass': ≤ 0.5. |
| 33 | Check A19 | In the report's acceptance table, read row A19: Peak I_TA at z = 58 mm, fraction of the I_TA peak. Record the value. | Result 'pass': ≤ 0.85. |

### What the script does during 'Wait for the run'

| Stage | What it does | Time |
|---|---|---|
| session | Reads serial numbers, hardware IDs and firmware from the devices; records the preset file and its SHA-256, the drive voltage and SONIQ settings; takes 3 records to check the scope resolution. | 1 min |
| depth | Plane waves at three depths; arrival times give the speed of sound and the true distance from the face. Stops if the fit is poor. | 2 min |
| align | Finds the centre focus and sets x, y = 0 there; steers three foci along the array axis to check the tilt. Stops if the tilt is over 1°. | 6 min |
| peaks | Finds each of the 16 foci from the preset's own focus position and takes 4 records at each peak. | 40 min |
| maps | Maps the time-averaged field: two axial planes, the plane at the depth of the peak, the 11 mm plane and the post-target plane. | 2.5 h |
| timing | Fires the preset's whole sequence at 15 V with the hydrophone at the centre focus; measures pulse length, interval, train length and pulses per train. | 1 min |
| analyze | Computes every VER-14 quantity, judges each against the SPEC-2 values file and writes the report. | 1 min |

If a stage stops, the run can be started again with the same command: finished stages are kept, and the peaks and maps resume where they stopped.

## Acceptance criteria

Each row of the report's acceptance table is one criterion and one procedure step (A1–A19), so a failed test names the row that failed.

| Row | Requirement | Criterion | Rule |
|---|---|---|---|
| A1 | PRODREQ-1, 11; SPEC-2 3 | Pulse length: 50 ms ± 1 % | Simple |
| A2 | PRODREQ-1, 11; SPEC-2 3 | Pulse interval: 100 ms ± 1 % | Simple |
| A3 | PRODREQ-1, 11; SPEC-2 3 | Train length, first pulse start to last pulse end: 1550 ms ± 1 % | Simple |
| A4 | PRODREQ-1, 11; SPEC-2 3 | Pulses per train: 16 | Simple |
| A5 | SPEC-2 12.1 | Acoustic working frequency: 360 to 440 kHz | Simple |
| A6 | SPEC-2 10, 12.2 | Maximum per-focus PNP: 0.4 MPa ± 15 % | Simple |
| A7 | SPEC-2 10, 12.2 | Maximum per-focus MI: 0.632 ± 15 % | Simple |
| A8 | SPEC-2 10, 12.3 | Maximum per-focus ISPPA: 5.333 W/cm2 ± 30 % | Simple |
| A9 | SPEC-2 10, 12.3 | Spatial-peak ISPTA: 0.8907 W/cm2 ± 30 % | Simple |
| A10 | SPEC-2 10, 12.4 | TIS: 1.81 ± 20 % | Simple |
| A11 | SPEC-2 11, 12.5 | ERA-equivalent: 10.6 cm2 ± 20 % | Simple |
| A12 | PRODREQ-12 p2 | Spatial-peak ISPTA ≤ 3 W/cm2: ≤ 3 W/cm2 | Guarded |
| A13 | PRODREQ-12 p2 | Plane BNR ≤ 8: ≤ 8 | Guarded |
| A14 | PRODREQ-12 p2 | Single fault: ≤ 3 W/cm2 | Guarded |
| A15 | PRODREQ-13; SPEC-2 13.1 | Depth below the pad where I_TA averaged over a 5 mm radius is largest: 15 to 35 mm | Simple |
| A16 | PRODREQ-13; SPEC-2 13.2 | -6 dB beamwidth, x: 6 to 8 mm | Simple |
| A17 | PRODREQ-13; SPEC-2 13.2 | -6 dB beamwidth, y: 6 to 8 mm | Simple |
| A18 | PRODREQ-14 p1; SPEC-2 13.4 | I_TA outside a 10 mm radius cylinder on the beam axis, all mapped depths, fraction of the I_TA peak (< 0.5): ≤ 0.5 | Simple |
| A19 | PRODREQ-14 p1; SPEC-2 13.5 | Peak I_TA at z = 58 mm, fraction of the I_TA peak: ≤ 0.85 | Simple |

Simple acceptance: the measured value within the limit. Guarded acceptance: the measured value plus its expanded uncertainty (k = 2) within the limit (DV-plan decision rule). The report shows the expanded uncertainty of each guarded row.

## How the results are computed

Every record is cleaned the same way (method in
`docs/ver14_method_validation.md`): the hydrophone sensitivity at 400 kHz
from SONIQ, a 0.05–2.0 MHz band-pass, and the intensity read over whole
cycles of the clean window after the array's switching noise has died away.

- Time-averaged intensity at each map point: duty cycle of the preset (pulse
  length over pulse interval) times the mean pulse-average intensity over the
  16 foci, corrected for the ring-up shortfall measured in method validation.
- Derating: 0.3 dB/cm/MHz over the depth below the 8 mm pad (z − 8 mm).
- MI: derated peak negative pressure over the square root of the frequency.
- Depth: at each depth of the two axial maps, the time-averaged intensity (in
  water) is averaged over a disc of 5 mm radius on the beam axis; the depth is
  where that average is largest.
- Off-axis: the largest value at any mapped point more than 10 mm from the
  beam axis, at every mapped depth, over the spatial peak. The ring from 5 to
  10 mm is in neither check.
- Beam dimensions and post-target values from the time-averaged
  maps; ERA-equivalent and beam non-uniformity from the 11 mm plane by the
  IEC 60601-2-5 method.
- TIS: IEC 62359 non-scanning form.
- Single fault: values scaled to the 35 V top of the drive range.

## Records

- The session folder: `session.json` (configuration, serial numbers,
  firmware, preset SHA-256, set-up checks, the method-validation results
  used), one folder per step with its log and raw records, and
  `analysis\` with `report.md`, `acceptance.csv`, `results.json` and the
  figures.
- Water DO and temperature, serial numbers, inspection result and each
  acceptance row's value and result, in the test record.

## Bench instructions

For the steps 'Open PowerShell', 'Set names' and 'Start the run'.

Open PowerShell in the verification-tank folder:

```powershell
cd C:\Users\lab\Documents\openlifu-verification-tank
```

Check the script version (compare with the released version in the test
record):

```powershell
git describe --tags --always
```

Set the two names. Replace `<array serial>` with the array's serial number
and the preset path with the installed release's:

```powershell
$s = "runs\ver14\20261214_<array serial>"; $p = "C:\path\to\release\preset_settings\clinical\diathermy_soft_tissue\diathermy_soft_tissue_settings.json"
```

Start the run (replace the initials and the two water readings):

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py run --session $s --preset $p --operator PH --water-temp-c 21.5 --water-do-mg-l 2.8
```

If it stops, read the last message, do what it says, and type the same line
again. Ctrl+C stops it safely.

To use the VER-14 window instead of typing the names and the run command,
open it and follow it from the top:

```powershell
.\.venv\Scripts\python scripts\ver14_gui.py
```

After a new method validation, add `--method-session <folder>` to the run
command to use that session's results instead of the ones kept with the
script. The run uses a 2 µs start margin for the clean window either way,
unless `--clean-start-margin-us` is given.

If the connection to SONIQ is lost, the script reconnects and repeats the
step by itself, up to twice. If SONIQ closed or was restarted, its position
zero may be lost: reopen it, set 14 bits in its oscilloscope dialog, check the
position it shows, and start again with a new `$s` name.

The pulse-timing stage fires the same clinical preset file at 15 V, so the
hydrophone can stay in the beam for whole 50 ms pulses. Delays, elements
driven and timing are the clinical preset's own; no second preset file is
needed.

Rehearsal without hardware (a few minutes, two foci and one plane):

```powershell
.\.venv\Scripts\python scripts\ver14_acoustic.py run --fake --session runs\ver14\fake --operator PH --foci 1-2 --grids axial_xz
```

## Assumptions

- The released preset defines the focus pattern; SPEC-2 item 5 is reported
  against, not used to steer.
- 100 µs pulses at clinical drive give the clinical pulse-average intensity
  (shown in method validation, `pulse`); steadiness over the full 50 ms
  pulse is shown on the balance.
- Train firing reproduces single-focus firing (method validation, `train`).
- On the 11 mm plane, points with under one clean cycle are read from the
  emission window, within the spread measured in method validation.
- The fixture holds the array square to the stage; the run checks the tilt
  is under 1° and stops otherwise.
