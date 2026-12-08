# SONIQ dry run: control, capture and analyze through SONIQ

`scripts/soniq_dryrun.py` checks whether the AIMS III tank can be run by a
script the way the verification tank is. In that setup:

- **SONIQ** keeps the positioner, the PicoScope, the hydrophone calibration
  and the file format.
- **The script** fires the Valdara array one pulse at a time through the
  SDK, has SONIQ capture each pulse, and cleans the record with the
  mini-tank method: pre-emission baseline, clean window, median of
  per-cycle peaks.

This is a prototype bench check, not a DV procedure. Each step answers one
question and writes a folder of evidence. Run the steps in order the first
time and stop at the first one that fails.

## 1. What you need

| Item | Detail |
|---|---|
| AIMS III PC | SONIQ **5.3 or later** (Help / About). The scripting DLL ships with it: `SoniqClient64.dll`, usually in the SONIQ program folder (on the AIMS PC, `C:\Program Files (x86)\Soniq`, which the script searches first). If the script can't find it, pass `--dll "<full path>"`. |
| Hydrophone | HNR-500, with its Onda calibration `.txt` loaded in SONIQ: Setup / Measurement Setup → Hydrophone → **Load Text…**. |
| Array and console | A Valdara console and array, connected by USB to **the same PC**. |
| Trigger cable | Console trigger output → the input SONIQ triggers on: External, or a spare channel such as channel B. The script keeps SONIQ's own trigger source, level and slope, so set them once in SONIQ. To override, add `--trigger-source Channel2` (or `External`) and `--trigger-level-v`. |
| Python | 64-bit Python 3.12. |
| Not needed | The PicoSDK. SONIQ owns the scope and the script never opens it. |

### Firmware: load the research images

The script programs the array directly: it writes delays, pulse and trigger
settings. The **clinical** images refuse host writes by design: transmitter
`FDA_MODE` rejects them with `OW_FDA_REFUSED`. You need the **research**
images, which are the ones published as GitHub releases:

| Board | Version | Release asset |
|---|---|---|
| Transmitter | **2.1.0** | `openlifu-transmitter-fw-signed.bin` from https://github.com/OpenwaterHealth/openlifu-transmitter-fw/releases/tag/2.1.0 |
| Console | **1.3.1** | `openlifu-console-fw-signed.bin` from https://github.com/OpenwaterHealth/openlifu-console-fw/releases/tag/1.3.1 |

Flash them with your usual firmware updater. The verification-tank code
needs at least transmitter 2.0.8 and console 1.2.7. The diathermy
application's research context pins `2.1.0-rc.7` / `1.3.0-rc.4`, but
`2.1.0-rc.7` no longer has a GitHub release, so use the pair above for this
dry run. The `arm` step logs the firmware versions it finds, and
`info.json` records them in every capture step.

Close the diathermy application, the operator interface and the
verification-tank app before you start. Each of them holds the console's
USB port.

### Install the script

The prototype is on branch `feature/soniq-client-prototype` of
OpenLIFU-verification-tank. Install it on the AIMS PC from a clone of that
branch:

```powershell
git clone -b feature/soniq-client-prototype https://github.com/OpenwaterHealth/OpenLIFU-verification-tank C:\soniq-dryrun
```

```powershell
cd C:\soniq-dryrun; py -3.12 -m venv .venv; .\.venv\Scripts\python -m pip install -e .
```

Every command below runs from `C:\soniq-dryrun` and writes its results under
`runs\soniq_dryrun\<date-time>_<step>\`.

### Rehearse without hardware (optional)

Add `--fake` to any step to run it against a simulated SONIQ and array. It
is a good way to see what each step prints before the tank is wet.

```powershell
.\.venv\Scripts\python scripts\soniq_dryrun.py shot --fake
```

## 2. Hydrophone safety

- **Default output:** every step defaults to **10 V, 50 µs, one pulse per
  record**.
- **Full-drive guard:** anything above 20 V or 1 ms is refused unless you
  add `--allow-full-drive`. Don't add it until the HNR-500 exposure limit
  is known (VER-14 Q14-20).
- **Plane-wave pulses:** the `depth` step fires 8 µs plane-wave pulses at
  the same 10 V.
- **Stopping:** the console stops after each single pulse. If the script
  is stopped mid-step, its exit handler turns HV off.

## 3. Before the first step, in SONIQ

1. **Water:** fill and degas the tank as usual. Mount the array face down
   with the face in water.
2. **Hydrophone:** Setup / Measurement Setup → Hydrophone: check that the
   serial matches, then **Load Text…** the Onda file.
3. **Temperature:** Setup / Tank Setup → Medium: enter the water
   temperature. SONIQ then computes the speed of sound, which the `depth`
   step uses.
4. **Rough position:** move the hydrophone near the array axis at about
   33 mm from the face.
5. **Fine alignment:** run `align` (below). While it runs, use SONIQ's own
   Search / Align Beam, then Position → **Apply 0, 0** at the peak.

```powershell
.\.venv\Scripts\python scripts\soniq_dryrun.py align --focus-z 33
```

This runs the array continuously at 10 V, 50 µs every 20 ms, focused at
(0, 0, 33 mm). SONIQ stays usable because the script doesn't connect to it
in this step. Press Enter in the PowerShell window to stop the output.

If your x/y origin isn't on the array axis, pass `--x0` and `--y0` (SONIQ
mm) to every later step.

**Scope resolution.** In SONIQ's oscilloscope dialog, set the
PicoScope resolution to **14 bits**. With channel B as the trigger, two
channels are on, and 14 bits is the most the 5000 series allows then.
SONIQ's API cannot set the resolution, so the script only reads it. Every
shot step logs `scope resolution seen in the record: … bits` and warns
once if it is about 8. At 8 bits on 20 mV/div the step size is 0.8 mV,
and a plane-wave arrival is only about 5 mV.

**Trigger channel.** SONIQ has set channel B (the trigger) to inverted
and to a 10x probe. Inverted, a rising-edge trigger fires on the console
pulse's falling edge; at 10x, the trigger level is a tenth of what SONIQ
shows. When the trigger source is a scope channel, each step sets that
channel to not inverted and 1x, writing only a setting that differs:
after those writes SONIQ came back at 8 bits (8 Dec), so check the
resolution again if the log shows `SONIQ channel … ->` lines. It also sets the hydrophone channel to 1x.
It keeps those two settings when it puts SONIQ's other settings back. The
`SONIQ trigger:` log line shows what SONIQ reads back.

**Trigger mode.** Each step sets SONIQ's trigger mode to Normal only
while it takes a batch of records, and back to Auto between batches
(moves, a new pulse). Left in Normal through that gap, about 9 s, SONIQ's
own acquisition timed out (8 Dec). When it connects, it saves SONIQ's scope settings,
and before it disconnects it loads them back (log lines
`SONIQ scope settings saved` / `restored`). Leave SONIQ in **Auto**
trigger mode before a step, so that when SONIQ takes the scope back it
keeps updating instead of waiting for a trigger that never comes. If
SONIQ still shows "oscilloscope timed out" after a step, close the
message. If the next step then hangs on connecting, restart SONIQ, and
send me the step's `log.txt`.

## 4. The steps

For each step: run the command, read the last lines it prints, and keep the
folder. While the script is connected, SONIQ's window is locked, which is
normal. It unlocks when the step ends.

### Step 1: `info`: can we connect and read SONIQ's setup?

No motion and no output.

```powershell
.\.venv\Scripts\python scripts\soniq_dryrun.py info
```

**Pass:** it prints the following and ends with `info: OK`, or lists
`CHECK:` items:
- SONIQ and DLL versions
- positioner and axes
- scope model (PS5244A)
- hydrophone model, serial and calibration file
- sensitivity in V/MPa
- current position
- the current scope settings

**If it fails:**
- `SoniqClient64.dll not found`: pass `--dll`.
- `OpenSoniqConnection failed`: SONIQ isn't running, or another client is
  connected.

`Inverted is ON` is fixed by the next step.

### Step 2: `config`: does SONIQ take our scope settings?

No motion and no output.

```powershell
.\.venv\Scripts\python scripts\soniq_dryrun.py config
```

It sets:
- DC 1M coupling
- Inverted off (scope and hydrophone)
- bandwidth limit off
- trigger mode Normal; trigger source, level and slope as you set them in SONIQ (logged as `SONIQ trigger: …`)
- distance tracking off
- averaging off
- frequency 0.4 MHz, PRF 50 Hz

It then reads every setting back and saves `scope_readback.json` and
SONIQ's own `scope_settings.txt`.

**Pass:** `config: OK; sensitivity at 0.400 MHz = … V/MPa`. Any
`MISMATCH` line names a setting SONIQ didn't keep. Rounding of the
timebase or points is fine; a coupling or trigger name is not.

### Step 3: `move`: can we move the hydrophone and read it back?

Motion only. The hydrophone moves ±0.5 mm on x, y and z, then returns.

```powershell
.\.venv\Scripts\python scripts\soniq_dryrun.py move
```

**Pass:** `move: return error 0.0000 mm -> OK` (0.02 mm or less). Check
that each axis moved the way SONIQ's Position window says it should.

### Step 4: `arm`: does arm-then-fire catch exactly one pulse?

Output: 10 V plane-wave pulses.

```powershell
.\.venv\Scripts\python scripts\soniq_dryrun.py arm --repeats 3
```

SONIQ's `DigitizeWaveform` waits for a trigger. The script starts it,
waits an "arm delay", then fires one pulse. If no record arrives, it fires
again, up to 3 times. The step tries arm delays of 0.02 to 0.4 s.

**Pass:** `arm: shortest delay with one fire per record: <s>`. Use about
twice that value as `--arm-delay-s` from here on (the default is 0.2 s).
The log also shows the transmitter and console firmware versions.

If SONIQ sees no trigger, `DigitizeWaveform` returns after a few seconds
with an empty record. The script logs `SONIQ returned an empty record`,
re-arms and fires again. After 3 misses it gives up on that delay and
says which of two cases it was:
- **Returned before any pulse was fired:** SONIQ isn't waiting for a
  trigger. Check that the trigger mode is Normal and the source is the
  input wired to the console trigger output.
- **Pulses were fired but SONIQ saw no trigger:** check the cable from
  the console trigger output to the input SONIQ triggers on, then the
  trigger source (the `SONIQ trigger:` log line), level and slope. To check the trigger by hand, stop the script
  (SONIQ allows one client at a time), set SONIQ's trigger to that input in Normal mode,
  start an acquisition in the waveform window, and fire a pulse from the
  verification-tank GUI. SONIQ should capture it.

### Step 5: `depth`: does the plane-wave arrival give the depth?

Output: 8 µs plane-wave pulses at 10 V.

```powershell
.\.venv\Scripts\python scripts\soniq_dryrun.py depth --repeats 16
```

The step:
1. Fires 16 pulses.
2. Removes each record's pre-emission baseline.
3. Aligns the records and averages them.
4. Picks the first arrival with the tank's picker.
5. Multiplies the arrival time by SONIQ's speed of sound.

**Pass:** `depth: SONIQ z … mm: arrival … us x … m/s = … mm; offset …
mm`. Look at `depth_<z>mm.png`: the red line should sit on the onset of
the arrival, right after the grey transmit zone.

**Several depths (recommended):** pass the SONIQ z positions to visit.
The hydrophone moves to each one in turn and returns to where it started.

```powershell
.\.venv\Scripts\python scripts\soniq_dryrun.py depth --repeats 16 --depths 20 30 40 50
```

The step fits a straight line through arrival time against SONIQ z,
which gives two numbers:
- **The speed of sound**, from the slope. Compare it with SONIQ's water
  value from its temperature, which is also logged. Expect them to agree
  within a few m/s.
- **The z offset**, from the intercept: true depth = SONIQ z + offset.

`depth_fit.png` shows the points, the line and the residuals. Residuals
should be under about 50 µm.

The offset includes any error in the 114.3 µs trigger-to-emission delay
(0.67 µs per mm), and arrival times alone cannot tell the two apart. So a
steady offset at every depth (for example −0.9 mm) is either a SONIQ z
origin about 0.9 mm off, or a delay about 0.6 µs off. To check which, set
the z origin once by a mechanical touch-off of the hydrophone tip to the
array face; whatever offset is then left is the delay.
- **About 1–3 mm:** fine, within touch-off or tape-measure error.
- **Larger:** the delay or the scope's "offset to first division" is
  wrong. Note the value. `--transmit-delay-us` can be adjusted.

Shallow depths: the transmit pickup rings for a few µs after the pulse
ends. At 20 mm an 8 µs pulse's pickup runs into the arrival, and the
picker took a pickup lobe as the onset, one period (2.5 µs, about 3.7 mm)
early. So when the arrival comes less than 10 µs after the pulse would
end, the step shortens the pulse to whole cycles (one cycle at 20 mm) and
logs `pulse shortened`. Short pulses, under 32 cycles, are cycle-exact.
The 8 µs steps apply only to long elastic-mode pulses. The script asks
for n + ½ cycles, because the SDK rounds the cycle count down and
2.5 µs × 400 kHz would otherwise round to zero.

The plane-wave shots run at 5 mV/div (`--depth-vdiv`): the arrival is a
few mV. The transmit pickup may clip at that range, which does no harm.
Firing every element at once leaves a slowly decaying offset under the
trace after the transmit pickup. As in `verificationtank`'s depth
calibration, the step takes the median of the quiet stretch just after
the skip as that offset (up to 4 µs, ending 2 µs before the expected
arrival), subtracts it, and searches after that stretch. An onset within
a quarter period of the start of the search is refused as leftover
pickup. On 8 Dec, without this, 50 mm read 14.01 µs (20.8 mm), against
33.74 µs from `arrival_time_demo.py`.
In the pick, anything within 2 digitizer steps of zero is ignored, so a
coarse record's single-step blips are not taken as the onset.

Unusable records. SONIQ can hand back a record that is not a new
measurement. The script refuses three kinds and arms the scope again:
- **Empty**: no trigger arrived.
- **Flat**: every sample is the same. SONIQ's scope has stopped, usually
  after an "oscilloscope timed out" message. On 8 Dec this happened at
  30–50 mm, and those records were analysed as data.
- **Repeat**: bit-for-bit the previous record, including one left in
  SONIQ by an earlier run. On 8 Dec a record taken with the 50 mm
  settings came back in a 30 mm run, and read as 47.7 mm. The script
  also clears SONIQ's waveform before each acquisition.

After 3 refusals for one shot, the step stops and says what to do (for a
flat record: close the message in SONIQ, restart SONIQ if the scope stays
stopped).

The scope can arm late after a settings change (new record window or
pulse). For each record the script fires every 0.5 s, up to 8 pulses
(`--max-fires`), which covers about 4 s. That is shorter than SONIQ's own
wait of about 5 s, which ends with "oscilloscope timed out". The log says
`scope armed late: this record needed N fires` when it took more than one
pulse.

The transmit pickup is electrical, so it should start at emission (0 µs)
at any depth. One record's estimate wanders by about 1 µs, so it is not
used to refuse records. Each depth logs the median over its repeats
(`transmit pickup starts at …`), with a CHECK if the median is more than
0.7 µs from 0. The same shift at every depth means `--transmit-delay-us`
is off by that much.

The point count can't be used as a check: SONIQ reports the count it was
asked for (for example 1389), while the PicoScope takes what its sample
rate allows (1250).

Checks the step logs:
- each move's time (`moved z … in … s`);
- `CHECK` if a depth reads more than 3 mm off, which means the
  hydrophone isn't where SONIQ says, or the pick is on the wrong feature;
- `CHECK` with the residual at each depth if the fit's residuals are
  over 100 µm.

Look at that depth's png before trusting the fit.

Add `--apply` to relabel SONIQ's z by the offset (fitted offset if
several depths were run). This doesn't move the hydrophone; it is the
same as Position / Apply.

### Step 6: `shot`: do our cleaned values agree with SONIQ on the same data?

Output: focused pulses at 10 V, 50 µs.

```powershell
.\.venv\Scripts\python scripts\soniq_dryrun.py shot --focus-z 33 --repeats 10
```

Each record is cleaned. `results.csv` gets one row per pulse, and
`shot.png` shows the waveform, the green clean window and the picked
peaks.

**Pass** has three checks:
- `data path (recomputed vs SONIQ whole-record PNP) worst … % -> OK`
  (1 % or less). This proves the transferred volts, the time axis and the
  calibration are SONIQ's own.
- `pnp_mpa` spread over 10 pulses is a few percent or less.
- `baseline_kpa` is the DC offset SONIQ would have folded into its
  number. Over 20 kPa is flagged.

Expect `soniq_pnp_mpa` to differ from `pnp_mpa`. That difference is what
the cleaning removes.

Intensity (decided 7 Dec, VER-14 Q14-5) comes from the mean-square
pressure, not from PNP. The script band-passes each record (0.2 to
2.0 MHz) and averages p² over whole cycles in the clean window, which is
the steady pulse body with no pickup. `isppa_w_cm2` is that value;
`isppa_from_pnp_w_cm2` is the old PNP²/2ρc for comparison. They should
agree within a few percent. Expect the mean-square value to be a little
higher, because PPP is above PNP. Also check:
- `noise_inband_kpa_rms`: the in-band switching pickup between the start
  of emission and the first arrival. It is subtracted only when the
  script integrates the whole arrival.
- `effective_pulse_us` and `ringup_shortfall_us`: the whole arrival's
  energy divided by the body intensity, and the pulse length minus that.
  The shortfall should be a few microseconds and the same at every
  repeat. It needs a record that runs from before emission to about
  20 µs past the end of the arrival.

### Step 7: `foci`: can we fire the 16 foci one pulse each?

Output: 16 foci at 10 V, 50 µs.

```powershell
.\.venv\Scripts\python scripts\soniq_dryrun.py foci --focus-z 33 --repeats 3
```

With the hydrophone fixed on axis, the step steps the focus through the
centre plus 15 foci on a 2.96 mm ring at 33 mm, and captures each one.

**Pass:** 16 lines `focus NN at (x, y, z): PNP … MPa`. The centre focus
should be highest and the ring roughly even; `foci.png` shows the bars.

The delays here come from geometry: the tank's `set_focus`, with all
elements on. They are not the released preset's delays and apodization,
so treat the numbers as a control check, not a result.

### Step 8: `line`: does a scripted line agree with SONIQ's own 1D scan?

Motion and output.

```powershell
.\.venv\Scripts\python scripts\soniq_dryrun.py line --focus-z 33 --half-width-mm 4 --step-mm 0.5 --repeats 3 --soniq-native
```

The step runs in two parts:
1. **Scripted line.** The hydrophone moves along x through the focus, with
   single pulses at each point.
2. **SONIQ's own scan.** With `--soniq-native`, the array is put into
   continuous output (every 20 ms) and SONIQ runs its own 1D scan over
   the same points. That scan's file is saved as `soniq_native_1d.snq`.

**Pass:** `line.png` shows four curves:
- the scripted whole-record PNP, the SONIQ-method value from the same
  pulses, and SONIQ's 1D scan should lie on top of each other;
- the cleaned PNP is the fourth curve.

The log prints the worst difference between the scripted whole-record PNP
and SONIQ's scan.

### Step 9: `analyze`: re-run the cleaning offline

Needs no hardware. It re-reads `shots.npz` from any capture folder and
writes a `<date-time>_reanalysis` folder inside it. Use it to try other
margins, for example `--start-margin-us 2`.

```powershell
.\.venv\Scripts\python scripts\soniq_dryrun.py analyze --folder runs\soniq_dryrun\<folder>
```

## 5. What to send back

Zip `runs\soniq_dryrun` and send it, with:
- the SONIQ version
- the trigger wiring you used
- any step that failed, with its last lines

Each folder holds:
- `log.txt`
- `args.json`
- `info.json`: SONIQ, scope, hydrophone and firmware details
- `results.csv`
- `shots.npz`: the raw volts and settings of every record
- the plots

## 6. What this does not yet cover

- **Released delays:** the released preset's delays and apodization. The
  `foci` step uses geometric delays.
- **Full drive:** full voltage and 50 ms pulses. These are held back by
  `--allow-full-drive` until the HNR-500 limit is known.
- **The 11 mm plane:** a second method there, where the clean window is
  under 3 cycles. Such records are flagged.
- **Validation:** formal validation of the script as test software.

## 7. Carry into the scripted VER-14 / VER-15 procedure

What the 7–8 Dec bench runs taught, to build into the real procedure:

**Order of setup**
1. Start deep, at 40–50 mm.
2. Calibrate depth with plane waves at 30, 40 and 50 mm: the full 8 µs
   pulse, 30 V, 16 repeats. Fit the speed of sound and the z offset
   together, check that the residual is under 100 µm, then relabel z
   (`--apply`).
3. Then search x/y at the focus to align (SONIQ Search / Align Beam, or
   `align`), and set x/y to 0, 0 there.
4. Only then move to the measurement depths.

**Shallow depths (under about 25 mm)**
- Don't use plane waves there for depth. No element sits on the array
  axis, so the arrival starts with the four nearest elements and builds
  up over a few µs. The pulse also has to be cut to one cycle to clear
  the transmit pickup. At 20 mm the pick landed one period late
  (+4.8 mm).
- Use the deep calibration, and focused pulses for measurements at
  shallow depth. A matched filter (`plane_wave_match.py`, in progress for
  155 kHz) could add a shallow check later; it needs a 400 kHz template
  for each pulse length.
- The first arrival comes from elements about 2.5 mm off axis in x and
  y. That lengthens the path by about 0.2 mm at 30 mm and 0.13 mm at
  50 mm, and the fit takes up most of it.

**Scope and trigger (SONIQ + PicoScope 5000)**
- **Resolution:** 14 bits, set by hand in SONIQ's scope dialog; the API
  cannot set it. SONIQ falls back to 8 bits, apparently whenever a
  channel's probe or inversion is written. Check the
  `scope resolution seen in the record` line on every run, and refuse
  data under about 12 bits.
- **Trigger channel B:** a clean trigger source, not inverted, 1x probe.
  The check that trigger and transmit delay are right is the median
  `transmit pickup starts at` line: 0.00 µs, spread under 0.2 µs, after
  the trigger fix.
- **Trigger mode:** Normal only while records are taken, Auto between
  (moves, a new pulse). Otherwise SONIQ times out in the gap.
- **Unusable records:** refuse empty, flat (scope stopped) and repeated
  (old record) records.
- **Late arming:** the scope can arm late after a settings change, so
  keep firing about every 0.5 s for up to about 4 s. That is inside
  SONIQ's own wait of about 5 s.
- **Record length:** the point count SONIQ reports is the requested one,
  not what the PicoScope took. Don't use it as a check.

**Signal processing**
- **Depth pick:** level the trace on the quiet stretch just after the
  skip, as `calibrate_hydrophone_depth` does, because the firing step
  leaves a decaying offset. Search after that stretch, and refuse an
  onset at the start of the search.
- **Short pulses:** the SDK floors duration × frequency to whole cycles,
  so ask for n + ½ cycles to get n.
- **Intensity:** follow the Q14-5 method on the review page. That is the
  band-passed mean square over whole cycles of the clean window,
  effective pulse length from in-band noise, and PNP/PPP from the
  unfiltered per-cycle peaks.
