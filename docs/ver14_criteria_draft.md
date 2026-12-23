# VER-14 acceptance criteria: draft 3 (23 Dec 2026)

Status: **DRAFT for Peter's review.** Nothing goes to Matrix until Peter approves.

What changed since draft 2:
- **Depth** is now judged on the average within 5 mm of the beam axis, 15 to 35 mm below the pad (Peter, 23 Dec).
- **Off-axis** is now judged outside a cylinder of 10 mm radius, not a 10 mm square (Peter, 23 Dec).
- The **axial length** limit is dropped (Peter, 23 Dec). The length is still reported, for information. The rows after it move up by one: off-axis is now A18 and z = 58 mm is A19.
- A **second array** has been measured. No nominal value needs to change yet.

SPEC-2's old simulated values are retired:
- **Nominal values** come from the 18 Dec measurement, rounded by Peter toward the simulation values.
- **Preset values** (PNP, MI, ISPPA, ISPTA, TIS) are the declared values in 500-00035 and match diathermy PR #141.
- **Beam values** (ERA, width) are stated in VER-14 itself.

## Two arrays against the draft values

- Array 1: WLM44Q80019, 18 Dec, 28.59 V.
- Array 2: WLM44Q80028, 23 Dec, 27.65 V.
- Each was driven at its own calibrated voltage for the released preset.

**Preset file.** Both arrays were measured with the tank script's own copy of the preset (SHA-256 `6ffe0198…`). The release file will be a different file (SHA-256 `edfc60ef…`, diathermy PR #142, not merged yet). Only the displayed values and `depth_mm` (33 → 35) differ; the delays, apodization, voltage and timing are identical, so these measurements still apply. Real sessions must now name the released file with `--preset`; the copy is for the simulator and tests only. After PR #142 is released, start a new session folder, because a session refuses a changed preset file.

Values are derated 0.3 dB/cm/MHz below the 8 mm pad, unless marked "water".

| Row | Item | Nominal | Range | Array 1 | Array 2 | Average | U, k=2 (placeholder) |
|---|---|---|---|---|---|---|---|
| A5 | Frequency | 400 kHz ± 10 % | 360–440 kHz | 403.2 | 401.4 | 402.3 | 0.5 % |
| A6 | Largest per-focus PNP | 410 kPa ± 15 % | 349–472 kPa | 415 | 434 | 424 | 12 % |
| A7 | Largest per-focus MI | 0.65 ± 15 % | 0.55–0.75 | 0.656 | 0.686 | 0.671 | 12 % |
| A8 | Largest per-focus ISPPA | 5.8 W/cm² ± 30 % | 4.1–7.5 W/cm² | 5.83 | 6.32 | 6.08 | 24 % |
| A9 | Spatial-peak ISPTA | 0.75 W/cm² ± 30 % | 0.53–0.98 W/cm² | 0.749 | 0.779 | 0.764 | 24 % |
| A10 | TIS | 1.2 ± 30 % | 0.84–1.56 | 1.18 | 1.15 | 1.17 | 25 % |
| A11 | ERA-equivalent | 7.4 cm² ± 20 % | 5.9–8.9 cm² | 7.36 | 7.96 | 7.66 | 15 % |
| A12 | ISPTA, water | limit | ≤ 3 W/cm² | 0.82 | 0.85 | 0.83 | 24 % |
| A13 | Plane BNR | limit | ≤ 8 | 4.5 | 4.4 | 4.5 | 25 % |
| A14 | Single fault (35 V), ISPTA | limit | ≤ 3 W/cm² | 1.23 | 1.36 | 1.29 | 24 % |
| A15 | Depth below the pad, 5 mm radius average, water | 25 ± 10 mm | 15–35 mm | 27.2 | 29.1 | 28.2 | 4 mm |
| A16, A17 | −6 dB beamwidth, x / y | 11.5 ± 1.5 mm | 10–13 mm | 11.5 / 11.7 | 11.4 / 11.5 | 11.4 / 11.6 | 0.5 mm |
| A18 | Outside 10 mm radius, fraction of peak | limit | ≤ 0.5 | 0.13 | 0.11 | 0.12 | 15 % |
| A19 | Highest point at z = 58 mm, fraction of peak | limit | ≤ 0.85 | 0.63 | 0.61 | 0.62 | 15 % |

For information: the −3 dB axial length was 53.8 mm on array 1 and at least 52.6 mm on array 2. The beam is already at or above half its peak where the scan starts, so this length depends on the starting depth. The depth and z = 58 mm limits bound the beam at both ends.

Every value on both arrays is inside its range. Array 2 is higher than nominal by 6 % in pressure and 9 % in ISPPA, both well inside the tolerance and the measurement uncertainty.

**Pulse timing (A1–A4).** Array 2: pulse length 49.71 ms and interval 100.00 ms pass. **Train length and pulse count have not been measured on either array in these two sessions.** The script waited 8 s before firing, and SONIQ gives up after about 5 s. The script is fixed (23 Dec) but not yet tried in the tank. Take the timing step again before the formal run.

**Recommendation:** keep the nominals until the third array is measured. If it is also high, 420 kPa, MI 0.67 and ISPPA 6.0 would centre the ranges better, and 500-00035 and PR #141 would have to change with them.

## How depth and off-axis are judged

**Depth (A15).** At each depth of the two axial maps, average the time-averaged intensity over a disc of 5 mm radius on the beam axis. The depth is where that average is largest.
- It uses values in water, like the other beam dimensions and SPEC-2 Figure 5.
- The curve is flat near its top. It is within 3 % of the maximum over 27–30 mm on array 1 and 22–32 mm on array 2. Ripple of about 2 % between depths decides where the maximum lands, so the depth is only good to about ± 4 mm.
- That also shows in the derated values: 27.0 mm on array 1, 23.8 mm on array 2. Both ways are inside the range.
- The two axial maps give four radial cuts, so this assumes a roughly round beam. Against the full planes the cuts agree within 3 % at the two deeper planes, and within 12 % at z = 11 mm, where the average is far below its maximum.

**Off-axis (A18).** The largest value at any measured point more than 10 mm from the beam axis, at any depth, as a fraction of the I_TA peak. The ring from 5 to 10 mm is in neither check.

**The z_peak plane stays at the highest point,** not at the disc-average depth. ISPTA has to be measured at the highest point, and the beamwidth is read there. On array 1 the two depths are 6 mm apart, on array 2 less than 1 mm.

**The scan covers enough beyond 10 mm; no change to the scan plan.**

| Where | Covered | Largest value outside 10 mm (array 1 / 2) |
|---|---|---|
| z = 11 mm plane | out to ± 40 mm | 13 % / 11 % |
| z_peak plane | x −75 to 45, y ± 75 mm | 4 % / 4 % |
| z = 58 mm plane | x −75 to 45, y ± 75 mm | 8 % / 7 % |
| All other depths | only 10 to 12 mm out, along x and y | 10 % at the shallowest depth, then 3–9 % |

The gap is the region beyond 12 mm at depths between the planes. The values there would have to be about four times higher than anything on the planes to reach the limit. Widening the axial maps to ± 20 mm would narrow the gap and add about 3 minutes at the 18 Dec scan speed.

## Where the tolerances come from

**What Matrix has.** VER-14 v7 and VER-80 (written 17 Dec) set the *decision rule*, not the size of the uncertainty:
- **Simple acceptance:** the measured value must be inside the tolerance. U (k = 2) is reported beside it.
- **Guarded acceptance:** used for the hard safety limits (A12–A14). The measured value plus U must be inside the limit (ILAC-G8:09/2019).
- VER-14 also says "the uncertainty budget is the approved one". Matrix has **no numeric budget**. The numbers used here are in the script's `docs/ver14_uncertainty_budget.json`, which is marked PLACEHOLDER.

**Tolerance rule in this draft:**
1. Where a standard sets a declared-value tolerance, use it: power ± 20 % and intensities ± 30 % (IEC 60601-2-5, IEC 61689), frequency ± 10 % and ERA ± 20 % (IEC 61689).
2. Where no standard sets one, use about 1.25 × the budget's U, rounded.
3. Check that every tolerance is at least U. Otherwise a conforming unit could fail on measurement noise alone.

Step 3 has to be re-checked when the real budget is derived.

## Changes this needs in Matrix (on Peter's approval)

- **PRODREQ-13:** define the depth as the depth where the average within 5 mm of the beam axis is largest. The 25 ± 10 mm stays. Remove the 30 ± 10 mm axial length. Its beamwidth limit still holds the old 7 ± 1 mm (open question 1).
- **PRODREQ-14, first paragraph:** replace the 10 × 10 mm square with "more than 10 mm from the beam axis, at any depth". The 50 % and 85 % limits stay.
- **VER-14:**
  - Remove the axial length row (A18 in Matrix today) and renumber the two rows after it.
  - New wording for the depth and off-axis rows, and "sidelobes" becomes "off-axis exposure" in the purpose and analysis text.
  - Replace "SPEC-2 values file" and "SPEC-2 tolerance" with the nominal values and tolerances above.
  - Name 500-00035 as the source of the preset's declared values.
- **DOC-24 (VER-14 protocol):** the same rewording and renumbering in the acceptance steps, the set-up and the analysis.
- **VER-80:** step "Effective intensity within the SPEC-2 tolerance of the SPEC-2 nominal value". The plane sum gives 0.14 W/cm² (array 1) and 0.11 W/cm² (array 2); the balance value should replace it once measured.
- **500-00035:** declared PNP 410 kPa, MI 0.65, ISPPA 5.8 W/cm², ISPTA 750 mW/cm², TIS 1.2.
- **Uncertainty budget:** derive it, approve it and put it under document control, so VER-14's "approved budget" points at something real.

The exact PRODREQ text was not re-read for this draft. Check it against the live items before writing.

## Open questions

1. **Beamwidth.** ± 1.5 mm around 11.5 mm? No standard sets it. PRODREQ-13 would have to change to match.
2. **PNP tolerance.** ± 15 % (1.25 × the 12 % pressure U), or ± 20 %?
3. **TIS tolerance.** SPEC-2 shows ± 20 % with ± 30 % proposed. Both arrays pass either way, but ± 20 % is smaller than the 25 % placeholder U.
