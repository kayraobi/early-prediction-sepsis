# Feature engineering walkthrough

This is a plain-English tour of `physionet_sepsis/features.py`. It is written so you can
explain every feature to someone who has never seen the code.

## The one rule: causality

A real sepsis warning system runs *live*. At 3 p.m. it only knows what happened up to
3 p.m. — it cannot peek at the patient's 4 p.m. blood test, because that test does not
exist yet. Our features must obey the same rule: **a feature at hour *t* may only use
hours ≤ *t* of the same patient.**

Two habits keep every function causal:

1. **Group by patient** (`groupby("patient_id")`), so one patient's data never leaks into
   another's.
2. **Only look backward** — forward-fill (never backward-fill), trailing windows (never
   centered), differences against *earlier* rows, and cumulative counts. Nothing ever
   reads a future row.

The toy patient used in the examples below has four hours, with heart rate (`HR`) measured
only at hours 1 and 3:

| hour | HR |
|---|---|
| 0 | — (missing) |
| 1 | 80 |
| 2 | — (missing) |
| 3 | 100 |

---

## 1. `add_measured_flags(df, columns)` → `<col>_measured`

**What it does.** For each hour, writes `1` if the value was recorded that hour and `0` if
it was missing. This is the heart of the "patient vs doctor" question: *whether* a test was
ordered is itself a clue about what the clinician suspected.

**Why it is causal.** It only looks at the current hour's own cell — no other rows, no
future. It must run **before** forward-fill, because forward-fill erases the missing values
(the NaNs) that tell us nothing was measured.

**Before / after.**

| hour | HR | HR_measured |
|---|---|---|
| 0 | — | 0 |
| 1 | 80 | 1 |
| 2 | — | 0 |
| 3 | 100 | 1 |

**Questions to check yourself.**
1. Why must this run before forward-fill and not after?
2. In the "patient vs doctor" experiment, which feature set (A, B or C) do these flags
   belong to, and why?

---

## 2. `add_hours_since(df, columns)` → `<col>_hours_since`

**What it does.** Counts how many hours have passed since this column was last measured for
this patient. It is `0` on an hour the value was measured, grows by 1 each hour the value
stays missing, and is **NaN** before the very first measurement (we genuinely do not know
yet).

**Why it is causal.** We carry *forward* the hour of the last measurement and subtract it
from the current hour. Carrying forward only uses past rows, so no future measurement can
change an earlier answer.

**Before / after.**

| hour | HR | HR_hours_since |
|---|---|---|
| 0 | — | NaN (never measured yet) |
| 1 | 80 | 0 (measured now) |
| 2 | — | 1 (1 h since hour 1) |
| 3 | 100 | 0 (measured now) |

**Questions to check yourself.**
1. Why is hour 0 NaN instead of 0?
2. A value that has not been measured for 12 hours is "stale". How does this feature let a
   model notice that?

---

## 3. `add_measurement_counts(df, columns)` → `<col>_n_measured`

**What it does.** A running total of how many times this column has been measured so far in
this patient's stay. A patient who is being tested often (a sign the staff are worried)
builds a higher count.

**Why it is causal.** It is a cumulative sum, which by definition adds up the current row
and all earlier rows only — it never includes rows that come later.

**Before / after.**

| hour | HR | HR_n_measured |
|---|---|---|
| 0 | — | 0 |
| 1 | 80 | 1 |
| 2 | — | 1 (no new measurement) |
| 3 | 100 | 2 |

**Questions to check yourself.**
1. Why does the count stay the same at hour 2?
2. How is this different from `hours_since`, and what does each one capture?

---

## 4. `add_forward_fill(df, columns)` → `<col>_ffill`

**What it does.** Fills the gaps by carrying the last observed value forward. Labs and
vitals are measured irregularly, so most hours are blank; forward-fill gives the model "the
most recent value we know" for every hour. Rolling windows, deltas and the clinical scores
are all built on top of this filled value.

**Why it is causal.** Forward-fill only ever copies a *past* value into a later hour. We
never backward-fill, so hours before the first measurement stay NaN — we refuse to invent a
value we could not have known. And because we group by patient, one patient's last value
never leaks into the next patient's first hour.

**Before / after.**

| hour | HR | HR_ffill |
|---|---|---|
| 0 | — | NaN (nothing seen yet) |
| 1 | 80 | 80 |
| 2 | — | 80 (carried from hour 1) |
| 3 | 100 | 100 |

**Questions to check yourself.**
1. Why do we forward-fill but never backward-fill?
2. What guarantees that the last value of one patient does not spill into the next patient?

---

## 5. `add_rolling(df, columns, window=6)` → `<col>_roll6_{mean,min,max,std}`

**What it does.** For the six dense vitals (HR, O2Sat, Temp, SBP, MAP, Resp), it summarizes
the last 6 hours of the forward-filled value: the average, the lowest, the highest and the
standard deviation (how bumpy it was). This captures *trend and instability*, not just the
latest reading.

**Why it is causal.** The window is **trailing**: at hour *t* it covers hours *t−5…t*, all
in the past or present. It is never centered (a centered window would peek forward).
`min_periods=1` just means we still compute a value early in the stay instead of waiting for
a full 6 hours.

**Before / after** (rolling mean of `HR_ffill`, window 6):

| hour | HR_ffill | HR_roll6_mean |
|---|---|---|
| 0 | NaN | NaN |
| 1 | 80 | 80.0 |
| 2 | 80 | 80.0 |
| 3 | 100 | 86.7 (mean of 80, 80, 100) |

**Questions to check yourself.**
1. Why would a *centered* 6-hour window break the causality rule?
2. What does a large `roll6_std` tell you about a patient's vital sign?

---

## 6. `add_deltas(df, columns)` → `<col>_delta1`, `<col>_delta6`

**What it does.** For the same six vitals, the change compared with 1 hour earlier and with
6 hours earlier. A sudden jump or drop is often more informative than the raw value.

**Why it is causal.** A difference subtracts an *earlier* value from the current one, so it
only reaches backward. Taken inside each patient group, it resets at every new patient.

**Before / after** (`delta1` of `HR_ffill` = this hour minus previous hour):

| hour | HR_ffill | HR_delta1 |
|---|---|---|
| 0 | NaN | NaN |
| 1 | 80 | NaN (no earlier hour) |
| 2 | 80 | 0 (80 − 80) |
| 3 | 100 | 20 (100 − 80) |

**Questions to check yourself.**
1. Why is `delta1` NaN at the patient's first hour?
2. When would `delta6` be more useful than `delta1` for spotting a slow decline?

---

## 7. `add_clinical_scores(df)` → `sirs_score`, `shock_index`

**What it does.** Two well-known bedside signals, both built from forward-filled values.

- **SIRS score (0–4):** one point for each of
  - HR > 90
  - Temp > 38 °C or < 36 °C
  - Resp > 20 or PaCO2 < 32
  - WBC > 12 or < 4

  A missing (NaN) value makes its comparison simply False, so it scores no point. SIRS is
  also our simple rule-based baseline model.
- **Shock index:** `HR / SBP`. A rising shock index can signal circulatory trouble. If SBP
  is 0 the division would be infinity, so we turn those infinities into NaN.

**Why it is causal.** Every input is a forward-filled value, which (from step 4) only uses
the current and past hours. So the scores inherit causality for free.

**Before / after** (using `HR_ffill` and a made-up `SBP_ffill`):

| hour | HR_ffill | SBP_ffill | shock_index |
|---|---|---|---|
| 1 | 80 | 120 | 0.67 |
| 3 | 100 | 110 | 0.91 |

**Questions to check yourself.**
1. Why is it safe (not leakage) to compute SIRS from forward-filled values?
2. If WBC has never been measured yet, how does it affect the SIRS score, and is that
   reasonable?

---

## Putting it together: `build_features` and `feature_groups`

`build_features(df)` runs steps 1 → 7 **in order**. The order matters: the missingness
signals (steps 1–3) are read from the raw NaNs *before* forward-fill (step 4) hides them,
and the rolling windows, deltas and scores (steps 5–7) all need the forward-filled values to
already exist.

`feature_groups(df)` sorts the columns into the three sets for the patient-vs-doctor
experiment:

- **values (A)** — the physiology: forward-filled values, rolling summaries, deltas, shock
  index, plus demographics.
- **test_orders (B)** — the clinician's behaviour: the `_measured`, `_hours_since` and
  `_n_measured` columns, plus demographics.
- **all (C)** — A and B together, plus `sirs_score`.

A and B overlap **only** on the demographic columns (Age, Gender, …), which are neither a
measurement nor a test order. The label `SepsisLabel` and the meta columns
(`patient_id`, `hospital`, `hour`) are never placed in any group.

**Questions to check yourself.**
1. Why does the missingness information (B) have to stay separate from the values (A)?
2. If model B scores almost as well as model C, what would that tell you about whether the
   model is reading the patient or the clinician?
