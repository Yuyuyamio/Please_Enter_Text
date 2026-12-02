# Factory Doctor: diagnose sick machines from their vibrations

**ML Challenge · Hack4Hack · Round 1 (48-hour ranking round)**
**Problem statement and data: 2 Dec 2026, 10:00 AM IST · Uploads open: 3 Dec 2026, 10:00 AM IST → 5 Dec 2026, 10:00 AM IST (48 hours)**

---

## 1. The story

A factory runs thousands of motors: pumps that move water, fans that cool the halls, compressors, and the motors that drive the conveyor belts. When one of them breaks without warning, a whole line stops, and fixing it costs far more than catching the problem early.

Every machine has a small **accelerometer** bolted to it. It records how the machine shakes, 2,048 times a second. A healthy machine hums. A sick machine shakes in its own particular way: an unbalanced rotor wobbles once per turn, a misaligned shaft tugs twice per turn, a cracked bearing knocks like a tiny hammer, a loose bolt rattles.

Maintenance engineers can read these vibrations, but there are far too many machines to check by hand.

Your job: **build a model that listens to a machine's vibration and tells the maintenance team what is wrong with it.**

---

## 2. The task

For every machine in the test set, predict **one of 5 labels**:

| Label | What it is | What it tends to look like |
|---|---|---|
| `healthy` | Nothing wrong | A small vibration at the running speed (**1X**), the machine's normal tones (fan blades, pump vanes), electrical hum, noise |
| `imbalance` | The rotor's weight is off-centre (dirt on a fan blade, a worn impeller) | A **strong, clean sine wave at 1X**, the shaft's rotation frequency. Little else changes |
| `misalignment` | The motor and the machine it drives are not lined up | A **strong 2X** (twice per turn), often with 3X, and a raised 1X |
| `bearing_fault` | A crack or pit in a ball bearing | **Sharp, repeating knocks**: short bursts of high-frequency ringing (500–900 Hz) that repeat at the bearing's **fault frequency**, which is not a whole multiple of the running speed |
| `looseness` | Loose bolts, a cracked base, a worn fit | **Many harmonics** (2X, 3X, … up to 10X), sometimes **half-orders** (0.5X, 1.5X, 2.5X), and a clipped, lopsided waveform |

Each machine has exactly one label.

---

## 3. The data

Each record is **1 second of vibration** sampled at **2,048 Hz** = **2,048 readings** per machine, in units of **g** (acceleration).

| File | Shape | What's inside |
|---|---|---|
| `train_vibration.npy` | 20,000 × 2,048, float16 | Vibration of each training machine |
| `train_machines.csv` | 20,000 rows | One row per machine, **in the same order as the .npy rows**, with the label |
| `test_vibration.npy` | 10,000 × 2,048, float16 | Same as train, no labels |
| `test_machines.csv` | 10,000 rows | Same columns as train, without `label` |
| `bearings.csv` | 6 rows | The fault frequencies of each bearing model |
| `sample_submission.csv` | 10,000 rows | The upload format |

### `*_machines.csv` columns

| Column | Meaning |
|---|---|
| `id` | Machine ID (for example `FD3240032`). Row *i* of the CSV is row *i* of the `.npy` file |
| `machine_type` | `pump`, `fan`, `compressor` or `conveyor_motor`. Each type has its own normal level and tones |
| `rpm` | Running speed in revolutions per minute, from the tachometer (±0.5%). **Running-speed frequency in Hz = rpm / 60** |
| `load_pct` | How hard the machine is working (20–100%). Higher load = a little more vibration |
| `power_kw` | Motor rating |
| `bearing_model` | Which bearing is fitted. Look it up in `bearings.csv` |
| `sensor_mount` | `bearing_housing` (close to the bearing, clear signal) or `motor_base` (further away: weaker knocks, more noise) |
| `age_years` | How long the machine has been in service |
| `temperature_c` | Bearing housing temperature |
| `label` | Train only: the answer |

### `bearings.csv` columns

A damaged bearing knocks at a frequency set by its geometry, given here as a **multiple of the running speed** ("order"):

| Column | Meaning |
|---|---|
| `bpfo_order` | Outer-race fault: knocks at `bpfo_order × rpm / 60` Hz |
| `bpfi_order` | Inner-race fault: knocks at `bpfi_order × rpm / 60` Hz, louder and quieter once per turn |
| `bsf_order` | Ball fault: knocks at `2 × bsf_order × rpm / 60` Hz |
| `ftf_order` | Cage speed: ball-fault knocks get louder and quieter at this rate |

### Loading on a laptop with 8 GB RAM

```python
import numpy as np, pandas as pd
X = np.load('train_vibration.npy').astype(np.float32)   # 20,000 × 2,048 (about 160 MB as float32)
df = pd.read_csv('train_machines.csv')
bearings = pd.read_csv('bearings.csv')

i = 0
x = X[i]                                                  # 1 second of vibration, in g
shaft_hz = df.rpm[i] / 60                                 # running speed in Hz
print(df.label[i], df.machine_type[i], round(shaft_hz, 1), 'Hz')
```

---

## 4. Tips: think like a maintenance engineer

- **Go to the frequency domain.** Take an FFT of each signal. With 2,048 samples at 2,048 Hz, FFT bin *k* is exactly *k* Hz.
- **Measure at the running speed, not at fixed frequencies.** Every machine runs at a different speed, so read the spectrum at **1X, 2X, 3X … 10X** of `rpm / 60` (and at 0.5X, 1.5X, 2.5X). Compare them with each other (2X ÷ 1X, the sum of the high harmonics ÷ 1X).
- **Normal is different for each machine type.** A fan shakes more than a compressor. Combine the spectrum with `machine_type`, `load_pct` and `sensor_mount`.
- **Watch out for look-alikes.** Electrical hum sits at 50 Hz and 100 Hz, so on a machine running at 1,500 rpm (25 Hz) it lands exactly on 2X. Fans have a blade tone at a whole multiple of the speed, and the odd process knock is not a bearing.
- **Bearing knocks are hard to see in a plain FFT.** Engineers use the **envelope spectrum**: band-pass the signal around the ringing (about 400–1,000 Hz), take its envelope (`scipy.signal.hilbert`), FFT that, and look for peaks at the fault frequencies from `bearings.csv`. Statistics such as kurtosis and crest factor help too.
- **Imperfect labels.** About 1% of training labels are mistakes between look-alike classes, as in real maintenance logs. The test labels are clean.

---

## 5. Evaluation

**Macro-averaged F1 score** over the 5 labels: the F1 score is computed for each label and the 5 values are averaged with equal weight. Every fault counts as much as `healthy`, so predicting `healthy` for everything scores close to zero.

- The **live leaderboard** uses a public **30%** of the test machines and updates **every 5 minutes**.
- The **final Round 1 ranking** uses the other **70%** (private), based on each team's best public upload.
- **Every team on the Round 1 leaderboard qualifies for Round 2.**

---

## 6. Submission format

A CSV with exactly two columns and one row for each of the 10,000 test machines:

```csv
id,label
FX4412093,healthy
FX0938121,bearing_fault
FX7710385,misalignment
...
```

- Labels must be spelled exactly as in the table above (lowercase, underscores).
- Every test `id` must appear once. Files that fail these checks are rejected straight away and **do not use up an upload**.
- Upload from the **Leaderboard** tab of your team workspace, **up to 5 times a day** (resets at midnight IST), from **3 Dec, 10:00 AM IST** to **5 Dec, 10:00 AM IST**.

---

## 7. Rules

- Train only on the data provided. Open-source libraries (numpy, scipy, scikit-learn, LightGBM, XGBoost, PyTorch…) are allowed.
- Do not use outside labelled data for this task, and do not hand-label the test set.
- Sharing code, predictions or labels between teams is not allowed and leads to disqualification.
- Keep your code: teams may be asked to show how they made their predictions.

---

## 8. Where to start

1. Run the **starter notebook**. It loads the data, plots one machine of each label, builds simple features, trains a model and writes a valid `submission.csv` in about a minute.
2. **Plot the spectra.** Put a healthy machine next to each fault and mark 1X, 2X, 3X. You will see the differences in ten minutes.
3. Then improve the features: order-tracked FFT amplitudes, their ratios, harmonics, half-orders and the envelope spectrum at the bearing frequencies.
4. Or go deep: a 1D CNN on the raw signal or on its spectrum also works well.

You have a full day with the data before uploads open. Use it.

**Good luck, Factory Doctor.** 🩺⚙️
