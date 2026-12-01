# 💡 Smart Lighting System with AI Ambient Adaptation — AIoT Simulation Pipeline

An end-to-end **AIoT simulation** that learns to set a bulb's brightness from **ambient light, occupancy and time of day**, then carries every decision out through a simulated **MQTT → PWM → soft-fade LED driver**. Run it and you get a **verified, explainable Decision Tree**, a **30-day energy and cost report** (41.75 % less energy than a motion-sensor switch) and a **Streamlit dashboard with an animated virtual bulb**. Every decision is checked against **all 144 possible sensor states**, an occupied room is **never switched OFF**, and the deployed model is only **6.3 KB**. No hardware, MQTT broker or API key is needed.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![pandas](https://img.shields.io/badge/Data-pandas-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/Numerics-NumPy-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Plots-Matplotlib%20%2B%20Seaborn-11557C)
![MQTT](https://img.shields.io/badge/Messaging-MQTT--style%20(simulated)-660066?logo=mqtt&logoColor=white)
![PWM](https://img.shields.io/badge/Driver-8--bit%20PWM%20(simulated)-informational)
![pytest](https://img.shields.io/badge/Tests-97%20passing-brightgreen?logo=pytest&logoColor=white)
![Hardware](https://img.shields.io/badge/Hardware-none%20(pure%20simulation)-lightgrey)

> 🌐 **Live Demo:** [smart-lighting-ai.streamlit.app](https://smart-lighting-ai.streamlit.app/)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20App-brightgreen?logo=streamlit&logoColor=white)](https://smart-lighting-ai.streamlit.app/)

*Built as an **AIoT** (Artificial Intelligence & Internet of Things) course project at **Dawood University of Engineering and Technology (DUET), Karachi**.*

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Live Demo](#-live-demo)
- [Technology Stack](#-technology-stack)
- [Components](#-components)
- [Key Features](#-key-features)
- [Pipeline Architecture](#-pipeline-architecture)
- [Control Rule & Model Design](#-control-rule--model-design)
- [Safety & Reliability Design](#-safety--reliability-design)
- [Configuration](#-configuration)
- [Dataset](#-dataset)
- [Sample Output](#-sample-output)
- [Screenshots](#-screenshots)
- [Testing & Validation](#-testing--validation)
- [System Architecture](#-system-architecture)
- [How to Run](#-how-to-run)
- [Deployment on Streamlit Cloud](#-deployment-on-streamlit-cloud)
- [Project Structure](#-project-structure)
- [Calibration & Tuning](#-calibration--tuning)
- [Known Limitations](#-known-limitations)
- [Troubleshooting](#-troubleshooting)
- [Real-World Applications](#-real-world-applications)
- [Team](#-team)

---

## 📌 Project Overview

Most lights run at full power whenever someone is in the room — or all day. A simple motion sensor saves energy by switching OFF an empty room, but it still ignores how much daylight is already there. A smart light should **dim itself when daylight is enough, brighten when it is dark, and never leave an occupied room in the dark**. This project builds that controller as a complete AIoT loop, entirely in software:

1. **Simulate the room** — synthetic sensors produce ambient light, occupancy and hour of day. A separate chronological simulator (daylight curve, drifting clouds, people who stay for a realistic time) produces a continuous 30-day stream.
2. **Learn the control policy** — three classifiers (Decision Tree, k-NN, Random Forest) are compared with 5-fold cross-validation. The winner is chosen **without peeking at the test set**, and the smallest model wins near-ties.
3. **Verify exhaustively** — the sensor space is finite (3 ambient × 2 occupancy × 24 hours = **144 states**), so the chosen model is checked against the control rule on **every possible state**.
4. **Act like a real fixture** — each decision becomes an **MQTT-style command**, an **8-bit PWM duty value** and a **soft fade** (50 %/s) with exact energy accounting.
5. **Measure and explore** — a 30-day simulation compares the AI with an always-on bulb and a motion-sensor switch, and a Streamlit dashboard with a virtual bulb lets anyone explore it. **97 automated tests** keep every number reproducible.

### 🎯 Objectives

- **Adapt brightness automatically** from ambient light, occupancy and hour of day
- **Safety first** — never switch OFF while the room is occupied; switch OFF when it is empty
- **Use less energy** than an occupancy-only motion switch, and prove it with a physically consistent energy model
- **Stay explainable and small** — a readable Decision Tree (6.3 KB) that could run on a microcontroller
- **Be honest about the data** — measure accuracy against noisy labels *and* against the clean rule, and report the noise ceiling instead of a flattering number
- **Cover the whole AIoT loop** — sensing, edge AI, messaging, actuation, energy analytics and a dashboard
- **Ship like a real project** — one-command pipeline, self-healing model files, a layout-checked README and an offline test suite

---

## 🌐 Live Demo

| Service | URL |
|---|---|
| 🖥️ **Web App (Streamlit dashboard)** | [https://smart-lighting-ai.streamlit.app/](https://smart-lighting-ai.streamlit.app/) |
| 💻 **Source Code** | [github.com/Hamza-Asif-ai/Smart-Lighting-System-With-AI-Ambient-Adaptation](https://github.com/Hamza-Asif-ai/Smart-Lighting-System-With-AI-Ambient-Adaptation) |

> ⏱️ The app runs on Streamlit Community Cloud, which puts apps to sleep when they are idle. If you see a "wake up" screen, press the button and wait a moment.

> 🔒 Everything is **simulated data** — the app asks for no login, collects no personal data and makes no network calls to other services.

---

## 🧰 Technology Stack

| Component | Technology |
|---|---|
| Language | **Python** 3.10+ (tested on 3.12) |
| Machine Learning | **scikit-learn** — `DecisionTreeClassifier`, `KNeighborsClassifier` (with `StandardScaler`), `RandomForestClassifier`, stratified cross-validation |
| Data & Numerics | **pandas**, **NumPy** — synthetic sensor data and a chronological day simulator |
| Visualisation | **Matplotlib** + **Seaborn** — 12 report figures, rendered headless |
| Dashboard | **Streamlit** — 5 tabs, with the virtual bulb and day player built as self-contained HTML / SVG / JavaScript |
| Actuator Model | Pure Python — MQTT-style JSON command, 8-bit PWM duty, linear soft fade, exact trapezoid-rule energy |
| Persistence | `joblib` model file + JSON metadata (scikit-learn version and schema are checked on load) |
| Quality Gates | **pytest** (97 tests) plus Streamlit's headless `AppTest` for the dashboard |
| Deployment | **Streamlit Community Cloud** (main file `dashboard/app.py`) |

---

## 🧩 Components

| # | Module | Input → Output |
|---|---|---|
| 1 | **Sensor Simulator** (`src/sensor_simulator.py`) | Seed → 3,000 labelled readings, plus a chronological 5-minute stream with daylight, clouds and occupancy |
| 2 | **Features** (`src/features.py`) | Raw readings → validated, ordinal-encoded model input (rejects invalid values) |
| 3 | **Training Pipeline** (`src/train_model.py`) | Dataset → cross-validated comparison, selected model, metadata and readable tree rules |
| 4 | **Inference Engine** (`src/inference.py`) | Reading(s) → brightness label; rebuilds a missing or incompatible model automatically |
| 5 | **Actuator** (`src/actuator.py`) | Decision → MQTT-style command, PWM duty, soft fade, power and energy log, virtual-bulb HTML |
| 6 | **Energy Analysis** (`src/energy_analysis.py`) | 30-day stream → kWh, PKR and savings for four strategies |
| 7 | **Visualisation** (`src/visualize.py`) | Data and decisions → report figures |
| 8 | **Dashboard** (`dashboard/app.py`) | Everything above → an interactive 5-tab Streamlit app |
| 9 | **Orchestrator** (`run_all.py`) | One command → all six pipeline stages (optionally followed by the tests) |

### 🧩 AIoT concepts demonstrated

| Concept | Where it lives |
|---|---|
| **Sensing** | `src/sensor_simulator.py` — ambient light, occupancy and time of day, with realistic daily patterns |
| **Edge AI** | A 6.3 KB Decision Tree with human-readable rules (`outputs/decision_tree_rules.txt`) |
| **Messaging (MQTT)** | `command_message()` in `src/actuator.py` — topic plus a JSON payload (formatted only, no broker) |
| **Actuation** | `DimmableBulb` — 8-bit PWM duty, 50 %/s soft fade, redundant commands suppressed |
| **Energy analytics** | `src/energy_analysis.py` — physically consistent kWh / PKR model with honest baselines |
| **Cloud dashboard** | `dashboard/app.py` — deployed on Streamlit Cloud |
| **Reproducibility & testing** | Fixed seeds, `run_all.py`, and `tests/` (97 checks) |

---

## ✨ Key Features

| Area | What you get |
|---|---|
| 🌤️ **Realistic day simulation** | Sine-shaped daylight, per-day cloudiness, drifting cloud noise and sticky Markov-chain occupancy in 5-minute steps |
| 🧪 **Honest model comparison** | 5-fold CV on the training split only, then a held-out test; scores against noisy **and** clean labels; noise ceiling reported |
| ✅ **Exhaustive verification** | The chosen model is compared with the control rule on all **144** sensor states ("rule coverage") |
| 🔍 **Explainability** | Feature importance, confusion matrix and the full set of IF / ELSE rules learned by the tree |
| 🛡️ **Safety guarantee** | No OFF decision for an occupied room — checked on every state and on 4,920 occupied simulation steps |
| ⚙️ **Realistic actuator** | MQTT-style command → 8-bit PWM duty → soft fade; energy integrated exactly during the fade |
| 💡 **Virtual bulb** | An animated bulb that fades from its previous level, plus a Play / Pause / slider player that replays a whole day |
| ⚡ **Energy & cost report** | Always-on vs occupancy-only vs rule vs AI over 30 days, in kWh and PKR |
| 🔁 **Self-healing model files** | A missing, corrupt or version-mismatched model is retrained automatically in a few seconds |
| 🧰 **One command** | `python run_all.py` runs data → training → inference → plots → energy → actuator |
| 📊 **Dashboard** | Live Prediction, Virtual Bulb, Day Simulation, Model Performance and About tabs |
| 🧪 **Tests** | 97 offline tests, including a check that every command in this README points to a real file |

---

## 🧭 Pipeline Architecture

```mermaid
flowchart TD
    S["Sensor simulator<br/>hour · ambient · occupancy"] --> F["Feature encoding<br/>+ input validation"]
    F --> T["Training pipeline<br/>3 models · 5-fold CV"]
    T --> V["144-state verification<br/>+ 6.3 KB Decision Tree"]
    V --> I["Inference engine<br/>predict_action()"]
    D["30-day day simulator<br/>daylight · clouds · occupancy"] --> I
    I --> A["Actuator<br/>MQTT-style command"]
    A --> P["8-bit PWM driver"]
    P --> B["Soft fade → bulb"]
    I --> E["Energy analysis<br/>kWh · PKR · savings"]
    B --> E
    E --> U["Streamlit dashboard<br/>5 tabs + virtual bulb"]
    I --> U
```

### `run_all.py` — the six stages

```
sensor_simulator.py → train_model.py → inference.py → visualize.py → energy_analysis.py → actuator.py
(3,000 samples)       (CV + 144-state   (100 readings   (figures)      (30-day kWh / PKR)  (one simulated day:
                       check + rules)    + log)                                              commands + PWM + fade)
```

### Self-healing model files

```
Model file missing, corrupt, older schema, or saved by a different scikit-learn version
→ retrain automatically (about 3 seconds) and print a notice
→ the dashboard and the API keep working
```

---

## 🎯 Control Rule & Model Design

The training labels come from a transparent hand-written control rule, with a little noise added so the models cannot simply memorise it:

| Situation | Brightness |
|---|---|
| Room empty | **OFF** |
| Occupied · High ambient light | **20 %** |
| Occupied · Medium ambient light | **50 %** |
| Occupied · Low ambient light · daytime (07:00–17:59) | **80 %** |
| Occupied · Low ambient light · night (18:00–06:59) | **90 %** |

A model is only as trustworthy as its evaluation, so the design choices are deliberate:

| Choice | What it does |
|---|---|
| **Ordinal encoding** | `Low=0, Medium=1, High=2` and `OFF … 90%` as `0–4`, so trees and k-NN see a meaningful order and the exported rules are readable |
| **Selection on CV, not on the test set** | The model is chosen by 5-fold CV F1 on the training split; the 600 test samples are only used for reporting |
| **Smallest model wins ties** | Models within 0.005 CV F1 of the best are tied, and the one with the smallest saved size is deployed (edge-friendly) |
| **Regularised tree** | `max_depth=5, min_samples_leaf=10` stops the tree from memorising a handful of noisy labels in rare sensor states |
| **Noise-aware metrics** | 7 % of labels are deliberately wrong, so accuracy against them tops out near **93 %**. The clean-label accuracy shows what was really learned |
| **Rule coverage** | The model is checked against the control rule on all 144 possible states — something real-world ML problems rarely allow |
| **Independent simulation seed** | Training uses seed 42; day simulations use seed 43, so the demo stream is not training data |
| **Honest energy baselines** | Always-on (worst case) and occupancy-only (a motion switch) — the conservative comparison — plus the rule itself as a reference |

---

## 🛡️ Safety & Reliability Design

| Layer | What it does |
|---|---|
| **Never dark when occupied** | No OFF output for any occupied state; verified on all 144 states and across 4,920 occupied steps in the 30-day run |
| **Empty room → OFF** | Verified on every empty state |
| **Input validation** | `src/features.py` rejects unknown ambient names, occupancy outside 0 / 1 and hours that are not integers from 0–23 |
| **Deterministic runs** | Fixed seeds everywhere; the dataset regenerates byte-for-byte |
| **Self-healing artefacts** | A schema or scikit-learn version mismatch triggers an automatic retrain instead of a crash |
| **Actuator limits** | Brightness is clamped to 0–100 %, PWM duty to 0–255, and redundant commands are suppressed like a real controller would |
| **Exact energy accounting** | Fade energy is integrated with the trapezoid rule; a test proves a 60 W bulb can never use more than 43.2 kWh in 30 days |
| **Safe HTML embedding** | The virtual bulb and day player are generated from internal data only, with `</` escaped, and make no external requests |
| **Privacy by design** | No accounts, no personal data, no API keys, no network calls |
| **Truthful docs** | A test fails if a command in this README points to a missing file, and another runs every script directly from any directory |

---

## 🔧 Configuration

There are **no environment variables or secrets**. All settings are constants in [`src/config.py`](src/config.py) with sensible defaults:

### Data & model

| Constant | Default | Why |
|---|---|---|
| `N_SAMPLES` | `3000` | Number of synthetic training readings |
| `NOISE_RATIO` | `0.07` | Fraction of labels moved to a neighbouring level (exactly 210 of 3,000) |
| `TEST_SIZE` | `0.2` | Held-out test fraction (stratified) |
| `CV_FOLDS` | `5` | Cross-validation folds on the training split |
| `SELECTION_TOLERANCE` | `0.005` | CV F1 margin within which the smallest model wins |
| `RANDOM_SEED` / `SIM_SEED` | `42` / `43` | Dataset + training seed, and an independent seed for simulations |

### Energy, actuator and simulation

| Constant | Default | Why |
|---|---|---|
| `BULB_FULL_WATT` / `WATT_MAP` | `60` W | 20 % = 12 W, 50 % = 30 W, 80 % = 48 W, 90 % = 54 W (linear in brightness) |
| `PRICE_PER_KWH_PKR` | `25` | **Assumed tariff** — replace it with the rate from your own bill |
| `STEP_MINUTES` / `SIM_DAYS` | `5` / `30` | Sensor reading interval and simulated length (8,640 steps) |
| `PWM_BITS` / `PWM_FREQUENCY_HZ` | `8` / `1000` | PWM resolution (duty 0–255) and an informational frequency |
| `FADE_RATE_PCT_PER_S` | `50.0` | Soft-fade speed: 0 → 100 % in 2 s |
| `MQTT_TOPIC` | `smartlighting/room1/light/set` | Topic used in the simulated command messages |
| `SUNRISE_HOUR` / `SUNSET_HOUR` | `6` / `18` | Daylight curve limits |
| `AMBIENT_LOW_MAX` / `AMBIENT_HIGH_MIN` | `0.25` / `0.60` | Daylight-index thresholds for Low / High |
| `OCCUPANCY_LEAVE_PROB` | `0.05` | Per-step chance of leaving (average stay about 100 minutes) |

### Command-line options

| Command | Option | Why |
|---|---|---|
| `python run_all.py` | `--test` | Run the pytest suite after the pipeline |
| | `--live` | Slow the inference stage down to feel like a live feed |
| `python src/inference.py` | `--steps N`, `--delay S` | Number of readings and seconds between them |
| `python src/actuator.py` | `--seed N` | Simulate a different day |

### Dashboard sidebar

Ambient light, occupancy, hour of day, and the **simulated-day seed** used by the Virtual Bulb and Day Simulation tabs.

---

## 🗃️ Dataset

The project ships **one fully synthetic dataset** — `data/lighting_data.csv` (3,000 rows). **No real data is used or collected.**

| Column | Meaning |
|---|---|
| `hour` | Hour of day, 0–23 |
| `ambient` | Ambient light level: `Low`, `Medium` or `High` |
| `occupancy` | `0` = empty, `1` = occupied |
| `brightness` | Observed label — the control rule's output with 7 % noise applied |
| `ideal_brightness` | The clean control-rule output, kept so models can also be scored without noise |

**Class balance** (observed labels): OFF 1,402 · 20 % 597 · 50 % 528 · 90 % 297 · 80 % 176. The room is occupied in 50.4 % of the samples.

**How the readings are generated**

| Ambient level | Night (18–06) | Peak (10–16) | Other (07–09, 17) |
|---|---|---|---|
| Low | 70 % | 10 % | 20 % |
| Medium | 25 % | 30 % | 60 % |
| High | 5 % | 60 % | 20 % |

Occupancy probability is 0.85 from 08:00 to 18:59 and 0.20 otherwise. The 7 % label noise always moves a label to a **neighbouring** brightness level (for example 50 % → 20 % or 80 %). Rebuild the file — it comes out identical — with:

```bash
python src/sensor_simulator.py
```

The **30-day energy stream** is separate: it is generated on the fly by `simulate_days()` (daylight curve + clouds + Markov occupancy) and never used for training.

---

## 📈 Sample Output

### Model comparison (`outputs/model_comparison.csv`)

| Model | CV F1 | Test acc. | Clean-label acc. | Rule coverage (144 states) | Size |
|---|---|---|---|---|---|
| **Decision Tree** (deployed) | **0.930 ± 0.009** | 92.3 % | 100 % | **144 / 144** | **6.3 KB** |
| k-NN | 0.928 ± 0.009 | 92.3 % | 100 % | 99.3 % | 162 KB |
| Random Forest | 0.928 ± 0.009 | 92.2 % | 99.8 % | 95.8 % | 1,925 KB |

All three score about the same against the noisy labels (≈ 92 %, close to the **93 % ceiling**). The Decision Tree is the only model that is exactly right on every state, it is about **300× smaller** than the forest, and its rules are readable. Feature importance: **occupancy 0.473 · ambient level 0.433 · hour 0.094**.

### Energy (30 days, one 60 W bulb — `outputs/energy_report.txt`)

| Strategy | kWh / month | PKR / month |
|---|---|---|
| Always-on (100 %) | 43.20 | 1,080 |
| Occupancy-only (100 % when occupied) | 24.60 | 615 |
| Rule-based (reference) | 14.33 | 358 |
| **AI model** | **14.33** | **358** |

**Saving:** 41.75 % vs occupancy-only (PKR 257 / month) and 66.83 % vs always-on (PKR 722 / month). The AI matched the control rule on 100 % of the 8,640 steps and switched **0 of 4,920** occupied steps OFF.

### Actuator — one simulated day (`outputs/actuator_events.csv`)

27 MQTT-style commands (12 OFF → ON events) and **245.0 Wh** in total; the soft fade changes the energy by only **+0.002 %**. The first commands of the day:

| Time | From → To | Payload |
|---|---|---|
| Day 1 00:25 | OFF → 90 % | `{"state":"ON","brightness":90,"pwm":230,"fade_s":1.8}` |
| Day 1 00:50 | 90 % → OFF | `{"state":"OFF","brightness":0,"pwm":0,"fade_s":1.8}` |
| Day 1 07:20 | OFF → 50 % | `{"state":"ON","brightness":50,"pwm":128,"fade_s":1.0}` |

All of them are published to the topic `smartlighting/room1/light/set`.

### Figures (`outputs/`)

| | |
|---|---|
| ![One simulated day](outputs/decision_timeline.png) | ![Confusion matrix](outputs/confusion_matrix.png) |
| ![Actuator response](outputs/actuator_response.png) | ![Energy by hour](outputs/energy_by_hour.png) |

Also generated: `model_comparison.png`, `feature_importance.png`, `energy_comparison.png`, `saving_pie.png`, `brightness_distribution.png`, `ambient_vs_brightness.png`, `hourly_usage.png`, `occupancy_breakdown.png`, plus `decision_tree_rules.txt`, `simulation_log.csv` and `actuator_log.csv`.

---

## 🖼️ Screenshots

**Live Prediction** — change the sensors in the sidebar and the trained model picks the brightness instantly.

![Live Prediction tab](docs/screenshots/live-prediction.png)

**Virtual Bulb** — a full-day player with the bulb, sensor readings, PWM duty, power, running energy and a timeline.

![Virtual Bulb tab](docs/screenshots/virtual-bulb.png)

**Day Simulation** — one chronological day and its energy use.

![Day Simulation tab](docs/screenshots/day-simulation.png)

**Model Performance** — the three classifiers compared, with the confusion matrix and feature importance.

![Model Performance tab](docs/screenshots/model-performance.png)

---

## 📊 Testing & Validation

| Scenario | Expected behaviour |
|---|---|
| Empty room, any ambient light, any hour | Output is **OFF** (all empty states checked) |
| Occupied room, any state | Output is **never OFF** (all occupied states checked) |
| Every one of the 144 possible sensor states | Deployed model equals the control rule — **144 / 144** |
| Label noise | Exactly 210 of 3,000 labels change, and always to a neighbouring level |
| Same seed twice | Identical dataset and identical day simulation |
| Invalid input (`"Dark"`, occupancy 2, hour 24 or 5.5) | `ValueError` with a clear message |
| Missing, corrupt or version-mismatched model file | Retrained automatically; predictions keep working |
| Energy units | A 60 W bulb never exceeds 43.2 kWh per 30 days; an empty room uses 0 kWh |
| Fade physics | 0 → 90 % takes 1.8 s and averages exactly 27 W; fade energy matches the instant-switch model within 0.5 % |
| Redundant command | Ignored (no message sent) |
| PWM mapping | 20 % → 51, 50 % → 128, 80 % → 204, 90 % → 230; always within 0–255 |
| Dashboard | All five tabs render; 30 sensor combinations behave; the About tab's numbers are recomputed and matched |
| Repository layout | Every script runs directly from any directory; every command in this README points to a real file |

Run the offline suite (no internet or API key needed):

```bash
pip install -r requirements.txt
python -m pytest -q
```

**97 tests** run in roughly 30–45 seconds: `test_pipeline.py` (40) · `test_actuator.py` (35) · `test_layout.py` (12) · `test_app.py` (10).

---

## 🧱 System Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│               Streamlit dashboard  (dashboard/app.py)                 │
│  Live Prediction · Virtual Bulb · Day Simulation · Model Perf · About │
└───────────────┬───────────────────────────────────────┬──────────────┘
                │ sensors (ambient · occupancy · hour)  │ results
                ▼                                       ▲
        ┌───────────────┐   decision   ┌────────────────────────────┐
        │  Inference    │─────────────►│  Actuator  (src/actuator)  │
        │  (src/        │              │  MQTT-style command        │
        │   inference)  │              │  → 8-bit PWM → soft fade   │
        └──────┬────────┘              │  → virtual bulb + energy   │
               │ loads                 └─────────────┬──────────────┘
               ▼                                     │ power per step
   ┌───────────────────────┐                         ▼
   │ models/best_model.pkl │            ┌──────────────────────────┐
   │ models/model_meta.json│            │ Energy analysis          │
   └───────▲───────────────┘            │ always-on · occupancy-   │
           │ trains                     │ only · rule · AI         │
   ┌───────┴───────────────┐            └────────────▲─────────────┘
   │ Training pipeline     │                         │ 30-day stream
   │ 3 models · 5-fold CV  │            ┌────────────┴─────────────┐
   │ 144-state verification│◄───────────│ Sensor simulator         │
   └───────────────────────┘  dataset   │ training data + day sim  │
                                        └──────────────────────────┘
```

---

## 🚀 How to Run

**Requirements:** Python 3.10+ (3.12 works well). No API key, no hardware and no broker are needed.

### 1️⃣ Clone and install

Windows (PowerShell):
```powershell
git clone https://github.com/Hamza-Asif-ai/Smart-Lighting-System-With-AI-Ambient-Adaptation.git
cd Smart-Lighting-System-With-AI-Ambient-Adaptation
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS / Linux:
```bash
git clone https://github.com/Hamza-Asif-ai/Smart-Lighting-System-With-AI-Ambient-Adaptation.git
cd Smart-Lighting-System-With-AI-Ambient-Adaptation
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> If PowerShell blocks activation: `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, then activate again.

### 2️⃣ Run the whole pipeline

```bash
python run_all.py            # data -> train -> inference -> plots -> energy -> actuator
python run_all.py --test     # ...and run the test suite afterwards
python run_all.py --live     # slow the inference stage down to feel like a live feed
```

Every script in `src/` also runs on its own, either directly or as a module from the repository root:

```bash
python src/train_model.py
python -m src.actuator --seed 7      # simulate a different day
```

### 3️⃣ Use it from Python

```python
from src.inference import predict_action, simulate_day_decisions
from src.actuator import DimmableBulb, simulate_actuator
from src.energy_analysis import compute_energy

predict_action("Low", 1, 22)      # '90%'  (dark, occupied, 22:00)
predict_action("High", 0, 12)     # 'OFF'  (empty room)

bulb = DimmableBulb()
bulb.command("90%")               # sends an MQTT-style command
bulb.advance(1.8)                 # 27.0  -> average watts during the 1.8 s fade

# one simulated day through the AI and the actuator
log, events, summary = simulate_actuator(simulate_day_decisions(n_days=1))
summary["commands_sent"], round(summary["energy_wh"], 1)     # (27, 245.0)

# the 30-day energy comparison
results = compute_energy(simulate_day_decisions(n_days=30))
round(results["saving_vs_occupancy_pct"], 2)                  # 41.75
```

### 4️⃣ Launch the dashboard

```bash
streamlit run dashboard/app.py
```

### 5️⃣ Run the tests

```bash
python -m pytest -q
```

### 🖱️ Using the app

1. Open **Live Prediction** and set the **ambient light, occupancy and hour** in the sidebar — the model picks the brightness and compares it with the control rule and an occupancy-only switch.
2. Open **Virtual Bulb** to see the command, PWM value and fade; press **Play** to replay a whole simulated day, or drag the slider to any time.
3. Change the **simulated-day seed** in the sidebar to get a different day.
4. Open **Day Simulation** for that day's energy use and a batch table of random readings.
5. Open **Model Performance** for the model comparison, confusion matrix, feature importance and the learned rules.
6. Open **About** for the method, headline results and limitations — its numbers are recomputed live.

---

## ☁️ Deployment on Streamlit Cloud

The dashboard deploys as a single Streamlit Community Cloud app.

1. Push the repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → pick the repository and branch `main`.
3. Set **Main file path** to `dashboard/app.py`.
4. (Optional) Under **Advanced settings**, choose Python 3.12.
5. Click **Deploy**. Dependencies come from the root `requirements.txt`.

| Field | Value |
|---|---|
| Repository | `Hamza-Asif-ai/Smart-Lighting-System-With-AI-Ambient-Adaptation` |
| Branch | `main` |
| Main file path | `dashboard/app.py` |
| Secrets | none needed |

> **Notes:** If the platform installs a different scikit-learn version than the one that saved `models/best_model.pkl`, the app retrains the model automatically (about 3 seconds) and carries on. Nothing is stored between runs, so the free plan's temporary disk is not a problem. Apps that sit idle go to sleep and wake up on the next visit.

---

## 📁 Project Structure

```
Smart-Lighting-System-With-AI-Ambient-Adaptation/
├── README.md
├── requirements.txt
├── run_all.py                  ← one-command pipeline (--live, --test)
├── src/
│   ├── config.py               ← all constants and paths (single source of truth)
│   ├── features.py             ← feature / target encoding + input validation
│   ├── sensor_simulator.py     ← training-data generator + chronological day simulator
│   ├── train_model.py          ← CV, model selection, 144-state verification, tree rules
│   ├── inference.py            ← predict_action(), batch prediction, self-healing model load
│   ├── actuator.py             ← MQTT-style commands, PWM, soft fade, virtual-bulb HTML
│   ├── energy_analysis.py      ← physically consistent energy / cost model
│   └── visualize.py            ← exploratory and decision plots
├── dashboard/
│   └── app.py                  ← Streamlit dashboard (5 tabs incl. Virtual Bulb)
├── tests/                      ← 97 pytest checks (pipeline, actuator, dashboard, layout)
├── data/lighting_data.csv      ← 3,000 synthetic readings
├── models/                     ← best_model.pkl + model_meta.json
├── outputs/                    ← figures, CSVs, energy report, learned rules
└── docs/screenshots/           ← dashboard screenshots used in this README
```

---

## 📐 Calibration & Tuning

- **Use your own electricity price** — set `PRICE_PER_KWH_PKR` in `src/config.py` to the rate on your bill, then run `python src/energy_analysis.py`.
- **Different bulb** — change `BULB_FULL_WATT` and `WATT_MAP` to match your fixture's wattage.
- **Slower or faster fade** — set `FADE_RATE_PCT_PER_S` (lower = gentler fade). Energy accounting stays exact.
- **Different PWM resolution** — change `PWM_BITS` (for example 10 for duty values 0–1023).
- **Harder or easier data** — change `NOISE_RATIO` or `N_SAMPLES`, then run `python run_all.py` to retrain and regenerate every figure.
- **Different weather** — adjust `AMBIENT_LOW_MAX`, `AMBIENT_HIGH_MIN` or the cloud model in `simulate_days()`.
- **Longer or shorter stays** — change `OCCUPANCY_LEAVE_PROB` (a lower value means people stay longer).
- **Different MQTT topic** — set `MQTT_TOPIC`.
- **Tighter model selection** — lower `SELECTION_TOLERANCE` to prefer the top CV score over the smallest model.

---

## 🚧 Known Limitations

- **Synthetic data.** The labels come from a hand-written rule, so the model matching that rule shows a correct ML workflow, **not** real-world performance. The same pipeline can be retrained on real sensor logs.
- **Energy figures are estimates.** They are for **one simulated bulb** and depend on an assumed linear power curve and an **assumed tariff of PKR 25/kWh**. Real savings need real usage data; multiply by the number of fixtures for a building.
- **Simulated hardware.** PWM resolution, the 50 %/s fade and the MQTT messages are modelling assumptions. No broker is contacted, and inrush current, heat and non-linear perceived brightness are not modelled.
- **Idealised sensors.** There is no sensor drift, noise on the readings, hardware failure or per-person comfort preference.
- **No vacancy delay or smoothing.** A real fixture would wait a few minutes before switching OFF and avoid reacting to every passing cloud.
- **One room, one bulb.** There is no multi-zone control.
- **Free-tier hosting.** The Streamlit Cloud app sleeps when idle and takes a moment to wake up.

---

## 🩺 Troubleshooting

| Problem | Solution |
|---|---|
| `python` not recognised (Windows) | Reinstall Python with **"Add python.exe to PATH"** ticked, or use `py` |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, then activate again |
| `ModuleNotFoundError` | Activate the venv (the prompt shows `(venv)`) and run `pip install -r requirements.txt` |
| `No module named 'src'` | Run from the repository root, or use `python run_all.py` / `python -m src.<module>` |
| `streamlit run` says the file does not exist | The dashboard is in a sub-folder: `streamlit run dashboard/app.py` |
| Streamlit Cloud: "file does not exist" | Set **Main file path** to `dashboard/app.py` in the app settings |
| Message: "Model artefacts missing or incompatible - retraining..." | Normal after a library upgrade — the model is rebuilt in a few seconds |
| First start is slow | Matplotlib builds its font cache once; later starts are fast |
| Port 8501 already in use | `streamlit run dashboard/app.py --server.port 8502` |
| Virtual Bulb area is blank | Make sure the browser allows embedded content and JavaScript, then refresh |
| `UnicodeEncodeError` in a Windows console | Set `PYTHONIOENCODING=utf-8` (the pipeline already does this for its own stages) |
| App says "gone to sleep" | The free plan sleeps when idle — press the wake-up button and wait a moment |

---

## 🌍 Real-World Applications

- **Smart buildings and offices** — dim lights when daylight is enough, switch them OFF in empty rooms
- **Schools and campuses** — classrooms and corridors with large windows and uneven occupancy
- **Street, car-park and corridor lighting** — occupancy plus daylight sensing, with soft fades to avoid sudden jumps
- **Energy audits** — estimate savings before spending money on sensors
- **Teaching AIoT** — a complete, hardware-free example of sensing, edge ML, messaging and actuation
- **Edge-ML reference** — a 6.3 KB, fully explainable tree that could be exported to C for a microcontroller (for example an ESP32 with an LDR and a PIR sensor)

---

## 👥 Team

An **AIoT course project**, Dawood University of Engineering and Technology (DUET), Karachi.

| Name | Roll No. |
|---|---|
| Muhammad Unais | 23-AI-65 |
| Farman Afzal | 23-AI-73 |
| Abdul Ahad | 23-AI-83 |
| **Hamza Asif** (repository owner) | 23-AI-93 |

[![GitHub](https://img.shields.io/badge/GitHub-Hamza--Asif--ai-black?style=flat-square&logo=github)](https://github.com/Hamza-Asif-ai)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Hamza%20Asif-blue?style=flat-square&logo=linkedin)](https://linkedin.com/in/hamzaasif-ai)

---

*Built as an AIoT course project — simulation only, no hardware required.*
