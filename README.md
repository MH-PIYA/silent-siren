# Silent Siren

**Real-time browser acoustic intelligence that turns urgent sounds into visual, spoken, and haptic alerts.** Powered by Google's **YAMNet** neural network (`TensorFlow.js`) across **521 AudioSet classes**—running 100% client-side with zero servers and complete audio privacy.

**[Open Live Demo](https://mh-piya.github.io/silent-siren/)**

> **Note:** Built as an assistive and signal-processing showcase—always keep certified smoke alarms and safety equipment in place.

---

## Key Features

* **521-Class Deep Learning Inference:** Classifies live microphone audio, uploaded `.wav`/`.mp3` files, or bundled benchmark clips every `500 ms` using MobileNet-v1 YAMNet.
* **Noise-Resilient Filtering:** Uses a 3-frame exponential moving average (EMA) with onset/offset hysteresis to prevent false alarms, plus spectral background subtraction to detect fainter sounds behind steady noise.
* **Few-Shot Personal Sound Trainer:** Learns custom local sounds (buzzers, kettles, ringtones) from a single 2-second recording via cosine similarity on YAMNet's `1024-D` embeddings.
* **Acoustic Safety Dosimeter:** Tracks estimated `dBA` levels, 60-second noise floor, and cumulative exposure against **WHO-ITU** and **OSHA** limits.
* **Multi-Sensory Accessibility:** Combines high-contrast visual banners, Web Speech / screen-reader announcements, distinct vibration signatures, and JSON/CSV incident exports.

## Architecture & Pipeline

1. **Capture & Resampling:** Captures `16 kHz` mono audio via `AudioWorklet` (with anti-aliased polyphase resampling for `48 kHz` devices).
2. **Neural & Spectral Analysis (`dsp.js`):** Extracts log-mel spectrograms (`64` bands, `125–7500 Hz`) for YAMNet inference alongside a real-time FFT waterfall and spectrum analyzer.
3. **Alert Engine (`app.js`):** Matches smoothed class probabilities against customizable watchlists (*Emergency*, *Home*, *Urban*, or *All 521 Classes*).

## Benchmark Clips (`samples/`)

Includes six synthetic `16 kHz` test clips modeled on **UrbanSound8K** and **ESC-50** categories (`ambulance_siren`, `smoke_alarm`, `glass_shatter`, `dense_traffic_horns`, `dog_bark`, and `monsoon_thunder`) so visitors can test real inference in one click without a microphone.

## Run Locally

Serve the folder over `localhost` (required by browsers for microphone and `fetch` APIs):

```bash
python -m http.server 8000
