# Silent Siren

**Silent Siren turns urgent sounds into things you can see, hear and feel.** It listens for sirens, smoke alarms, breaking glass, doorbells and anything else in a 521-class vocabulary, then raises a full-width visual alert, a spoken alert and a vibration that identifies the sound. It is built for deaf, hard-of-hearing, blind and deafblind people, and for anyone wearing headphones.

Google's YAMNet neural network runs entirely in the browser through TensorFlow.js. There is no server, no account and no build step, and audio never leaves the device.

**[Open the live demo](../../deployments)** (hosted on GitHub Pages)

> **Not a safety device.** Silent Siren can miss sounds or mislabel them. Keep certified smoke alarms and alerting equipment in place.

## What it does

| Area | Features |
| --- | --- |
| Classification | Real YAMNet inference every 500 ms, a settled live top five that becomes a final result when the sound ends, all 521 AudioSet classes searchable and watchable |
| Fainter sounds | A second listening pass with steady background noise removed, for example birds behind a fountain |
| Alerts | Three watchlist presets, adjustable threshold, visual banner, spoken alerts, a different vibration for each sound, screen-reader and braille output |
| Direction of change | Says, shows and vibrates when a sound is getting louder or quieter |
| Personal sounds | Learn your own buzzer or ringtone from one 2-second recording, using 1024-D embeddings |
| Noise exposure | A-weighted level, 60 s noise floor and average, peak, WHO and OSHA limits, accumulated dose |
| Visuals | Scrolling log-frequency spectrogram, spectrum bars with peak hold |
| Inputs | Microphone, six bundled benchmark clips, drag-and-drop audio files, nine Web Audio test sounds |
| Records | Filterable incident log with JSON export, CSV export and a printable report |

## Run it locally

Browsers only allow microphone access and file loading on `https` or `localhost`, so serve the folder:

```bash
python -m http.server 8000
```

Then open `http://localhost:8000`. To try it without a microphone, choose **Benchmark clips**, pick a clip and press **Play**.

The first visit downloads TensorFlow.js and the YAMNet weights. The weights are then kept in IndexedDB, which cut model loading from about 29 s to 3.5 s in testing. The class map is bundled. TensorFlow.js and the web font still come from a CDN, so a fully offline start depends on the browser cache.

## How it works

```mermaid
flowchart LR
  A[Microphone, clip or test lab] --> B[AudioContext at 16 kHz]
  B --> C[AnalyserNode] --> D[Spectrogram and spectrum]
  B --> E[AudioWorklet ring buffer]
  E --> F[A-weighted dosimeter]
  E -->|15,600 samples every 500 ms| G[YAMNet]
  E --> N[Background filter] -->|cleaned window| G
  G -->|521 scores| H[EMA and hysteresis]
  G -->|cleaned scores| O[Fainter sounds]
  G -->|1024-D embedding| I[Cosine matcher]
  H --> J[Alerts and incident log]
  I --> J
  F -->|loudness trend| J
  J --> K[Banner]
  J --> L[Voice or screen reader]
  J --> M[Vibration signature]
```

### 1. Capture and resampling

The app asks for a 16 kHz `AudioContext`, YAMNet's native rate. Firefox will not connect a 48 kHz microphone to a 16 kHz context, so there the app captures at the device rate and uses its own polyphase windowed-sinc resampler with anti-aliasing. Echo cancellation, noise suppression and automatic gain are switched off, because they are designed to remove exactly the sounds this app needs.

Inference is clocked by counting audio samples, not by `setInterval`, so its timing does not depend on timers that browsers slow down in background tabs. If a device cannot keep up, hops are skipped instead of queued.

### 2. YAMNet

YAMNet is a MobileNet v1 network [4] trained on AudioSet [1]. For each 0.975 s window it:

1. computes a log-mel spectrogram with 64 bands from 125 to 7,500 Hz
2. passes the 96 × 64 patch through depthwise-separable convolutions
3. averages the final feature map into a **1024-dimensional embedding**
4. applies 521 independent sigmoid outputs, so several sounds can be present at once

The network has 3.7 million weights. Google reports a balanced mAP of 0.306 and a d-prime of 2.318 on the AudioSet evaluation set [5]. Scores are not calibrated between classes, so 40% can be strong evidence for one class and weak evidence for another.

After loading, a self-test runs a 1 kHz tone through the model. If a GPU returns invalid numbers, the app switches to the CPU backend.

### 3. Smoothing and hysteresis

Raw scores flicker, so each alert is decided by a small state machine:

```
s[t] = s[t-1] + 0.5 * (x[t] - s[t-1])        3-frame EMA, alpha = 2 / (3 + 1)
onset:   s >= threshold        for 2 consecutive frames
offset:  s <  0.6 * threshold  for 4 consecutive frames (2 s)
```

The average starts at zero, so a single frame with a perfect score of 1.0 reaches 0.5 and falls to 0.25 on the next frame. With any threshold above 25% (the default is 30%), **one isolated frame can never raise an alert.** The gap between the two thresholds stops alerts flickering on and off, and repeats within five seconds join the same incident, so a pulsing alarm is logged once.

The **Hearing now** list is steadier than the alerts. It ranks a slower average (alpha 0.25, about three seconds), and a class must lead by 5 points before it takes another's place. When a clip or test sound ends, the list is replaced by the five highest averages over the whole sound and stays on screen. Alerts never wait for this list.

**Confidence stability** is `1 - standard deviation / mean` over the last six frames of a class.

### 4. Few-shot personal sounds

A 2-second recording is cut into overlapping windows, silent windows are dropped, and each remaining window's embedding is stored as a template. Live audio is scored by its highest cosine similarity to any template. The audio itself is discarded; only the embeddings are saved, in the browser.

The default match threshold of 0.75 came from enrolling two seconds of each bundled clip and comparing it with every clip:

| Comparison | Cosine similarity |
| --- | --- |
| Same sound, median per clip | 0.88 to 0.95 |
| Different sounds, highest value seen | 0.64 |

Real rooms are harder than this. If a sound is missed, add another take or lower its match level.

### 5. Noise dosimetry

Levels are A-weighted (IEC 61672 curve) in the frequency domain over 128 ms blocks. The estimate is `dBA = dBFS(A) + calibration`.

| Status | 3 s average | Basis |
| --- | --- | --- |
| Safe | below 80 dBA | WHO-ITU H.870 adult reference: 80 dBA for 40 h a week [6] |
| Elevated | 80 to 85 dBA | Above the WHO reference |
| Hazardous | 85 dBA and up | OSHA action level, 8 h average [7] |

OSHA time limits use a 90 dBA criterion and a 5 dB exchange rate: `8 / 2^((L - 90) / 5)` hours. The WHO weekly allowance uses equal energy, which is a 3 dB exchange rate: `40 / 2^((L - 80) / 3)` hours. Only microphone time adds to the dose.

**Browsers do not report microphone sensitivity, so absolute levels are estimates.** The default assumes 0 dBFS equals 110 dB. To calibrate, play steady noise, read a sound level meter beside the microphone, and move the calibration slider until the two agree.

### 6. Alerts for blind and deafblind users

| Person | How alerts arrive |
| --- | --- |
| Deaf, sighted | Full-width flashing banner, plus vibration |
| Blind, hearing | Spoken alerts (**Speak alerts**, the first button on the page) or their own screen reader |
| Deafblind | A vibration that identifies the sound, or the alert text on a braille display through their screen reader |

When **Speak alerts** is on, the app speaks. When it is off, the same words go to the screen reader. They are never sent to both, so two voices do not talk over an emergency. If the browser cannot speak, the text goes to the screen reader anyway.

**Vibration signatures.** Urgent sounds start with a very long buzz, followed by the sound's own pattern. The **Learn the vibrations** panel plays each one.

| Urgent | Pattern | Notice | Pattern |
| --- | --- | --- | --- |
| Fire or smoke alarm | long long long | Doorbell | long short |
| Siren | short long short long | Knock | short short short |
| Ambulance | short long | Dog bark | short short |
| Glass shatter | short short short short | Telephone | short short long long |
| Screaming | long short short | Microwave | long long short |
| Explosion | long | Kettle | short long long |
| Baby cry | short short long | Thunder | long short short long |
| Car horn | long long | Rain | short long short |
| Train | long long short long | Personal sounds | the next unused pattern, kept for good |

**Getting louder or quieter.** The app compares the loudest moment of the last three seconds with that of the three seconds before. A change of 3 dB or more is reported in the banner, by voice, and as pulses that grow or shrink. Comparing peaks means the gaps in a pulsing alarm are not mistaken for a change.

This is a hint that something is approaching or moving away, not a distance. One microphone cannot tell a quiet sound nearby from a loud one far away, and it cannot tell direction.

### 7. Fainter sounds behind steady noise

YAMNet scores the whole mixture, so a loud fountain can hide the birds beside it. The app therefore listens twice:

1. `BackgroundFilter` keeps ten seconds of short-time spectra. The median power at each frequency is taken as the background, because water is always there and a chirp is not.
2. Spectral subtraction turns down everything that does not rise clearly above that background.
3. YAMNet classifies the cleaned window as well. Classes that only appear there are listed under **Fainter sounds, less certain**.

Tested on real ESC-50 recordings [3] that were not used to choose the settings (10 bird recordings, each mixed with two rain recordings, with an alert set on the bird classes):

| Rain compared with the birds | Bird alerts before | Bird alerts now |
| --- | --- | --- |
| Equally loud | 10 of 20 | 19 of 20 |
| 6 dB louder | 5 of 20 | 13 of 20 |

Loudness here is the level of the loudest quarter of each recording. The recordings are not included in this project.

The second pass also makes mistakes. On one recording from each of the 50 ESC-50 categories, it listed a wrong fainter sound for 5, such as birds in a train recording. So there are two safeguards:

- **It never raises an urgent alert.** In testing it recovered almost no hidden sirens, but turned plain wind into a false siren and a false explosion. Urgent alerts use only the untouched sound.
- Other alerts need 10 points more confidence when the sound was only heard in the cleaned window.

## Benchmark clips

The six files in `samples/` are **synthetic**. They were generated with NumPy to imitate categories from UrbanSound8K [2] and ESC-50 [3], and contain no audio from either dataset. The names show which dataset's category each clip is modelled on.

Results below are from YAMNet in the browser at the live 500 ms hop and the default 30% threshold:

| Clip | Contents | Strongest relevant classes (clip average) | First alert |
| --- | --- | --- | --- |
| `ambulance_siren_urbansound.wav` | Wail and yelp siren with Doppler pass-by, street ambience | Siren 0.71, Police car (siren) 0.65 | 1.5 s |
| `smoke_alarm_esc50.wav` | 3.2 kHz temporal-3 pulses in a small room | Alarm 0.67, Smoke detector 0.65 | 1.5 s |
| `glass_shatter_esc50.wav` | Broadband crash, damped shards, room echo | Glass 0.91, Shatter 0.81 | 1.5 s |
| `dense_traffic_horns_urbansound.wav` | Car, van and bus horns over diesel rumble | Vehicle horn 0.61 | 2.0 s |
| `dog_bark_urbansound.wav` | Formant-filtered harmonic bark bursts | Dog 0.83, Bark 0.67 | 1.5 s |
| `monsoon_thunder_esc50.wav` | Sub-bass thunder rolls over pink-noise rain | Rain 0.81, Thunderstorm 0.72 | 2.0 s |

Read these as a check that the pipeline works, not as accuracy figures. The dog, glass and thunder clips were tuned until YAMNet recognised them, so they say nothing about performance on real recordings. For published accuracy, see the AudioSet results above.

## Known limits

- **Steady noises sound alike.** YAMNet scores pink noise as Waterfall at about 0.8, because the two are nearly the same sound. The app shows "Waterfall or steady noise" instead of claiming to know. If you also watch Water, Stream, Noise, Static, Pink noise or White noise, they are folded into that one alert, though the log still records each one.
- **Loud noise can still hide a sound.** In a test with rain 6 dB louder, crying babies, barking dogs and breaking glass were not recovered, and most sirens were missed. Place the device near the sounds that matter and away from fans, taps and fountains.
- **Fainter sounds need three seconds to start**, work on live sound and playback but not in **Scan whole clip**, and switch off on devices too slow to listen twice.
- **Very short sounds can be missed.** The rule that blocks one-frame false alarms also needs about a second of evidence. One quick smash may not be enough; a lower threshold helps.
- **AudioSet has no kettle class.** The Kettle alert watches for steam, boiling and steam whistles. Recording your own kettle is more reliable.
- **The model hears up to 7.5 kHz.** Higher-pitched sounds are invisible to it.
- **Vibration depends on the browser.** It works in Chrome on Android. Browsers on iPhone and iPad do not offer web vibration, so use spoken alerts or a braille display there.
- **Louder and quieter lag behind.** The trend needs six seconds of a sound before its first report, and then reacts about three seconds late.
- **Personal sounds need quiet voices.** Spoken alerts wait until a recording has finished, but a screen reader's own speech can still be recorded.
- **Phones may suspend audio** when the screen locks. The app requests a wake lock while the microphone is on.

## Accessibility

- Alerts combine colour, pattern, icon and large text, so none depends on colour alone.
- The alert pattern alternates once per second, below the WCAG 2.3.1 limit of three flashes, and holds still when reduced motion is requested.
- Every control works from the keyboard. Escape dismisses an alert, and **Repeat last alert** gives it again by voice and vibration.
- Fast-changing numbers are kept out of screen-reader live regions, so only real alerts interrupt.
- The spectrogram palette rises steadily in lightness, so it reads correctly with colour vision deficiency.

## Project structure

```
index.html              Page structure
style.css               Theme, responsive layout, print report
dsp.js                  FFT, resampler, YAMNet loader, background filter, hysteresis, loudness trend, embeddings, dosimeter, synthesizers
app.js                  Canvases, clip player, class directory, visual, voice and touch alerts, incident log, exports
yamnet_class_map.json   All 521 AudioSet classes: index, machine ID and display name
samples/                Six 16 kHz mono benchmark clips
```

`dsp.js` contains no interface code and exposes everything on `window.SilentSiren`, so it can be reused:

```js
const { YamnetClassifier, loadClassMap, topK } = window.SilentSiren;
const [classes, yamnet] = await Promise.all([loadClassMap(), new YamnetClassifier().load()]);
const { scores, embedding } = await yamnet.classify(samples);   // Float32Array of 15,600 samples at 16 kHz
console.log(topK(scores, 5).map(({ index, score }) => [classes[index].name, score]));
```

## References

1. J. F. Gemmeke, D. P. W. Ellis, D. Freedman, A. Jansen, W. Lawrence, R. C. Moore, M. Plakal and M. Ritter, "Audio Set: An ontology and human-labeled dataset for audio events," *ICASSP*, 2017. [doi:10.1109/ICASSP.2017.7952261](https://doi.org/10.1109/ICASSP.2017.7952261)
2. J. Salamon, C. Jacoby and J. P. Bello, "A Dataset and Taxonomy for Urban Sound Research," *ACM Multimedia*, 2014. [doi:10.1145/2647868.2655045](https://doi.org/10.1145/2647868.2655045)
3. K. J. Piczak, "ESC: Dataset for Environmental Sound Classification," *ACM Multimedia*, 2015. [doi:10.1145/2733373.2806390](https://doi.org/10.1145/2733373.2806390)
4. A. G. Howard et al., "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications," 2017. [arXiv:1704.04861](https://arxiv.org/abs/1704.04861)
5. M. Plakal and D. Ellis, "YAMNet," TensorFlow Model Garden. [Source and class map](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet)
6. World Health Organization and ITU, "Safe listening devices and systems: a WHO-ITU standard," 2019 (Recommendation ITU-T H.870). [WHO publication](https://www.who.int/publications/i/item/9789241515276)
7. U.S. Occupational Safety and Health Administration, "Occupational noise exposure," 29 CFR 1910.95. [Standard](https://www.osha.gov/laws-regs/regulations/standardnumber/1910/1910.95)
