/* Silent Siren: dashboard. All signal processing and inference is in dsp.js. */
(function () {
  'use strict';

  const S = window.SilentSiren;
  const $ = (id) => document.getElementById(id);
  const pct = (v) => `${Math.round(v * 100)}%`;

  /** Create an element. Text is always set as text, never parsed as HTML. */
  function el(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (k === 'class') node.className = v;
      else if (k === 'data') Object.assign(node.dataset, v);
      else if (k.startsWith('aria-') || k === 'role' || k === 'scope' || k === 'colspan') node.setAttribute(k, v);
      else node[k] = v;
    }
    node.append(...children);
    return node;
  }

  const store = {
    get(key, fallback) {
      try { return JSON.parse(localStorage.getItem(`silent-siren.${key}`)) ?? fallback; } catch (_) { return fallback; }
    },
    set(key, value) {
      try { localStorage.setItem(`silent-siren.${key}`, JSON.stringify(value)); } catch (_) { /* storage is full or blocked */ }
    }
  };

  /* -------------------------------------------------- static content */

  // Each alert groups the AudioSet classes that describe the same event.
  // `touch` is its vibration signature: S is a short tap, L a long one. No two are the same.
  const PRESETS = [
    { id: 'emergency', name: 'Emergency & Safety', items: [
      { name: 'Siren', badge: '🚨', severity: 'urgent', touch: 'SLSL', classes: ['Siren', 'Civil defense siren', 'Emergency vehicle', 'Police car (siren)', 'Fire engine, fire truck (siren)'] },
      { name: 'Ambulance', badge: '🚑', severity: 'urgent', touch: 'SL', classes: ['Ambulance (siren)'] },
      { name: 'Fire or smoke alarm', badge: '🔥', severity: 'urgent', touch: 'LLL', classes: ['Fire alarm', 'Smoke detector, smoke alarm'] },
      { name: 'Screaming', badge: '😱', severity: 'urgent', touch: 'LSS', classes: ['Screaming'] },
      { name: 'Glass shatter', badge: '💥', severity: 'urgent', touch: 'SSSS', classes: ['Shatter', 'Breaking', 'Smash, crash'] },
      { name: 'Explosion', badge: '🧨', severity: 'urgent', touch: 'L', classes: ['Explosion', 'Boom', 'Gunshot, gunfire'] }
    ] },
    { id: 'home', name: 'Home & Deaf Accessibility', items: [
      { name: 'Doorbell', badge: '🔔', severity: 'notice', touch: 'LS', classes: ['Doorbell', 'Ding-dong'] },
      { name: 'Knock', badge: '🚪', severity: 'notice', touch: 'SSS', classes: ['Knock'] },
      { name: 'Baby cry', badge: '👶', severity: 'urgent', touch: 'SSL', classes: ['Baby cry, infant cry'] },
      { name: 'Dog bark', badge: '🐕', severity: 'notice', touch: 'SS', classes: ['Bark', 'Dog', 'Bow-wow'] },
      { name: 'Microwave', badge: '🍲', severity: 'notice', touch: 'LLS', classes: ['Microwave oven'] },
      // AudioSet has no kettle class, so this watches for what a kettle does.
      { name: 'Kettle', badge: '☕', severity: 'notice', touch: 'SLL', classes: ['Steam whistle', 'Boiling', 'Steam'] },
      { name: 'Telephone', badge: '📞', severity: 'notice', touch: 'SSLL', classes: ['Telephone', 'Telephone bell ringing', 'Ringtone'] }
    ] },
    { id: 'urban', name: 'Urban & Weather', items: [
      { name: 'Car horn', badge: '🚗', severity: 'urgent', touch: 'LL', classes: ['Vehicle horn, car horn, honking', 'Toot', 'Air horn, truck horn'] },
      { name: 'Train', badge: '🚆', severity: 'urgent', touch: 'LLSL', classes: ['Train', 'Train whistle', 'Train horn', 'Rail transport'] },
      { name: 'Thunder', badge: '⛈️', severity: 'notice', touch: 'LSSL', classes: ['Thunder', 'Thunderstorm'] },
      { name: 'Rain', badge: '🌧️', severity: 'notice', touch: 'SLS', classes: ['Rain', 'Raindrop', 'Rain on surface'] }
    ] }
  ];

  const BENCHMARKS = [
    { file: 'ambulance_siren_urbansound.wav', name: 'Ambulance siren passing in traffic', set: 'UrbanSound8K style' },
    { file: 'smoke_alarm_esc50.wav', name: 'Smoke alarm, temporal-3 pattern', set: 'ESC-50 style' },
    { file: 'glass_shatter_esc50.wav', name: 'Glass shattering', set: 'ESC-50 style' },
    { file: 'dense_traffic_horns_urbansound.wav', name: 'Dense traffic with horns', set: 'UrbanSound8K style' },
    { file: 'dog_bark_urbansound.wav', name: 'Dog barking', set: 'UrbanSound8K style' },
    { file: 'monsoon_thunder_esc50.wav', name: 'Monsoon rain and thunder', set: 'ESC-50 style' }
  ];

  // The model cannot tell these apart, so the display says so.
  const DISPLAY_NAMES = { Waterfall: 'Waterfall or steady noise' };
  // Other names the model gives to that same sound. They are dropped while a Waterfall alert is active.
  const SAME_AS_WATERFALL = ['Water', 'Stream', 'Pink noise', 'White noise', 'Noise', 'Static'];
  // Too vague, or a side effect of the filter, to be worth listing as a fainter sound.
  const VAGUE_CLASSES = ['Animal', 'Domestic animals, pets', 'Wild animals', 'Livestock, farm animals, working animals',
    'Silence', 'Noise', 'Environmental noise', 'Static', 'White noise', 'Pink noise', 'Mains hum', 'Hum', 'Sound effect', 'Vehicle',
    'Inside, small room', 'Inside, large room or hall', 'Inside, public space', 'Outside, urban or manmade', 'Outside, rural or natural'];
  const FAINT_MARGIN = 0.1;          // extra score a sound needs when it was only heard with the background removed

  const BADGES = ['🔔', '🚪', '☕', '📱', '⏰', '🧺', '👶', '🐾', '🚗', '⚠️'];

  /* ----------------------------------------------------------- state */

  const engine = new S.AudioEngine();
  const model = new S.YamnetClassifier();
  const smoother = new S.TemporalSmoother();
  const ranking = new S.SettledRanking();
  const faintHeard = new Map();      // every fainter sound found since the source started
  const background = new S.BackgroundFilter();
  let faint = new S.FaintSounds();
  const dosimeter = new S.NoiseDosimeter(S.SAMPLE_RATE, store.get('calibration', 110));
  const bank = new S.PersonalSoundBank();

  let classes = [];
  let classIndex = new Map();
  let watchItems = [];               // built-in and custom alerts that are on screen
  let personalDetectors = new Map(); // sound id -> watch item
  let incidents = store.get('incidents', []).map((i) => ({ ...i, open: false }));
  let threshold = store.get('threshold', 0.3);
  let preset = store.get('preset', 'emergency');
  let customWatch = store.get('customWatch', []);   // class indices
  let mutedItems = new Set(store.get('muted', []));
  let session = 0;                   // increments whenever the source changes
  let busy = false;
  let lastMs = null;
  let clipLabel = '';
  const MAX_MS_FOR_SECOND_PASS = 180;   // both passes must fit in one 500 ms hop

  /* ----------------------------------------------------------- model */

  async function loadModel() {
    $('modelRetry').hidden = true;
    try {
      await model.load((message, fraction) => {
        $('modelStatus').textContent = fraction === null ? `${message}…` : `${message}, ${pct(fraction)}`;
        $('modelProgress').hidden = fraction === null;
        $('modelProgress').firstElementChild.style.width = pct(fraction || 0);
      });
      updateModelStatus();
      say('Classifier ready.');
    } catch (e) {
      console.error(e);
      $('modelStatus').textContent = `Classifier unavailable. ${e.message}`;
      say(`Classifier unavailable. ${e.message}`);
      $('modelRetry').hidden = false;
    }
    $('modelProgress').hidden = true;
    updateClipButtons();
    updateIdleBanner();
  }

  function updateModelStatus() {
    const speed = lastMs === null ? '' : `, ${Math.round(lastMs)} ms per frame`;
    $('modelStatus').textContent = `YAMNet ready on ${model.backend === 'cpu' ? 'CPU' : model.backend === 'webgl' ? 'GPU' : model.backend}${speed}`;
  }

  /* ------------------------------------------------------ inference */

  engine.addEventListener('block', (e) => dosimeter.push(e.detail.samples, engine.kind === 'mic'));

  engine.addEventListener('window', async (e) => {
    const cleaned = background.push(e.detail.samples);   // every hop, so the background estimate has no gaps
    // Skip a hop rather than queueing when the device cannot keep up.
    if (!model.ready || busy) return;
    const current = session;
    busy = true;
    try {
      const result = await model.classify(e.detail.samples);
      if (current !== session) return;            // the source changed meanwhile
      lastMs = lastMs === null ? result.ms : lastMs * 0.8 + result.ms * 0.2;
      updateModelStatus();
      const slow = lastMs > MAX_MS_FOR_SECOND_PASS;
      const second = cleaned && !slow ? (await model.classify(cleaned)).scores : null;
      if (current !== session) return;
      handleFrame(result, e.detail.level, second);
      const found = faint.update(result.scores, second);
      for (const f of found) if (f.score > (faintHeard.get(f.index)?.score ?? 0)) faintHeard.set(f.index, f);
      renderFaint(found, slow ? 'slow' : cleaned ? 'on' : 'learning');
    } catch (err) {
      console.error('Inference failed:', err);
    } finally { busy = false; }
  });

  function handleFrame({ scores, embedding }, level, cleaned) {
    const smooth = smoother.update(scores);
    renderTop5(ranking.update(scores), scores);
    renderClassScores(smooth);

    const changes = { started: [], ended: [] };
    // Our own spoken alerts reach the microphone, so they must not set off a watched speech class.
    const talking = engine.kind === 'mic' && isTalking();
    for (const item of watchItems) {
      if (mutedItems.has(item.key) || (talking && item.indices.some((i) => i <= LAST_SPEECH_CLASS))) continue;
      let score = Math.max(...item.indices.map((i) => scores[i]));
      // Filtering can turn wind into a false siren, so it may only raise alerts that are not urgent.
      if (cleaned && item.severity !== 'urgent') score = Math.max(score, ...item.indices.map((i) => cleaned[i] - FAINT_MARGIN));
      track(item, score, changes);
    }
    for (const { sound, similarity } of bank.match(embedding)) {
      // Near-silence has an embedding too, so it must not be allowed to match.
      track(personalDetectors.get(sound.id), level > -65 ? similarity : 0, changes);
    }
    renderWatchScores();
    renderPersonalScores();
    announce(changes);
    renderAlert();
  }

  /** Feed one score to an item's detector and keep its incident up to date. */
  function track(item, raw, changes) {
    const event = item.detector.update(raw);
    if (event === 'onset' && openIncident(item)) changes.started.push(item);
    if (item.incident && item.detector.active) {
      const inc = item.incident;
      item.trend = item.loudness.push(dosimeter.leq(1));
      inc.frames++;
      inc.sum += item.detector.value;
      inc.peak = Math.max(inc.peak, item.detector.value);
      inc.average = inc.sum / inc.frames;
      inc.stability = Math.max(inc.stability, item.detector.stability);
      const reading = engine.kind === 'mic' ? dosimeter.read() : null;   // a file has no real-world level
      if (reading) inc.dba = Math.max(inc.dba ?? -Infinity, reading.dba);
      inc.duration = (Date.now() - Date.parse(inc.start)) / 1000;
      scheduleLog();
    }
    if (event === 'offset') { closeIncident(item); changes.ended.push(item); }
  }

  engine.addEventListener('state', ({ detail }) => {
    session++;
    allItems().forEach((item) => { closeIncident(item); item.detector.reset(); });
    smoother.reset();
    background.reset();
    faint.reset();
    if (detail.kind) {
      ranking.reset();
      faintHeard.clear();
      renderFaint([], 'learning');
    } else renderFinal(detail.was);
    dosimeter.configure(engine.sampleRate);
    if (detail.kind) dosimeter.clearLevels();
    if (detail.kind === 'mic') requestWakeLock(); else releaseWakeLock();
    if (detail.kind === 'mic') say('Listening.'); else if (detail.was === 'mic') say('Stopped listening.');
    $('micToggle').textContent = detail.kind === 'mic' ? 'Stop listening' : 'Start listening';
    $('micToggle').dataset.on = detail.kind === 'mic';
    $('clipPlay').textContent = detail.kind === 'clip' ? 'Pause' : 'Play';
    document.querySelectorAll('#labGrid button').forEach((b) =>
      b.setAttribute('aria-pressed', detail.kind === 'lab' && b.dataset.id === playingLab));
    const digital = Boolean(detail.kind) && detail.kind !== 'mic';
    $('doseNote').hidden = !digital;
    $('doseUnit').textContent = digital ? 'dBA equivalent' : 'dBA, estimated';
    if (!detail.kind) { renderWatchScores(); renderPersonalScores(); }
    renderAlert();
  });
  engine.addEventListener('ended', ({ detail }) => { if (detail.kind === 'clip') { clipOffset = 0; updateScrub(); } });
  engine.addEventListener('miclost', () => showSourceError('The microphone was disconnected. Reconnect it and start listening again.'));

  /* --------------------------------------------------- top-5 display */

  const topRows = Array.from({ length: 5 }, () => {
    const row = {
      name: el('span', { class: 'name', textContent: '--' }), pct: el('span', { class: 'pct', textContent: '' }),
      bar: el('i'), tick: el('b', { hidden: true })
    };
    $('top5').append(el('li', {}, row.name, row.pct, el('div', { class: 'bar' }, row.bar, row.tick)));
    return row;
  });

  /** `list` is ranked by its settled score. `instant` holds the raw scores, or null for a finished sound. */
  function renderTop5(list, instant) {
    if (!list.length) {
      $('hearingTitle').textContent = 'Hearing now';
      topRows.forEach((r, i) => { r.name.textContent = i ? '--' : 'Nothing playing'; r.pct.textContent = ''; r.bar.style.width = '0'; r.tick.hidden = true; });
      setStability(null);
      return;
    }
    list.forEach(({ index, score }, i) => {
      const r = topRows[i];
      r.name.textContent = nameOf(index);
      r.name.title = r.name.textContent;
      r.pct.textContent = pct(score);
      r.bar.style.width = pct(score);
      r.tick.hidden = !instant;
      if (instant) r.tick.style.left = pct(instant[index]);
    });
    if (!instant) return;
    $('hearingTitle').textContent = 'Hearing now';
    setStability(smoother.history.length < 3 ? null : smoother.stability(list[0].index), list[0].score);
  }

  /** When a sound ends, leave its result on screen until something else plays. */
  function renderFinal(was) {
    // A clip or test sound is summed up as a whole. Hours of microphone audio have no useful average.
    const list = was === 'mic' ? ranking.current() : ranking.overall();
    renderTop5(list, null);
    renderFaint([...faintHeard.values()].sort((a, b) => b.score - a.score), list.length ? 'on' : 'idle');
    if (!list.length) return;
    $('hearingTitle').textContent = was === 'mic' ? 'Last heard' : `Result so far: ${clipLabel.replace('Test lab: ', '')}`;
  }

  // Stopping early leaves a result so far. Only a sound that played to its end gets a final one.
  engine.addEventListener('ended', () => {
    const [first] = ranking.overall();
    if (!first) return;
    $('hearingTitle').textContent = $('hearingTitle').textContent.replace('Result so far', 'Final result');
    say(`Final result: ${nameOf(first.index)}, ${pct(first.score)}.`);
  });

  const nameOf = (index) => {
    const name = classes[index] ? classes[index].name : `Class ${index}`;
    return DISPLAY_NAMES[name] || name;
  };

  /** Sounds that only appear once the steady background is removed. */
  function renderFaint(found, state) {
    const shown = [];
    for (const { index, score } of found) {
      const name = nameOf(index).split(',')[0];
      // "Bird" and "Bird vocalization" are one sound to the reader.
      if (shown.length < 3 && !shown.some((s) => s.name.split(' ')[0] === name.split(' ')[0])) shown.push({ name, score });
    }
    $('faint').replaceChildren(...shown.map((s) => el('li', { textContent: `${s.name}, ${pct(s.score)}` })));
    $('faintHint').hidden = shown.length > 0;
    $('faintHint').textContent = {
      idle: 'Quieter sounds hidden by steady noise, such as birds behind a fountain, appear here.',
      learning: 'Learning the background for three seconds.',
      slow: 'Off, because this device is too slow to listen twice.',
      on: 'None found behind the background.'
    }[state];
  }

  function setStability(value, score = 0) {
    const meter = $('stabilityMeter');
    const shown = value === null ? 0 : value;
    meter.firstElementChild.style.width = pct(shown);
    meter.setAttribute('aria-valuenow', Math.round(shown * 100));
    let word = 'Waiting';
    if (value !== null) word = score < 0.1 ? 'No clear sound' : value > 0.75 ? 'Steady' : value > 0.45 ? 'Settling' : 'Changing';
    $('stabilityText').textContent = value === null || score < 0.1 ? word : `${word}, ${pct(value)}`;
  }

  /* ------------------------------------------------------ watchlists */

  function makeItem(def, livery) {
    return {
      ...def, livery,
      indices: def.indices || def.classes.map((n) => classIndex.get(n)).filter((i) => i !== undefined),
      detector: new S.HysteresisDetector({ on: threshold }), loudness: new S.LoudnessTrend(),
      touch: def.touch || touchFor(def.key)
    };
  }

  function buildWatchlist() {
    watchItems.forEach(closeIncident);
    const active = PRESETS.filter((p) => p.id === preset || (p.id === 'emergency' && $('keepEmergency').checked));
    // The chosen preset is listed first.
    active.sort((a, b) => (b.id === preset) - (a.id === preset));
    watchItems = active.flatMap((p) => p.items.map((i) => makeItem({ ...i, key: `${p.id}:${i.name}` }, p.id)));
    for (const index of customWatch) {
      if (!classes[index]) continue;
      watchItems.push(makeItem({
        key: `class:${index}`, name: nameOf(index), badge: '🔊', severity: 'notice', indices: [index], custom: index
      }, 'home'));
    }
    $('watchItems').replaceChildren(...watchItems.map((item) => {
      const box = el('input', { type: 'checkbox', checked: !mutedItems.has(item.key) });
      box.addEventListener('change', () => {
        if (box.checked) mutedItems.delete(item.key); else { mutedItems.add(item.key); closeIncident(item); item.detector.reset(); }
        store.set('muted', [...mutedItems]);
        renderWatchScores(); renderAlert();
      });
      item.bar = el('i'); item.pct = el('span', { class: 'pct' });
      item.row = el('li', {},
        el('label', { class: 'check', title: item.indices.map((i) => classes[i].name).join(', ') }, box, item.name),
        el('div', { class: 'bar', 'aria-hidden': 'true' }, item.bar), item.pct);
      if (item.custom !== undefined) {
        const remove = el('button', { class: 'remove', type: 'button', textContent: '✕', 'aria-label': `Stop watching ${item.name}` });
        remove.addEventListener('click', () => toggleCustom(item.custom));
        item.row.append(remove);
      }
      return item.row;
    }));
    document.querySelectorAll('#presets button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.id === preset));
    $('keepEmergencyField').hidden = preset === 'emergency';
    renderWatchScores();
    renderTouchList();
    renderAlert();
  }

  const allItems = () => [...watchItems, ...personalDetectors.values()];

  function renderWatchScores() {
    for (const item of watchItems) {
      const muted = mutedItems.has(item.key);
      item.bar.style.width = pct(item.detector.value);
      item.pct.textContent = muted ? 'Off' : pct(item.detector.value);
      item.row.dataset.active = item.detector.active;
    }
  }

  /** One steady noise can set off several watched classes. Keep a single alert for it. */
  function withoutRepeats(items) {
    const active = watchItems.some((i) => i.custom !== undefined && classes[i.custom].name === 'Waterfall' && i.detector.active);
    return active ? items.filter((i) => i.custom === undefined || !SAME_AS_WATERFALL.includes(classes[i.custom].name)) : items;
  }

  function toggleCustom(index) {
    customWatch = customWatch.includes(index) ? customWatch.filter((i) => i !== index) : [...customWatch, index];
    store.set('customWatch', customWatch);
    buildWatchlist();
    syncWatchButtons();
  }

  function setThreshold(value) {
    threshold = value;
    store.set('threshold', value);
    $('threshold').value = value;
    $('thresholdOut').textContent = pct(value);
    $('thresholdHint').textContent = value > 0.25
      ? `Alerts start after two smoothed frames above ${pct(value)} and end after two seconds below ${pct(value * 0.6)}.`
      : 'At 25% or lower, a single loud noise can set off an alert.';
    watchItems.forEach((i) => i.detector.setThresholds(value));
  }

  /* ------------------------------------------------------ directory */

  const classRows = [];
  function buildDirectory() {
    classes.forEach((c) => {
      const button = el('button', { type: 'button', textContent: 'Watch', 'aria-label': `Watch ${nameOf(c.index)}`, 'aria-pressed': 'false' });
      button.addEventListener('click', () => toggleCustom(c.index));
      const row = { bar: el('i'), pct: el('span', { class: 'pct', textContent: '0%' }), button, shown: 0, text: `${nameOf(c.index)} ${c.index} ${c.mid}`.toLowerCase() };
      row.li = el('li', {}, el('span', { class: 'idx', textContent: c.index }), el('span', { textContent: nameOf(c.index) }),
        el('div', { class: 'bar', 'aria-hidden': 'true' }, row.bar), row.pct, button);
      classRows.push(row);
    });
    $('classList').replaceChildren(...classRows.map((r) => r.li));
    syncWatchButtons();
    filterClasses();
  }
  function syncWatchButtons() {
    classRows.forEach((r, i) => {
      const on = customWatch.includes(i);
      r.button.setAttribute('aria-pressed', on);
      r.button.textContent = on ? 'Watching' : 'Watch';
    });
  }
  function filterClasses() {
    const q = $('classSearch').value.trim().toLowerCase();
    let n = 0;
    classRows.forEach((r) => { const hit = r.text.includes(q); r.li.hidden = !hit; if (hit) n++; });
    $('classCount').textContent = n ? `Showing ${n} of ${classes.length}. Watching a class adds it to your alerts.` : `No class matches "${$('classSearch').value}". Try a broader word.`;
  }
  function renderClassScores(smooth) {
    classRows.forEach((r, i) => {
      const v = Math.round(smooth[i] * 100);
      if (v !== r.shown) { r.shown = v; r.bar.style.width = `${v}%`; r.pct.textContent = `${v}%`; }
    });
  }

  /* --------------------------------------------------- alert banner */

  let testUntil = 0;

  function renderAlert() {
    if (performance.now() < testUntil) return;
    const active = withoutRepeats(allItems().filter((i) => i.detector.active))
      .sort((a, b) => (b.severity === 'urgent') - (a.severity === 'urgent') || b.detector.value - a.detector.value);
    const box = $('alert');
    if (!active.length || !engine.active) {
      box.dataset.state = 'idle';
      delete box.dataset.dismissed;
      $('alertDismiss').hidden = true;
      document.title = 'Silent Siren';
      updateIdleBanner();
      return;
    }
    const lead = active[0];
    const fresh = active.some((i) => !i.dismissed);
    const others = active.slice(1).map((i) => i.name);
    showBanner(lead, `${pct(lead.detector.value)} ${lead.personal ? 'match' : 'confidence'}, from ${{ mic: 'the microphone', clip: 'a clip', lab: 'the test lab' }[engine.kind]}${TREND_WORDS[lead.trend] ? `, ${TREND_WORDS[lead.trend]}` : ''}.${others.length ? ` Also hearing: ${others.join(', ')}.` : ''}`);
    box.dataset.dismissed = !fresh;
    $('alertDismiss').hidden = !fresh;
    if (fresh && lead.severity === 'urgent') followUp(lead);
  }

  function showBanner(item, detail) {
    const box = $('alert');
    box.dataset.state = 'alert';
    box.dataset.livery = item.livery;
    $('alertBadge').textContent = item.badge;
    $('alertTitle').textContent = item.name;
    $('alertDetail').textContent = detail;
    document.title = `⚠ ${item.name} | Silent Siren`;
  }

  /* ------------------------------------------------ voice and touch */

  const LAST_SPEECH_CLASS = 5;       // classes 0 to 5 are the spoken-voice classes
  const TREND_WORDS = { louder: 'getting louder', quieter: 'getting quieter' };
  const TREND_TOUCH = { louder: [50, 80, 120, 80, 250, 80, 500], quieter: [500, 80, 250, 80, 120, 80, 50] };
  let voiceOn = store.get('voice', false) && 'speechSynthesis' in window;
  let voiceRate = store.get('voiceRate', 1);
  let touchOn = store.get('touch', true);
  let touchCodes = store.get('touchCodes', {});   // signatures given to custom and personal sounds
  let lastTalk = -Infinity, lastAlertSpeech = -Infinity, lastBuzz = -Infinity, lastBuzzMs = 0;
  const utterances = new Set();      // held so the browser cannot discard one before it finishes

  /** Put text in a live region, clearing it first so a repeated message is read again. */
  function toScreenReader(text, urgent) {
    const region = $(urgent ? 'announcer' : 'politeStatus');
    region.textContent = '';
    setTimeout(() => { region.textContent = text; }, 60);
  }

  /**
   * Speak when the voice is on, otherwise hand the text to the screen reader or
   * braille display. Never both, so two voices do not talk over an emergency.
   * If the browser cannot speak, the text still reaches the screen reader.
   */
  function say(text, urgent = false) {
    if (!voiceOn) { toScreenReader(text, urgent); return Promise.resolve(); }
    const synth = window.speechSynthesis;
    // An alert interrupts ordinary messages but never cuts off another alert.
    if (urgent && ![...utterances].some((u) => u.urgent)) { synth.cancel(); utterances.clear(); }
    return new Promise((resolve) => {
      const u = new SpeechSynthesisUtterance(text);
      u.lang = 'en-US'; u.rate = voiceRate; u.urgent = urgent;
      let settled = false, started = false;
      const finish = (spoken) => {
        if (settled) return;
        settled = true;
        utterances.delete(u);
        lastTalk = performance.now();
        $('voiceHint').hidden = spoken;
        if (!spoken) toScreenReader(text, urgent);
        resolve();
      };
      u.onstart = () => { started = true; };
      u.onend = () => finish(started);           // with no voice installed, speech ends without starting
      u.onerror = (e) => finish(e.error === 'interrupted' || e.error === 'canceled');
      setTimeout(() => { if (!started && !synth.speaking) finish(false); }, 2000);
      utterances.add(u);
      synth.speak(u);
    });
  }

  /** True while speaking and until that speech has left the 0.975 s analysis window. */
  function isTalking() {
    if (voiceOn && window.speechSynthesis.speaking) lastTalk = performance.now();
    return performance.now() - lastTalk < 1500;
  }

  /** Custom and personal sounds get the shortest signature nothing else uses, and keep it. */
  function touchFor(key) {
    if (touchCodes[key]) return touchCodes[key];
    const used = new Set([...PRESETS.flatMap((p) => p.items.map((i) => i.touch)), ...Object.values(touchCodes)]);
    let codes = ['S', 'L'];
    for (;;) {
      codes = codes.flatMap((c) => [`${c}S`, `${c}L`]);
      const free = codes.find((c) => !used.has(c));
      if (free) { touchCodes[key] = free; store.set('touchCodes', touchCodes); return free; }
    }
  }

  /** Urgent alerts open with one very long buzz; then comes the sound's own signature. */
  function vibrationFor({ severity, touch }) {
    const pattern = severity === 'urgent' ? [900, 400] : [];
    for (const c of touch) pattern.push(c === 'L' ? 450 : 130, 200);
    return pattern.slice(0, -1);
  }
  const touchWords = ({ severity, touch }) =>
    `${severity === 'urgent' ? 'a very long buzz, then ' : ''}${[...touch].map((c) => (c === 'L' ? 'long' : 'short')).join(', ')}`;

  /** Vibrate an alert's signature, followed by growing or shrinking pulses if its level is changing. */
  function buzz(item, trend) {
    if (!touchOn || !navigator.vibrate) return;
    const pattern = vibrationFor(item);
    if (TREND_TOUCH[trend]) pattern.push(600, ...TREND_TOUCH[trend]);
    lastBuzz = performance.now();
    lastBuzzMs = pattern.reduce((a, b) => a + b, 0);
    navigator.vibrate(pattern);
  }

  // Alerts that start during a two-second recording. Speaking or buzzing then would spoil it.
  let heldAlerts = null;

  const joinNames = (items) => items.map((i) => i.name).join(items.length > 2 ? ', ' : ' and ');

  /** Speak and vibrate for everything that started or stopped in this frame, as one message. */
  function announce({ started, ended }) {
    if (heldAlerts) { heldAlerts.push(...started); return; }
    started = withoutRepeats(started);
    if (started.length) {
      started.sort((a, b) => (b.severity === 'urgent') - (a.severity === 'urgent') || b.detector.value - a.detector.value);
      const lead = started[0];
      // A notice must not replace the vibration of an urgent alert that is still going.
      const busyWithUrgent = allItems().some((i) => i.detector.active && !i.dismissed && i.severity === 'urgent' && !started.includes(i));
      if (lead.severity === 'urgent' || !busyWithUrgent) buzz(lead);
      lastAlertSpeech = performance.now();
      say(`${lead.severity === 'urgent' ? 'Urgent. ' : ''}${joinNames(started)}.`, true);
    } else {
      const gone = ended.filter((i) => i.severity === 'urgent' && !i.dismissed);
      if (gone.length) say(`${joinNames(gone)} no longer heard.`, true);
    }
  }

  /** While an urgent sound continues: repeat its vibration, and speak when it changes or every 15 s. */
  function followUp(item) {
    if (heldAlerts) return;
    const now = performance.now();
    if (now - lastBuzz > lastBuzzMs + 1500) buzz(item, item.trend);
    const changed = TREND_WORDS[item.trend] && item.trend !== item.spokenTrend;
    const quiet = now - lastAlertSpeech;
    if ((changed && quiet > 5000) || quiet > 15000) {
      lastAlertSpeech = now;
      item.spokenTrend = item.trend;
      say(`${item.name}, ${TREND_WORDS[item.trend] || 'still sounding'}.`, true);
    }
  }

  function repeatLast() {
    const last = incidents[0];
    if (!last) { say('No alerts yet.', true); return; }
    const known = allItems().find((i) => i.name === last.label);
    const touch = last.touch || (known && known.touch);
    if (touch) buzz({ severity: last.priority, touch });
    say(last.open ? `${last.label} is sounding now.` : `Last alert: ${last.label}, ${agoWords(Date.parse(last.start))}.`, true);
  }

  function agoWords(time) {
    const s = Math.max(1, Math.round((Date.now() - time) / 1000));
    const [n, unit] = s < 60 ? [s, 'second'] : s < 3600 ? [Math.floor(s / 60), 'minute'] : s < 86400 ? [Math.floor(s / 3600), 'hour'] : [Math.floor(s / 86400), 'day'];
    return `${n} ${unit}${n === 1 ? '' : 's'} ago`;
  }

  function setVoice(on) {
    voiceOn = on && 'speechSynthesis' in window;
    store.set('voice', voiceOn);
    $('voiceToggle').setAttribute('aria-checked', voiceOn);
    $('voiceState').textContent = voiceOn ? 'On' : 'Off';
    $('voiceRateField').hidden = !voiceOn;
    if (!voiceOn) $('voiceHint').hidden = true;
  }

  function renderTouchList() {
    $('touchList').replaceChildren(...allItems().map((item) => {
      const button = el('button', { type: 'button', 'aria-label': `${item.name}: ${touchWords(item)}` },
        el('span', { class: 'touch-name', textContent: `${item.badge} ${item.name}` }),
        el('span', { class: 'touch-code' },
          ...(item.severity === 'urgent' ? [el('i', { class: 'xl' })] : []),
          ...[...item.touch].map((c) => el('i', { class: c === 'L' ? 'l' : 's' }))));
      button.addEventListener('click', () => { buzz(item); say(`${item.name}: ${touchWords(item)}.`); });
      return el('li', {}, button);
    }), ...[['louder', '📈 Getting louder', 'pulses that grow'], ['quieter', '📉 Getting quieter', 'pulses that shrink']].map(([trend, name, words]) => {
      const sizes = trend === 'louder' ? [6, 11, 18, 30] : [30, 18, 11, 6];
      const button = el('button', { type: 'button', 'aria-label': `${TREND_WORDS[trend]}: ${words}` },
        el('span', { class: 'touch-name', textContent: name }),
        el('span', { class: 'touch-code' }, ...sizes.map((w) => { const i = el('i'); i.style.width = `${w}px`; return i; })));
      button.addEventListener('click', () => {
        if (touchOn && navigator.vibrate) navigator.vibrate(TREND_TOUCH[trend]);
        say(`${TREND_WORDS[trend]}: ${words}.`);
      });
      return el('li', {}, button);
    }));
  }

  function updateIdleBanner() {
    if ($('alert').dataset.state === 'alert') return;
    const watching = watchItems.filter((i) => !mutedItems.has(i.key)).length + bank.sounds.length;
    let title = 'Not listening', detail = 'Start the microphone, or play a benchmark clip.';
    if (engine.active) {
      title = model.ready ? `Watching for ${watching} sounds` : 'Showing sound levels only';
      detail = model.ready ? 'Nothing on your watchlist right now.' : 'Alerts start when the classifier finishes loading.';
    }
    const last = incidents[0];
    if (last) detail += ` Last alert: ${last.label}, ${ago(Date.parse(last.start))}.`;
    $('alertTitle').textContent = title;
    $('alertDetail').textContent = detail;
  }

  function ago(time) {
    const s = Math.max(0, Math.round((Date.now() - time) / 1000));
    if (s < 60) return `${s} s ago`;
    if (s < 3600) return `${Math.floor(s / 60)} min ago`;
    if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
    return new Date(time).toLocaleDateString();
  }

  /* ----------------------------------------------------- incidents */

  let logTimer = 0;
  const scheduleLog = () => { if (!logTimer) logTimer = setTimeout(() => { logTimer = 0; renderLog(); }, 400); };
  const REJOIN_MS = 5000;

  function openIncident(item) {
    item.dismissed = false;
    // A repeat within five seconds continues the same incident, so a pulsing alarm logs once.
    const recent = incidents.find((i) => i.session === session && i.label === item.name && !i.open &&
      Date.now() - Date.parse(i.end) < REJOIN_MS);
    if (recent) {
      recent.open = true;
      recent.end = null;
      item.incident = recent;
      scheduleLog();
      return false;
    } else {
      const now = new Date().toISOString();
      item.incident = {
        id: `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
        start: now, end: null, duration: 0, label: item.name, badge: item.badge, touch: item.touch, priority: item.severity,
        source: engine.kind, sourceDetail: engine.kind === 'mic' ? 'Microphone' : clipLabel,
        method: item.personal ? 'embedding cosine similarity' : 'YAMNet class score',
        classes: item.personal ? [] : item.indices.map((i) => classes[i].name),
        peak: 0, average: 0, stability: 0, dba: null, threshold: item.detector.on,
        open: true, session, sum: 0, frames: 0
      };
      incidents.unshift(item.incident);
      if (incidents.length > 500) incidents.length = 500;
      item.loudness.reset();
      item.trend = null;
      item.spokenTrend = null;
    }
    scheduleLog();
    return true;
  }

  function closeIncident(item) {
    const inc = item.incident;
    if (!inc) return;
    inc.open = false;
    inc.end = new Date().toISOString();
    inc.duration = (Date.parse(inc.end) - Date.parse(inc.start)) / 1000;
    item.incident = null;
    store.set('incidents', incidents);
    scheduleLog();
  }

  function shownIncidents() {
    const q = $('logSearch').value.trim().toLowerCase();
    return incidents.filter((i) => (!q || i.label.toLowerCase().includes(q)) &&
      (!$('logPriority').value || i.priority === $('logPriority').value) &&
      (!$('logSource').value || i.source === $('logSource').value));
  }

  function renderLog() {
    const rows = shownIncidents();
    $('logBody').replaceChildren(...rows.map((i) => el('tr', { data: { open: i.open } },
      el('td', { textContent: new Date(i.start).toLocaleString() }),
      el('td', { textContent: `${i.badge} ${i.label}` }),
      el('td', {}, el('span', { class: `pri-${i.priority}`, textContent: i.priority === 'urgent' ? 'Urgent' : 'Notice' })),
      el('td', { textContent: `${i.duration.toFixed(1)} s${i.open ? ', ongoing' : ''}` }),
      el('td', { textContent: pct(i.peak) }), el('td', { textContent: pct(i.average) }),
      el('td', { textContent: pct(i.stability) }),
      el('td', { textContent: Number.isFinite(i.dba) ? Math.round(i.dba) : '--' }),
      el('td', { textContent: i.source === 'mic' ? 'Microphone' : i.sourceDetail }))));
    if (!rows.length) {
      $('logBody').append(el('tr', {}, el('td', {
        class: 'empty', colspan: 9,
        textContent: incidents.length ? 'No incidents match these filters.' : 'No incidents yet. Alerts from your watchlist and your own sounds appear here.'
      })));
    }
    $('logCount').textContent = incidents.length ? `${rows.length} of ${incidents.length} shown. Exports and reports use the rows shown.` : '';
    for (const id of ['exportJson', 'exportCsv', 'printReport']) $(id).disabled = !rows.length;
    $('clearLog').disabled = !incidents.length;
    if ($('alert').dataset.state !== 'alert') updateIdleBanner();
  }

  const round = (v, d) => (Number.isFinite(v) ? Number(v.toFixed(d)) : null);
  const exportRow = (i) => ({
    id: i.id, start: i.start, end: i.end, duration_s: round(i.duration, 1), sound: i.label, priority: i.priority,
    peak_confidence: round(i.peak, 3), average_confidence: round(i.average, 3), stability: round(i.stability, 3),
    threshold: round(i.threshold, 3), estimated_dba: round(i.dba, 1), source: i.source, source_detail: i.sourceDetail,
    method: i.method, audioset_classes: i.classes
  });

  function download(name, type, text) {
    const url = URL.createObjectURL(new Blob([text], { type }));
    const a = el('a', { href: url, download: name });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  const stamp = () => new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');

  function toJson() {
    return JSON.stringify({
      application: 'Silent Siren', exported: new Date().toISOString(), model: 'YAMNet (AudioSet, 521 classes)',
      calibration_db_at_0dbfs: dosimeter.calibration, note: 'dBA values are estimates.',
      incidents: shownIncidents().map(exportRow)
    }, null, 2);
  }
  function toCsv() {
    const rows = shownIncidents().map(exportRow);
    const cell = (v) => {
      let s = v === null || v === undefined ? '' : Array.isArray(v) ? v.join('; ') : String(v);
      if (typeof v === 'string' && /^[=+\-@\t\r]/.test(s)) s = `'${s}`;   // stop spreadsheet formula injection
      return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
    };
    return '\ufeff' + [Object.keys(rows[0]).join(','), ...rows.map((r) => Object.values(r).map(cell).join(','))].join('\r\n') + '\r\n';
  }
  function fillPrintSummary() {
    const rows = shownIncidents();
    const urgent = rows.filter((r) => r.priority === 'urgent').length;
    $('printSummary').replaceChildren(
      el('p', { textContent: `Silent Siren incident report, generated ${new Date().toLocaleString()}` }),
      el('p', { textContent: `${rows.length} incidents, ${urgent} urgent. Classifier: YAMNet (AudioSet, 521 classes).` }),
      el('p', { textContent: `Sound levels are estimates that assume 0 dBFS equals ${dosimeter.calibration} dB. Not a certified safety record.` }));
  }

  /* ------------------------------------------------------- dosimeter */

  const hours = (h) => {
    if (h >= 168) return 'No limit';
    if (h >= 1) return `${h.toFixed(h < 10 ? 1 : 0)} h`;
    if (h * 60 >= 1) return `${Math.round(h * 60)} min`;
    return `${Math.max(1, Math.round(h * 3600))} s`;
  };
  const dose = (v) => (v > 0 && v < 0.1 ? 'Under 0.1%' : `${v.toFixed(1)}%`);

  function renderDose() {
    const r = engine.active ? dosimeter.read() : null;
    const db = (v) => (r ? `${Math.round(v)} dB` : '--');
    $('dose').dataset.status = r ? r.status : 'none';
    $('doseLevel').textContent = r ? Math.round(r.dba) : '--';
    $('doseStatus').lastElementChild.textContent = r ? { safe: 'Safe', elevated: 'Elevated', hazardous: 'Hazardous' }[r.status] : 'No signal';
    const at = r ? S.clamp(r.dba, 30, 110) : 30;
    $('gaugeNeedle').style.left = `${((at - 30) / 80) * 100}%`;
    $('gauge').setAttribute('aria-valuenow', Math.round(at));
    $('gauge').setAttribute('aria-valuetext', r ? `${Math.round(r.dba)} dBA, ${r.status}` : 'No signal');
    $('doseFloor').textContent = r ? db(r.floor) : '--';
    $('doseLeq').textContent = r ? db(r.laeq60) : '--';
    $('dosePeak').textContent = r ? db(r.peak) : '--';
    $('doseDbfs').textContent = r ? `${r.dbfs.toFixed(1)} dBFS` : '--';
    $('doseOsha').textContent = r ? hours(r.oshaHours) : '--';
    $('doseWho').textContent = r ? hours(r.whoWeeklyHours) : '--';
    $('doseOshaPct').textContent = dose(dosimeter.oshaDose);
    $('doseWhoPct').textContent = dose(dosimeter.whoDose);
  }

  /* -------------------------------------------------------- canvases */

  // Navy to pale yellow with steadily rising lightness, readable with any colour vision.
  const RAMP = [[16, 27, 46], [28, 68, 132], [75, 134, 220], [185, 207, 166], [255, 243, 163]];
  const LUT = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    const p = (i / 255) * (RAMP.length - 1), k = Math.min(RAMP.length - 2, Math.floor(p)), f = p - k;
    const [r, g, b] = RAMP[k].map((v, c) => Math.round(v + (RAMP[k + 1][c] - v) * f));
    LUT[i] = (255 << 24) | (b << 16) | (g << 8) | r;
  }
  const F_LOW = 60, F_HIGH = 8000;
  const freqAt = (t) => F_LOW * (F_HIGH / F_LOW) ** t;
  const posOf = (f) => Math.log(f / F_LOW) / Math.log(F_HIGH / F_LOW);
  const hz = (f) => (f >= 1000 ? `${(f / 1000).toFixed(f < 9950 && f % 1000 ? 1 : 0)} kHz` : `${Math.round(f)} Hz`);
  const AXIS = [[125, '125'], [250, '250'], [500, '500'], [1000, '1k'], [2000, '2k'], [4000, '4k'], [8000, '8k']];

  const spectro = $('spectrogram'), sctx = spectro.getContext('2d', { alpha: false });
  const spectrum = $('spectrum'), bctx = spectrum.getContext('2d');
  const COLUMNS_PER_SECOND = 40;
  let freqData = null, column = null, bands = [], columnDebt = 0, lastTick = performance.now(), dpr = 1;

  $('spectroAxis').append(...AXIS.map(([f, t]) => {
    const s = el('span', { textContent: t }); s.style.top = `${S.clamp((1 - posOf(f)) * 100, 2, 98)}%`; return s;
  }));
  $('spectrumAxis').append(...AXIS.map(([f, t]) => {
    const s = el('span', { textContent: t }); s.style.left = `${Math.min(98, posOf(f) * 100)}%`; return s;
  }));

  function resizeCanvases() {
    dpr = Math.min(2, window.devicePixelRatio || 1);
    for (const c of [spectro, spectrum, $('waveform')]) {
      const w = Math.round(c.clientWidth * dpr), h = Math.round(c.clientHeight * dpr);
      if (w && h && (c.width !== w || c.height !== h)) { c.width = w; c.height = h; }
    }
    sctx.fillStyle = 'rgb(16,27,46)';
    sctx.fillRect(0, 0, spectro.width, spectro.height);
    column = sctx.createImageData(Math.max(1, Math.round(2 * dpr)), spectro.height);
    $('spectroSpan').textContent = Math.round(spectro.clientWidth / 2 / COLUMNS_PER_SECOND);
    const count = Math.max(24, Math.min(64, Math.floor(spectrum.clientWidth / 11)));
    bands = Array.from({ length: count }, (_, i) => ({ lo: freqAt(i / count), hi: freqAt((i + 1) / count), db: -100, peak: -100, heldAt: 0 }));
    drawWaveform();
  }

  /** Loudest FFT bin between two frequencies; interpolates when the band is narrower than a bin. */
  function levelBetween(lo, hi) {
    const perBin = engine.sampleRate / 2 / freqData.length;
    const a = lo / perBin, b = hi / perBin;
    if (Math.floor(b) <= Math.ceil(a)) {
      const m = (a + b) / 2, i = Math.min(freqData.length - 2, Math.floor(m));
      return freqData[i] + (freqData[i + 1] - freqData[i]) * (m - i);
    }
    let best = -Infinity;
    for (let i = Math.ceil(a); i <= Math.min(freqData.length - 1, Math.floor(b)); i++) best = Math.max(best, freqData[i]);
    return best;
  }

  function draw(now) {
    requestAnimationFrame(draw);
    const dt = Math.min(0.25, (now - lastTick) / 1000);
    lastTick = now;
    if (engine.active && engine.analyser) {
      if (!freqData || freqData.length !== engine.analyser.frequencyBinCount) freqData = new Float32Array(engine.analyser.frequencyBinCount);
      engine.analyser.getFloatFrequencyData(freqData);
      columnDebt = Math.min(COLUMNS_PER_SECOND / 4, columnDebt + dt * COLUMNS_PER_SECOND);
      const n = Math.floor(columnDebt);
      if (n > 0) { columnDebt -= n; drawSpectrogram(n); }
    }
    drawSpectrum(now, dt);
    if (engine.kind === 'clip') updateScrub();
  }

  function drawSpectrogram(steps) {
    const w = spectro.width, h = spectro.height, cw = column.width;
    const px = new Uint32Array(column.data.buffer);
    for (let y = 0; y < h; y++) {
      const db = levelBetween(freqAt(1 - (y + 1) / h), freqAt(1 - y / h));
      px.fill(LUT[Math.round(S.clamp((db + 100) / 85, 0, 1) * 255) || 0], y * cw, (y + 1) * cw);
    }
    sctx.drawImage(spectro, -cw * steps, 0);
    for (let s = 0; s < steps; s++) sctx.putImageData(column, w - cw * (s + 1), 0);
  }

  function drawSpectrum(now, dt) {
    const w = spectrum.width, h = spectrum.height;
    bctx.clearRect(0, 0, w, h);
    bctx.fillStyle = '#2a3d5e';
    for (const db of [-80, -60, -40, -20]) bctx.fillRect(0, Math.round(h * (-15 - db) / 85), w, 1);
    const slot = w / bands.length, gap = 2 * dpr;
    bands.forEach((b, i) => {
      const db = engine.active && freqData ? Math.max(-100, levelBetween(b.lo, b.hi) || -100) : -100;
      b.db = Number.isFinite(db) ? db : -100;
      if (b.db >= b.peak) { b.peak = b.db; b.heldAt = now; }
      else if (now - b.heldAt > 900) b.peak = Math.max(b.db, b.peak - 30 * dt);
      const y = (v) => h * (1 - S.clamp((v + 100) / 85, 0, 1));
      const x = i * slot + gap / 2, bw = slot - gap;
      bctx.fillStyle = '#6aa8ff';
      bctx.beginPath();
      if (bctx.roundRect) bctx.roundRect(x, y(b.db), bw, h - y(b.db), [Math.min(4 * dpr, bw / 2), Math.min(4 * dpr, bw / 2), 0, 0]);
      else bctx.rect(x, y(b.db), bw, h - y(b.db));
      bctx.fill();
      if (b.peak > -99) { bctx.fillStyle = '#ffe14a'; bctx.fillRect(x, Math.max(0, y(b.peak) - 2 * dpr), bw, 2 * dpr); }
    });
  }

  spectro.addEventListener('pointermove', (e) => {
    const y = 1 - e.offsetY / spectro.clientHeight, s = (spectro.clientWidth - e.offsetX) / 2 / COLUMNS_PER_SECOND;
    $('spectroReadout').textContent = `${hz(freqAt(S.clamp(y, 0, 1)))}, ${Math.max(0, s).toFixed(1)} s ago`;
  });
  spectro.addEventListener('pointerleave', () => { $('spectroReadout').textContent = ''; });
  spectrum.addEventListener('pointermove', (e) => {
    const b = bands[S.clamp(Math.floor((e.offsetX / spectrum.clientWidth) * bands.length), 0, bands.length - 1)];
    $('spectrumReadout').textContent = `${hz(b.lo)} to ${hz(b.hi)}: ${Math.round(b.db)} dB, peak ${Math.round(b.peak)} dB`;
  });
  spectrum.addEventListener('pointerleave', () => { $('spectrumReadout').textContent = ''; });

  /* ----------------------------------------------------- clip player */

  let clip = null, clipOffset = 0, wavePeaks = null, scanToken = 0, playingLab = null;

  function showSourceError(message) {
    $('sourceError').textContent = message || '';
    $('sourceError').hidden = !message;
    if (message && voiceOn) say(message, true);
  }
  const clock = (s) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, '0')}`;

  function setClip(buffer, name) {
    engine.stop();
    scanToken++;
    clip = buffer; clipOffset = 0; clipLabel = name;
    $('clipName').textContent = name;
    $('scrub').max = buffer.duration;
    $('scanResult').hidden = true;
    $('player').hidden = false;
    const d = buffer.getChannelData(0), n = 600;
    wavePeaks = Float32Array.from({ length: n }, (_, i) => {
      let p = 0;
      for (let j = Math.floor((i * d.length) / n), end = Math.floor(((i + 1) * d.length) / n); j < end; j++) p = Math.max(p, Math.abs(d[j]));
      return p;
    });
    resizeCanvases();
    updateScrub();
    updateClipButtons();
  }

  function drawWaveform() {
    const c = $('waveform'), g = c.getContext('2d');
    g.clearRect(0, 0, c.width, c.height);
    if (!wavePeaks || !clip) return;
    const played = clipOffset / clip.duration, step = 3 * dpr, count = Math.floor(c.width / step);
    for (let i = 0; i < count; i++) {
      let p = 0;
      const a = Math.floor((i / count) * wavePeaks.length), b = Math.max(a + 1, Math.floor(((i + 1) / count) * wavePeaks.length));
      for (let j = a; j < b; j++) p = Math.max(p, wavePeaks[j]);
      const h = Math.max(dpr, p * c.height * 0.92);
      g.fillStyle = i / count < played ? '#6aa8ff' : '#4a618a';
      g.fillRect(i * step, (c.height - h) / 2, step - dpr, h);
    }
    g.fillStyle = '#ffe14a';
    g.fillRect(S.clamp(played * c.width - dpr, 0, c.width - 2 * dpr), 0, 2 * dpr, c.height);
  }

  function updateScrub() {
    if (!clip) return;
    const p = engine.position;
    if (p !== null) clipOffset = p;
    $('scrub').value = clipOffset;
    $('scrub').setAttribute('aria-valuetext', `${clock(clipOffset)} of ${clock(clip.duration)}`);
    $('clipTime').textContent = `${clock(clipOffset)} / ${clock(clip.duration)}`;
    drawWaveform();
  }
  function updateClipButtons() {
    $('clipPlay').disabled = !clip;
    $('clipScan').disabled = !clip || !model.ready;
  }

  /** Run a source action and show any failure in the source panel. */
  async function attempt(action) {
    showSourceError('');
    try { await action(); }
    catch (e) {
      console.warn(e);
      const denied = e.name === 'NotAllowedError', missing = e.name === 'NotFoundError';
      showSourceError(denied ? 'Microphone access is blocked. Allow it in your browser’s site settings, then start listening again.'
        : missing ? 'No microphone was found. Connect one, or try a benchmark clip.' : e.message);
    }
  }

  async function playClip() {
    if (engine.kind === 'clip') { updateScrub(); const at = clipOffset; engine.stop(); clipOffset = at; updateScrub(); return; }
    if (clipOffset >= clip.duration - 0.05) clipOffset = 0;
    clipLabel = $('clipName').textContent;
    await attempt(() => engine.playClip(clip, clipOffset, $('clipLoop').checked));
  }

  let benchRequest = 0;
  async function loadBenchmark(autoplay) {
    const chosen = BENCHMARKS[$('benchSelect').selectedIndex];
    const request = ++benchRequest;
    await attempt(async () => {
      let res;
      try { res = await fetch(`samples/${chosen.file}`); }
      catch (_) { throw new Error('This page cannot read the samples folder. Serve it over http, or add the clip from "Your file".'); }
      if (!res.ok) throw new Error(`samples/${chosen.file} was not found.`);
      const buffer = await S.decodeToMono16k(await res.arrayBuffer());
      if (request !== benchRequest) return;
      setClip(buffer, chosen.name);
      if (autoplay) await playClip();
    });
  }

  async function loadFile(file) {
    if (!file) return;
    benchRequest++;
    await attempt(async () => setClip(await S.decodeToMono16k(await file.arrayBuffer()), file.name));
  }

  async function scanClip() {
    const token = ++scanToken, buffer = clip, button = $('clipScan');
    button.disabled = true;
    button.textContent = 'Scanning…';
    await attempt(async () => {
      const frames = await model.scan(buffer.getChannelData(0), (f) => { button.textContent = `Scanning, ${pct(f)}`; }, () => token !== scanToken);
      if (token !== scanToken) return;
      const peaks = new Float32Array(S.NUM_CLASSES);
      frames.forEach((f) => f.scores.forEach((v, i) => { if (v > peaks[i]) peaks[i] = v; }));
      const found = S.topK(peaks, 8).filter((t) => t.score >= 0.2);
      $('scanCaption').textContent = found.length
        ? `Strongest classes across ${frames.length} frames. Brighter cells mean higher probability.`
        : `No class reached 20% in ${frames.length} frames.`;
      $('scanBody').replaceChildren(...found.map(({ index, score }) => {
        const strip = el('canvas', { width: frames.length, height: 1 });
        const img = new ImageData(frames.length, 1);
        new Uint32Array(img.data.buffer).set(frames.map((f) => LUT[Math.round(f.scores[index] * 255)]));
        strip.getContext('2d').putImageData(img, 0, 0);
        const first = frames.find((f) => f.scores[index] >= Math.max(0.2, score / 2));
        return el('tr', {}, el('td', { textContent: nameOf(index) }), el('td', {}, strip),
          el('td', { textContent: pct(score) }), el('td', { textContent: clock(first.time) }));
      }));
      $('scanResult').hidden = false;
    });
    button.textContent = 'Scan whole clip';
    updateClipButtons();
  }

  async function playLab(id) {
    if (engine.kind === 'lab' && playingLab === id) { engine.stop(); return; }
    playingLab = id;
    clipLabel = `Test lab: ${S.LAB_SOUNDS.find((s) => s.id === id).name}`;
    await attempt(() => engine.playLab(id));
  }

  function selectTab(name) {
    for (const tab of document.querySelectorAll('[role="tab"]')) {
      const on = tab.id === `tab-${name}`;
      tab.setAttribute('aria-selected', on);
      tab.tabIndex = on ? 0 : -1;
      $(tab.getAttribute('aria-controls')).hidden = !on;
    }
    $('player').hidden = !clip || !(name === 'bench' || name === 'file');
    $('volumeField').hidden = name === 'mic';
    showSourceError('');
    if (name === 'bench' && !clip) loadBenchmark(false);
    resizeCanvases();
  }

  /* ------------------------------------------------- personal sounds */

  function personalItem(sound) {
    return {
      key: sound.id, name: sound.name, badge: sound.badge, severity: sound.severity,
      livery: sound.severity === 'urgent' ? 'emergency' : 'home', personal: true, indices: [],
      touch: touchFor(sound.id), loudness: new S.LoudnessTrend(),
      // Unrelated sounds already score about 0.3, so the average starts there and one crossing is enough.
      detector: new S.HysteresisDetector({ on: sound.threshold, off: sound.threshold - 0.1, confirm: 1, initial: 0.3 })
    };
  }

  function buildPersonal() {
    const previous = personalDetectors;
    personalDetectors = new Map(bank.sounds.map((s) => [s.id, previous.get(s.id) || personalItem(s)]));
    for (const [id, item] of previous) if (!personalDetectors.has(id)) closeIncident(item);
    $('personalList').replaceChildren(...bank.sounds.map((sound) => {
      const item = personalDetectors.get(sound.id);
      item.bar = el('i'); item.pct = el('span', { class: 'pct', textContent: '--' });
      const tick = el('b');
      tick.style.left = pct(sound.threshold);
      const out = el('output', { textContent: sound.threshold.toFixed(2) });
      const range = el('input', { type: 'range', min: 0.6, max: 0.95, step: 0.01 });
      range.value = sound.threshold;
      range.setAttribute('aria-label', `Match needed for ${sound.name}`);   // a label holding an output names the output
      range.addEventListener('input', () => {
        sound.threshold = Number(range.value);
        out.textContent = sound.threshold.toFixed(2);
        tick.style.left = pct(sound.threshold);
        item.detector.setThresholds(sound.threshold, sound.threshold - 0.1);
        bank.save();
      });
      const more = el('button', { class: 'btn', type: 'button', textContent: 'Add another take' });
      more.addEventListener('click', () => record(more, async (templates) => {
        sound.templates.push(...templates);
        return `Added a take to ${sound.name}.`;
      }));
      const remove = el('button', { class: 'btn quiet', type: 'button', textContent: 'Delete' });
      remove.addEventListener('click', () => {
        if (!window.confirm(`Delete "${sound.name}"? You would need to record it again.`)) return;
        bank.remove(sound.id); bank.save(); delete touchCodes[sound.id]; store.set('touchCodes', touchCodes); buildPersonal(); renderAlert();
      });
      item.row = el('li', {},
        el('div', { class: 'personal-head' }, el('span', { textContent: sound.badge, 'aria-hidden': 'true' }), el('span', { textContent: sound.name }), item.pct),
        el('div', { class: 'bar', 'aria-hidden': 'true' }, item.bar, tick),
        el('label', { class: 'slider' }, 'Match needed ', out, range),
        el('div', { class: 'personal-actions' }, more, remove));
      return item.row;
    }));
    renderTouchList();
    updateIdleBanner();
  }

  function renderPersonalScores() {
    for (const item of personalDetectors.values()) {
      const live = engine.active && item.detector.history.length;
      item.bar.style.width = live ? pct(item.detector.value) : '0';
      item.pct.textContent = live ? `${item.detector.value.toFixed(2)} match` : '--';
      item.row.dataset.active = item.detector.active;
    }
  }

  let recording = false;
  async function record(button, finish) {
    if (recording) return;
    const status = $('personalStatus');
    if (!model.ready) { status.textContent = 'Wait for the classifier to finish loading.'; return; }
    recording = true;
    button.disabled = true;
    try {
      if (!engine.active) {
        status.textContent = 'Starting the microphone';
        await engine.startMic();
      }
      if (engine.kind === 'mic') {
        // Finish every spoken message first, or the voice would become part of the recording.
        status.textContent = 'Recording in 3 seconds.';
        if (voiceOn) await say('Recording in 3 seconds.');
        await new Promise((r) => setTimeout(r, 3000));
      }
      $('recordProgress').hidden = false;
      heldAlerts = [];
      let samples;
      try {
        samples = await engine.capture(2, (f) => { $('recordProgress').firstElementChild.style.width = pct(f); });
      } finally {
        const held = heldAlerts;
        heldAlerts = null;
        announce({ started: held, ended: [] });
      }
      status.textContent = 'Learning the sound';
      const templates = await S.PersonalSoundBank.embed(model, samples);
      const message = await finish(templates);
      status.textContent = bank.save() ? message : `${message} Browser storage is full or blocked, so it will be lost when you close this page.`;
      if (voiceOn) say(status.textContent);
      buildPersonal();
    } catch (e) {
      status.textContent = e.name === 'NotAllowedError' ? 'Microphone access is blocked. Allow it in your browser’s site settings.' : e.message;
      if (voiceOn) say(status.textContent, true);
    } finally { recording = false; button.disabled = false; $('recordProgress').hidden = true; }
  }

  /* -------------------------------------------------------- wake lock */

  let wakeLock = null;
  async function requestWakeLock() {
    try { if (navigator.wakeLock) wakeLock = await navigator.wakeLock.request('screen'); } catch (_) { /* low battery or hidden tab */ }
  }
  function releaseWakeLock() { if (wakeLock) { wakeLock.release().catch(() => {}); wakeLock = null; } }
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible' && engine.kind === 'mic') requestWakeLock();
  });

  /* ----------------------------------------------------------- wiring */

  function wire() {
    $('modelRetry').addEventListener('click', loadModel);
    $('micToggle').addEventListener('click', () => (engine.kind === 'mic' ? engine.stop() : attempt(() => engine.startMic())));

    const tabs = [...document.querySelectorAll('[role="tab"]')];
    tabs.forEach((tab, i) => {
      tab.addEventListener('click', () => selectTab(tab.id.slice(4)));
      tab.addEventListener('keydown', (e) => {
        const move = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
        if (!move) return;
        const next = tabs[(i + move + tabs.length) % tabs.length];
        selectTab(next.id.slice(4)); next.focus();
      });
    });

    $('benchSelect').append(...BENCHMARKS.map((b) => el('option', { textContent: `${b.name} (${b.set})` })));
    $('benchSelect').addEventListener('change', () => loadBenchmark(engine.kind === 'clip'));

    $('filePick').addEventListener('click', () => $('fileInput').click());
    $('fileInput').addEventListener('change', (e) => { loadFile(e.target.files[0]); e.target.value = ''; });
    const zone = $('dropzone');
    zone.addEventListener('dragover', () => zone.classList.add('over'));
    zone.addEventListener('dragleave', () => zone.classList.remove('over'));
    zone.addEventListener('drop', (e) => { zone.classList.remove('over'); loadFile(e.dataTransfer.files[0]); });
    // A file dropped anywhere else must not navigate away from the dashboard.
    for (const type of ['dragover', 'drop']) window.addEventListener(type, (e) => e.preventDefault());

    $('clipPlay').addEventListener('click', playClip);
    $('clipScan').addEventListener('click', scanClip);
    $('scrub').addEventListener('input', () => {
      const at = Number($('scrub').value), playing = engine.kind === 'clip';
      if (playing) engine.stop();
      clipOffset = at;
      updateScrub();
      if (playing) attempt(() => engine.playClip(clip, at, $('clipLoop').checked));
    });
    $('clipLoop').addEventListener('change', () => {
      if (engine.kind !== 'clip') return;
      updateScrub();
      attempt(() => engine.playClip(clip, clipOffset, $('clipLoop').checked));
    });
    const volume = store.get('volume', 0.5);
    $('volume').value = volume; $('volumeOut').textContent = pct(volume); engine.setVolume(volume);
    $('volume').addEventListener('input', (e) => {
      const v = Number(e.target.value);
      engine.setVolume(v); store.set('volume', v); $('volumeOut').textContent = pct(v);
    });

    $('labGrid').append(...S.LAB_SOUNDS.map((s) => {
      const b = el('button', { type: 'button', data: { id: s.id }, 'aria-pressed': 'false' }, s.name, el('span', { textContent: s.detail }));
      b.addEventListener('click', () => playLab(s.id));
      return b;
    }));

    $('presets').append(...PRESETS.map((p) => {
      const b = el('button', { type: 'button', textContent: p.name, data: { id: p.id, livery: p.id }, 'aria-pressed': 'false' });
      b.addEventListener('click', () => { preset = p.id; store.set('preset', preset); buildWatchlist(); });
      return b;
    }));
    $('keepEmergency').checked = store.get('keepEmergency', true);
    $('keepEmergency').addEventListener('change', (e) => { store.set('keepEmergency', e.target.checked); buildWatchlist(); });
    $('threshold').addEventListener('input', (e) => setThreshold(Number(e.target.value)));
    const canVibrate = Boolean(navigator.vibrate);
    $('hapticHint').textContent = canVibrate
      ? 'Vibration needs a phone or tablet that supports it.'
      : 'This browser cannot vibrate, which includes iPhone and iPad. Use spoken alerts, or a screen reader with a braille display.';
    $('touchToggle').checked = touchOn && canVibrate;
    $('touchToggle').disabled = !canVibrate;
    $('touchToggle').addEventListener('change', (e) => {
      touchOn = e.target.checked; store.set('touch', touchOn);
      if (!touchOn) navigator.vibrate(0);
    });
    $('voiceToggle').disabled = !('speechSynthesis' in window);
    setVoice(voiceOn);
    $('voiceToggle').addEventListener('click', async () => {
      if (voiceOn) { await say('Spoken alerts off.'); setVoice(false); }
      else { setVoice(true); say('Spoken alerts on.', true); }
    });
    $('voiceRate').value = voiceRate;
    const showRate = () => { $('voiceRateOut').textContent = `${voiceRate.toFixed(1)}×`; };
    showRate();
    $('voiceRate').addEventListener('input', (e) => { voiceRate = Number(e.target.value); store.set('voiceRate', voiceRate); showRate(); });
    $('voiceRate').addEventListener('change', () => say('This is the new speed.', true));
    // Phones only allow speech after a tap, so the first tap unlocks a voice that was left on.
    document.addEventListener('click', () => { if (voiceOn) window.speechSynthesis.speak(new SpeechSynthesisUtterance('')); }, { once: true, capture: true });
    $('repeatLast').addEventListener('click', repeatLast);
    $('testAlert').addEventListener('click', () => {
      testUntil = performance.now() + 3000;
      showBanner({ name: 'Test alert', badge: '🚨', livery: 'emergency' }, 'This is what an urgent alert looks like.');
      $('alert').dataset.dismissed = false;
      buzz({ severity: 'urgent', touch: 'SS' });
      say('Urgent. Test alert.', true);
      setTimeout(() => { testUntil = 0; renderAlert(); }, 3050);
    });
    $('alertDismiss').addEventListener('click', () => {
      allItems().forEach((i) => { if (i.detector.active) i.dismissed = true; });
      if (navigator.vibrate) navigator.vibrate(0);
      if (voiceOn) { window.speechSynthesis.cancel(); utterances.clear(); }
      renderAlert();
      $('repeatLast').focus({ preventScroll: true });   // the Dismiss button has just disappeared
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !$('alertDismiss').hidden) $('alertDismiss').click();
    });

    $('classSearch').addEventListener('input', filterClasses);
    $('badgeChoices').append(...BADGES.map((b, i) => el('label', {},
      el('input', { type: 'radio', name: 'badge', value: b, checked: i === 0, 'aria-label': `Badge ${b}` }), el('span', { textContent: b, 'aria-hidden': 'true' }))));
    $('personalForm').addEventListener('submit', (e) => {
      e.preventDefault();
      const name = $('personalName').value.trim();
      if (!name) return;
      record($('personalRecord'), async (templates) => {
        bank.add({
          name, badge: document.querySelector('input[name="badge"]:checked').value,
          severity: $('personalSeverity').value, threshold: 0.75, templates
        });
        $('personalName').value = '';
        return `${name} is saved and being watched.`;
      });
    });

    $('calibration').value = dosimeter.calibration;
    const showCal = () => { $('calOut').textContent = `${dosimeter.calibration} dB`; };
    showCal();
    $('calibration').addEventListener('input', (e) => {
      dosimeter.calibration = Number(e.target.value); store.set('calibration', dosimeter.calibration); showCal(); renderDose();
    });
    $('doseReset').addEventListener('click', () => { dosimeter.reset(); renderDose(); });

    for (const id of ['logSearch', 'logPriority', 'logSource']) $(id).addEventListener('input', renderLog);
    $('exportJson').addEventListener('click', () => download(`silent-siren-${stamp()}.json`, 'application/json', toJson()));
    $('exportCsv').addEventListener('click', () => download(`silent-siren-${stamp()}.csv`, 'text/csv;charset=utf-8', toCsv()));
    $('printReport').addEventListener('click', () => { renderLog(); window.print(); });
    window.addEventListener('beforeprint', fillPrintSummary);
    $('clearLog').addEventListener('click', () => {
      if (!window.confirm('Clear every incident from this browser? Export them first if you need a copy.')) return;
      allItems().forEach((i) => { i.incident = null; });
      incidents = []; store.set('incidents', incidents); renderLog();
    });

    new ResizeObserver(resizeCanvases).observe($('spectrogram'));
    setInterval(renderDose, 250);
    setInterval(() => { if ($('alert').dataset.state !== 'alert') updateIdleBanner(); }, 5000);
    requestAnimationFrame(draw);
  }

  async function start() {
    wire();
    renderTop5([], null);
    renderLog();
    setThreshold(threshold);
    if (location.protocol === 'file:') {
      const notice = $('fileNotice');
      notice.append('Opened as a file, so benchmark clips cannot load. In this folder run ', el('code', { textContent: 'python -m http.server' }), ' and open localhost:8000.');
      notice.hidden = false;
    }
    try {
      classes = await S.loadClassMap();
      classIndex = new Map(classes.map((c) => [c.name, c.index]));
      buildWatchlist();
      faint = new S.FaintSounds({ ignore: VAGUE_CLASSES.map((n) => classIndex.get(n)).filter((i) => i !== undefined) });
    buildDirectory();
      buildPersonal();
    } catch (e) {
      console.error(e);
      $('modelStatus').textContent = `The class list could not be loaded. ${e.message}`;
      return;
    }
    await loadModel();
  }

  start();
})();
