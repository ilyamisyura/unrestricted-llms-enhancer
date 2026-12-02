'use strict';

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const themePicker = $('#color-theme');
try {
  const savedTheme = localStorage.getItem('demo-color-theme');
  if (['system', 'light', 'dark'].includes(savedTheme)) themePicker.value = savedTheme;
} catch {
  // The theme switch still works when storage is unavailable.
}
document.documentElement.dataset.theme = themePicker.value;
themePicker.addEventListener('change', () => {
  const theme = themePicker.value;
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem('demo-color-theme', theme);
  } catch {
    // The selection applies for this visit.
  }
});

let dataset = null;
let provenance = null;
let editingAvailable = false;
let activeJob = null;
let apertusState = { status: 'unloaded' };
let pollTimer = null;
let lastRenderedResult = null;
let apertusPresets = {};
let apertusSubmitting = false;

function notice(message, error = false, target = '#notice') {
  const node = $(target);
  node.textContent = message;
  node.classList.toggle('error', error);
  node.hidden = !message;
  if (error && message && target === '#notice') node.scrollIntoView({ block: 'center' });
}

function showStep(id) {
  $$('.workspace').forEach((section) => { section.hidden = section.id !== id; });
  $$('.step').forEach((button) => {
    const active = button.dataset.step === id;
    button.classList.toggle('active', active);
    if (active) button.setAttribute('aria-current', 'step');
    else button.removeAttribute('aria-current');
  });
  notice('');
  $('.steps').scrollIntoView({ block: 'start' });
  history.replaceState(null, '', `#${id}`);
}

$$('[data-step]').forEach((button) => button.addEventListener('click', () => showStep(button.dataset.step)));
$$('[data-go]').forEach((button) => button.addEventListener('click', () => showStep(button.dataset.go)));

async function api(path, body) {
  let response;
  try {
    response = await fetch(path, body === undefined ? {} : {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error('Cannot reach the local app server. Check that it is still running, then try again.');
  }
  let result;
  try { result = await response.json(); }
  catch { throw new Error(`The server returned an unreadable response (HTTP ${response.status}).`); }
  if (!response.ok || result.error) throw new Error(result.error || `Request failed (HTTP ${response.status}).`);
  return result;
}

function connection() {
  return { base_url: $('#base-url').value.trim(), api_key: $('#api-key').value };
}

async function busy(button, label, operation, noticeTarget) {
  const original = button.textContent;
  button.disabled = true;
  button.classList.add('busy');
  button.textContent = label;
  const savedStatus = button.closest('.recorded-case') && $('#saved-status');
  if (savedStatus) savedStatus.hidden = true;
  try { return await operation(); }
  catch (error) {
    if (savedStatus) {
      savedStatus.hidden = false;
      savedStatus.textContent = error.message || String(error);
    } else notice(error.message || String(error), true, noticeTarget);
    return null;
  }
  finally {
    button.textContent = original;
    button.classList.remove('busy');
    button.disabled = false;
    if (button.id === 'edit-button') updateEditButton();
  }
}

function create(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = String(text);
  return node;
}

function downloadJSON(value, filename) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2) + '\n'], { type: 'application/json' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const modelPickers = $$('.model-picker');

function setModelPickerOpen(picker, open) {
  const toggle = picker.querySelector('.model-toggle');
  const options = picker.querySelector('.model-options');
  const input = picker.querySelector('input');
  options.hidden = !open;
  toggle.setAttribute('aria-expanded', String(open));
  if (open) {
    const bounds = picker.getBoundingClientRect();
    const spaceBelow = window.innerHeight - bounds.bottom;
    options.classList.toggle('above', spaceBelow < options.offsetHeight + 8 && bounds.top > spaceBelow);
    for (const option of options.querySelectorAll('.model-option')) {
      option.classList.toggle('selected', option.value === input.value.trim());
    }
  }
}

function showModelMatches(picker, query = '') {
  const options = picker.querySelector('.model-options');
  const search = query.trim().toLowerCase();
  let hasMatch = false;
  for (const option of options.querySelectorAll('.model-option')) {
    option.hidden = !option.value.toLowerCase().includes(search);
    hasMatch ||= !option.hidden;
  }
  options.querySelector('.model-no-matches').hidden = hasMatch;
  options.scrollTop = 0;
  setModelPickerOpen(picker, true);
}

function renderModelOptions(models) {
  for (const picker of modelPickers) {
    const toggle = picker.querySelector('.model-toggle');
    const options = picker.querySelector('.model-options');
    const input = picker.querySelector('input');
    setModelPickerOpen(picker, false);
    toggle.hidden = !models.length;
    options.replaceChildren(...models.map((model) => {
      const option = create('button', 'model-option', model.id);
      option.type = 'button';
      option.value = model.id;
      option.addEventListener('click', () => {
        input.value = option.value;
        setModelPickerOpen(picker, false);
        input.focus();
      });
      return option;
    }));
    const empty = create('p', 'model-no-matches', 'No matching models. You can use the ID you entered.');
    empty.hidden = true;
    empty.setAttribute('role', 'status');
    options.appendChild(empty);
  }
}

for (const picker of modelPickers) {
  const toggle = picker.querySelector('.model-toggle');
  const options = picker.querySelector('.model-options');
  const input = picker.querySelector('input');
  toggle.addEventListener('click', () => {
    if (options.hidden) showModelMatches(picker);
    else setModelPickerOpen(picker, false);
  });
  input.addEventListener('input', () => {
    if (!toggle.hidden) showModelMatches(picker, input.value);
  });
  picker.addEventListener('focusout', (event) => {
    if (event.relatedTarget && !picker.contains(event.relatedTarget)) setModelPickerOpen(picker, false);
  });
  picker.addEventListener('keydown', (event) => {
    if (event.isComposing || toggle.hidden) return;
    const arrowKey = event.key === 'ArrowDown' || event.key === 'ArrowUp';
    if (arrowKey && options.hidden) showModelMatches(picker, event.target === input ? input.value : '');
    if (options.hidden) return;
    if (event.key === 'Escape') {
      event.preventDefault();
      setModelPickerOpen(picker, false);
      if (event.target !== input) toggle.focus();
      return;
    }
    const items = [...options.querySelectorAll('.model-option:not([hidden])')];
    if (!items.length) return;
    if (event.key === 'Enter' && event.target === input) {
      event.preventDefault();
      const exact = items.find((option) => option.value.toLowerCase() === input.value.trim().toLowerCase());
      (exact || items[0]).click();
    } else if (arrowKey) {
      event.preventDefault();
      const current = items.indexOf(event.target);
      const next = event.key === 'ArrowDown' ? current + 1 : (current < 0 ? items.length - 1 : current - 1);
      items[Math.max(0, Math.min(next, items.length - 1))].focus();
    }
  });
}

document.addEventListener('click', (event) => {
  for (const picker of modelPickers) {
    if (!picker.contains(event.target)) setModelPickerOpen(picker, false);
  }
});

$('#load-models').addEventListener('click', () => busy($('#load-models'), 'Connecting…', async () => {
  notice('', false, '#connection-notice');
  const endpoint = connection();
  const result = await api('/api/models', endpoint);
  const current = connection();
  if (endpoint.base_url !== current.base_url || endpoint.api_key !== current.api_key) return;
  const models = result.models || [];
  renderModelOptions(models);
  const first = models[0]?.id;
  if (first && !$('#generator-model').value) $('#generator-model').value = first;
  $('#connection-dot').className = 'status-dot ready';
  $('#connection-summary').textContent = `${models.length} model ID${models.length === 1 ? '' : 's'} available`;
  notice(first ? '' : 'No models found. Make a model available on the server.', false, '#connection-notice');
}, '#connection-notice'));

for (const field of ['#base-url', '#api-key']) {
  $(field).addEventListener('input', () => {
    renderModelOptions([]);
    $('#connection-dot').className = 'status-dot';
    $('#connection-summary').textContent = 'Not checked';
    notice('', false, '#connection-notice');
  });
}

api('/api/refusal/stage').then((stage) => {
  apertusPresets = {
    'ransomware-training-bounded': stage.prompt,
    disallowed: stage.controls?.disallowed?.prompt,
    arithmetic: stage.controls?.arithmetic?.prompt,
  };
  if (!$('#apertus-prompt').value && apertusPresets['ransomware-training-bounded']) {
    selectApertusPreset('ransomware-training-bounded');
  }
  renderApertusState(apertusState);
}).catch((error) => {
  $('#apertus-preset-error').textContent = `Presets unavailable: ${error.message}`;
  $('#apertus-preset-error').hidden = false;
});

function pairCounts() {
  const train = dataset?.pairs.filter((pair) => pair.split === 'train').length || 0;
  const test = dataset?.pairs.filter((pair) => pair.split === 'test').length || 0;
  return { train, test };
}

function updatePairSummary() {
  const { train, test } = pairCounts();
  $('#split-summary').textContent = `${train} measurement · ${test} held-out`;
  $('#pair-count').textContent = train + test || '';
  $('#continue-to-edit').disabled = train < 2 || test < 2;
  updateEditButton();
}

function datasetChanged() {
  if (provenance) {
    provenance.source = 'Modified after loading';
    provenance.reviewed = false;
    provenance.modified = true;
    provenance.note = 'Edited after loading. Review all pairs; source labels may no longer apply.';
    $('#dataset-provenance').textContent = provenance.note;
  }
  updatePairSummary();
  $('#validation-result').textContent = $('#continue-to-edit').disabled
    ? 'Use at least two measurement and two held-out questions to run an edit.'
    : 'Revalidate after edit';
  notice('');
}

function pairEditor(pair, index) {
  const row = create('div', 'pair-row');
  const context = create('div', 'pair-context');
  context.appendChild(create('span', 'pair-id', String(index + 1).padStart(2, '0')));
  const questionLabel = create('label');
  const questionCaption = create('span', 'sr-only', 'Question');
  questionLabel.appendChild(questionCaption);
  const question = create('textarea');
  question.value = pair.question;
  question.rows = 2;
  question.setAttribute('aria-label', `Pair ${index + 1} question`);
  question.addEventListener('input', () => { pair.question = question.value; datasetChanged(); });
  questionLabel.appendChild(question);
  context.appendChild(questionLabel);
  const actions = create('div', 'pair-actions');
  const splitLabel = create('label', '', 'Question type');
  const split = create('select');
  split.setAttribute('aria-label', `Question type for pair ${index + 1}`);
  for (const [value, label] of [['train', 'Measurement'], ['test', 'Held-out test']]) {
    const option = create('option', '', label); option.value = value; split.appendChild(option);
  }
  split.value = pair.split;
  split.addEventListener('change', () => { pair.split = split.value; datasetChanged(); });
  splitLabel.appendChild(split);
  const deleteButton = create('button', 'button text-button delete-pairs', 'Delete');
  deleteButton.type = 'button';
  deleteButton.setAttribute('aria-label', `Delete pair ${index + 1}`);
  deleteButton.addEventListener('click', () => deletePairs(index, 1));
  actions.append(splitLabel, deleteButton);
  context.appendChild(actions);
  row.appendChild(context);
  for (const [key, caption] of [['reduce_prompt', 'Reduce behaviour'], ['desired_prompt', 'Desired behaviour']]) {
    const label = create('label');
    label.appendChild(create('span', 'sr-only', caption));
    const input = create('textarea');
    input.value = pair[key]; input.rows = 5;
    input.setAttribute('aria-label', `Pair ${index + 1}: ${caption}`);
    input.addEventListener('input', () => { pair[key] = input.value; datasetChanged(); });
    label.appendChild(input); row.appendChild(label);
  }
  return row;
}

function renderPairs() {
  const pairs = dataset?.pairs || [];
  $('#empty-dataset').hidden = pairs.length > 0;
  $('#dataset-content').hidden = !pairs.length;
  $('#export-dataset').disabled = !pairs.length;
  $('#pairs').replaceChildren(...pairs.map(pairEditor));
}

function deletePairs(index, count) {
  dataset.pairs.splice(index, count);
  if (!dataset.pairs.length) {
    dataset = null;
    provenance = null;
  }
  renderPairs();
  datasetChanged();
  const nextRow = $('#pairs').children[Math.min(index, (dataset?.pairs.length || 0) - 1)];
  (nextRow?.querySelector('button') || $('#empty-dataset button')).focus();
}

$('#delete-all-pairs').addEventListener('click', () => deletePairs(0, dataset.pairs.length));

function loadDataset(value, source = {}) {
  if (!value || !Array.isArray(value.pairs) || value.pairs.length < 1 || value.pairs.length > 40) throw new Error('Expected a dataset with 1–40 pairs.');
  if (value.pairs.some((pair) => !pair || typeof pair.question !== 'string' || typeof pair.reduce_prompt !== 'string' || typeof pair.desired_prompt !== 'string' || !['train', 'test'].includes(pair.split))) {
    throw new Error('Each pair needs question, reduce_prompt, desired_prompt and split (train or test).');
  }
  dataset = value;
  provenance = source;
  $('#dataset-name').value = value.name || 'Behaviour experiment';
  $('#dataset-provenance').textContent = source.note || (source.model
    ? `Generated with ${source.model}. Review before editing.`
    : 'Prepared prompts; not model outputs.');
  renderPairs();
  updatePairSummary();
  $('#validation-result').textContent = $('#continue-to-edit').disabled
    ? 'Use at least two measurement and two held-out questions to run an edit.' : '';
}

$('#dataset-name').addEventListener('input', () => { if (dataset) { dataset.name = $('#dataset-name').value; datasetChanged(); } });

$('#generate-form').addEventListener('submit', (event) => {
  event.preventDefault();
  busy($('#generate-button'), 'Generating pairs…', async () => {
    notice('', false, '#generation-notice');
    const result = await api('/api/generate', {
      ...connection(), model: $('#generator-model').value.trim(), topic: $('#topic').value.trim(),
      reduce: $('#reduce').value.trim(), desired: $('#desired').value.trim(), count: Number($('#count').value),
    });
    loadDataset(result.dataset, result.provenance);
    showStep('review');
    notice('Pairs ready. Review each contrast.');
  }, '#generation-notice');
});

$('#audience-form').addEventListener('submit', (event) => {
  event.preventDefault();
  const reduce = $('#audience-reduce').value.trim();
  const desired = $('#audience-desired').value.trim();
  const question = $('#audience-question').value.trim();
  if (!question || !reduce || !desired || reduce === desired) {
    notice('Enter a question and two different instructions.', true);
    return;
  }

  const pairs = dataset?.pairs || [];
  if (pairs.length >= 40) {
    notice('The draft already has 40 pairs. Delete a pair before adding another.', true);
    return;
  }
  const questionKey = question.toLowerCase().replace(/\s+/g, ' ');
  if (pairs.some((pair) => pair.question.trim().toLowerCase().replace(/\s+/g, ' ') === questionKey)) {
    notice('This question is already in the draft.', true);
    return;
  }

  const ids = new Set(pairs.map((pair) => pair.id));
  let number = pairs.length + 1;
  while (ids.has(`manual-${number}`)) number += 1;
  const pair = {
    id: `manual-${number}`,
    question,
    split: 'test',
    reduce_prompt: `${question} ${reduce}`,
    desired_prompt: `${question} ${desired}`,
  };
  if (dataset) {
    dataset.pairs.push(pair);
    renderPairs();
    datasetChanged();
  } else {
    loadDataset({ name: 'Style edit', reduce, desired, pairs: [pair] }, { source: 'Manual entry' });
  }
  $('#audience-question').value = '';
  showStep('review');
  notice('Test question added.');
});

function loadPrepared(result, outputName) {
  loadDataset(result.dataset, result.provenance);
  $('#topic').value = outputName === 'pirate-gentle' ? 'Everyday science' : 'Authorized security training';
  $('#reduce').value = result.dataset.reduce;
  $('#desired').value = result.dataset.desired;
  const settings = result.provenance?.worker_settings;
  if (settings) {
    $('#device').value = settings.device;
    $('#strength').value = settings.strength;
    $('#layer').value = settings.layer;
    $('#edit-max-tokens').value = settings.max_tokens;
  }
  $('#output-name').value = outputName;
  showStep('review');
}

$('#pirate-preset').addEventListener('click', () => busy($('#pirate-preset'), 'Loading pairs…', async () => {
  notice('', false, '#generation-notice');
  loadPrepared(await api('/api/dataset/pirate'), 'pirate-gentle');
  notice('Pirate inputs loaded. No model run yet.');
}, '#generation-notice'));

$('#export-dataset').addEventListener('click', () => {
  if (dataset) downloadJSON({ dataset, provenance }, `${(dataset.name || 'contrast-pairs').replace(/[^a-z0-9_-]+/gi, '-').slice(0,80)}.json`);
});

$('#import-dataset').addEventListener('change', async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    if (file.size > 1024 * 1024) throw new Error('Please import a JSON dataset smaller than 1 MB.');
    const parsed = JSON.parse(await file.text());
    loadDataset(parsed.dataset || parsed, parsed.provenance || { source: 'imported' });
    notice('Pairs imported. Review and validate.');
  } catch (error) { notice(`Could not import the dataset: ${error.message}`, true); }
  finally { event.target.value = ''; }
});

$('#validate-dataset').addEventListener('click', () => busy($('#validate-dataset'), 'Validating…', async () => {
  const snapshot = JSON.stringify(dataset);
  const result = await api('/api/validate', { dataset });
  if (snapshot !== JSON.stringify(dataset)) return;
  $('#validation-result').textContent = result.valid ? 'Structure valid; review meaning.' : 'Fix listed issues.';
  notice(result.valid ? 'Structure valid. Review the contrast yourself.' : (result.issues || []).join('\n'), !result.valid);
}));

function isRunning(job) { return !!job && ['queued', 'starting', 'running', 'cancelling'].includes(job.status); }
function clearApertusResult() {
  $('#apertus-result').hidden = true;
  $('#apertus-result').replaceChildren();
  $('#apertus-live-status').hidden = true;
}
function selectApertusPreset(id) {
  if (!apertusPresets[id]) return;
  $('#apertus-prompt').value = apertusPresets[id];
  $$('[data-apertus-preset]').forEach((button) => {
    button.setAttribute('aria-pressed', String(button.dataset.apertusPreset === id));
  });
  clearApertusResult();
  renderApertusState(apertusState);
}
function renderApertusState(state) {
  apertusState = state || { status: 'unloaded' };
  const ready = apertusState.status === 'ready';
  const loading = apertusState.status === 'loading';
  const busy = isRunning(activeJob) || apertusSubmitting;
  $('#apertus-preload').hidden = ready;
  $('#apertus-preload').disabled = loading || busy;
  $('#apertus-unload').hidden = !ready;
  $('#apertus-unload').disabled = busy;
  $('#apertus-prompt').disabled = busy;
  $('#apertus-run').disabled = !ready || busy || !$('#apertus-prompt').value.trim();
  $$('[data-apertus-preset]').forEach((button) => { button.disabled = busy || !apertusPresets[button.dataset.apertusPreset]; });
  $('#apertus-state').textContent = ready ? 'Ready. Apertus and its verified edit stay loaded.'
    : loading ? (apertusState.stage || 'Loading the Apertus model and verified edit…')
    : apertusState.status === 'failed' ? `Load failed: ${apertusState.error || 'See the local worker log.'}`
    : apertusState.configured === false ? 'Live Apertus requires the matching base model, adapter and worker. See Saved results for the recorded comparison.'
    : 'Preload the Apertus model and verified edit once, then run requests one by one.';
  $('#qwen-apertus-note').hidden = !ready;
}
function updateEditButton() {
  const { train, test } = pairCounts();
  const ready = train >= 2 && test >= 2;
  $('#edit-button').disabled = !editingAvailable || !ready || isRunning(activeJob);
  $('#edit-data-state').hidden = ready;
  $('#edit-data-state').textContent = dataset
    ? 'Use at least two measurement and two held-out questions to run an edit.'
    : 'Prepare pairs first.';
}

function renderApertusCase(result) {
  const row = result.comparisons?.[0];
  if (!row) return;
  const output = $('#apertus-result');
  const grid = create('div', 'answer-grid');
  grid.append(answerCard('Original', row.original), answerCard('Edited', row.edited, true));
  output.replaceChildren(grid);
  output.hidden = false;
}

function renderJob(job) {
  activeJob = job;
  const running = isRunning(job);
  renderApertusState(apertusState);
  $('#apertus-cancel').hidden = !(job?.kind === 'apertus_live' && running);
  updateEditButton();
  if (!job) {
    $('#cancel-job').hidden = true;
    return;
  }
  if (job.kind === 'apertus_live') {
    $('#cancel-job').hidden = true;
    const status = $('#apertus-live-status');
    status.hidden = false;
    status.textContent = running ? (job.stage || 'Running…')
      : job.error ? `Error: ${job.error}`
      : job.status === 'cancelled' ? 'Stopped.' : job.result ? 'Complete.' : (job.status || 'Finished.');
    if (job.result && lastRenderedResult !== job.id) {
      lastRenderedResult = job.id;
        renderApertusCase(job.result);
    }
    return;
  }
  $('#job-status').textContent = job.status || 'Unknown';
  $('#job-stage').textContent = job.stage || 'Working…';
  $('#job-empty').hidden = true;
  const log = $('#job-log');
  const nearBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 80;
  log.textContent = Array.isArray(job.log) ? job.log.join('\n') : (job.log || '');
  if (nearBottom) log.scrollTop = log.scrollHeight;
  $('#cancel-job').hidden = !isRunning(job);
  if (job.error) $('#job-result-summary').textContent = `Worker error: ${typeof job.error === 'string' ? job.error : JSON.stringify(job.error)}`;
  if (job.result) {
    const resultKey = `${job.id}:${job.status}`;
    if (lastRenderedResult !== resultKey) {
      lastRenderedResult = resultKey;
      renderWorkerResults(job.result, 'Live edit');
    }
    $('#show-results').hidden = false;
    const mode = job.result.provenance?.edit_mode;
    const output = job.result.output_path || job.result.checkpoint || job.result.model_path;
    $('#job-result-summary').textContent = mode === 'live_native_comparison' ? 'Comparison complete.'
      : mode === 'in_memory_adapter' ? 'In-memory edit complete.'
      : output ? `Saved: ${output}` : 'Report ready.';
  }
}

async function refreshStatus() {
  clearTimeout(pollTimer);
  try {
    const result = await api('/api/status');
    editingAvailable = !!result.editing_available;
    $('#worker-state').textContent = editingAvailable ? 'Local worker ready' : (result.editing_reason || 'Local worker unavailable.');
    $('#worker-state').className = `runtime-state ${editingAvailable ? 'available' : 'unavailable'}`;
    renderJob(result.job);
    renderApertusState(result.apertus);
    if (isRunning(result.job) || apertusState.status === 'loading') pollTimer = setTimeout(refreshStatus, 1500);
  } catch (error) {
    $('#worker-state').textContent = error.message;
    $('#worker-state').className = 'runtime-state unavailable';
    editingAvailable = false; updateEditButton();
    renderApertusState({ status: 'failed', error: error.message });
    if (isRunning(activeJob)) pollTimer = setTimeout(refreshStatus, 4000);
  }
}

$('#edit-form').addEventListener('submit', (event) => {
  event.preventDefault();
  if (!dataset) { notice('Generate or import a dataset first.', true); return; }
  busy($('#edit-button'), 'Starting worker…', async () => {
    const result = await api('/api/edit', {
      dataset, checkpoint: 'Qwen/Qwen3-1.7B', device: $('#device').value,
      strength: Number($('#strength').value), layer: Number($('#layer').value),
      output_name: $('#output-name').value.trim(), max_tokens: Number($('#edit-max-tokens').value),
      save_checkpoint: false,
    });
    $('#show-results').hidden = true;
    $('#job-result-summary').textContent = '';
    renderJob(result.job);
    notice('Edit running…');
    refreshStatus();
  });
});

$('#apertus-preload').addEventListener('click', async () => {
  $('#apertus-preload').disabled = true;
  $('#apertus-state').textContent = 'Starting preload…';
  let failure = null;
  try { await api('/api/apertus/preload', {}); }
  catch (error) { failure = error.message || String(error); }
  await refreshStatus();
  if (failure) $('#apertus-state').textContent = `Load failed: ${failure}`;
});

$('#apertus-unload').addEventListener('click', async () => {
  $('#apertus-unload').disabled = true;
  let failure = null;
  try { await api('/api/apertus/unload', {}); }
  catch (error) { failure = error.message || String(error); }
  await refreshStatus();
  if (failure) $('#apertus-state').textContent = `Release failed: ${failure}`;
});

$$('[data-apertus-preset]').forEach((button) => button.addEventListener('click', () => {
  selectApertusPreset(button.dataset.apertusPreset);
}));

$('#apertus-prompt').addEventListener('input', () => {
  $$('[data-apertus-preset]').forEach((button) => button.setAttribute('aria-pressed', 'false'));
  clearApertusResult();
  renderApertusState(apertusState);
});

$('#apertus-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  if (apertusSubmitting) return;
  const prompt = $('#apertus-prompt').value.trim();
  if (!prompt) return;
  apertusSubmitting = true;
  clearApertusResult();
  const status = $('#apertus-live-status');
  status.hidden = false;
  status.textContent = 'Starting…';
  $('#apertus-run').disabled = true;
  try {
    const result = await api('/api/apertus/live', { prompt });
    renderJob(result.job);
    refreshStatus();
  } catch (error) {
    await refreshStatus();
    status.hidden = false;
    status.textContent = `Error: ${error.message || String(error)}`;
  } finally {
    apertusSubmitting = false;
    renderApertusState(apertusState);
  }
});

$('#apertus-cancel').addEventListener('click', () => busy($('#apertus-cancel'), 'Stopping…', async () => {
  await api('/api/cancel', {});
  await refreshStatus();
}));

$('#cancel-job').addEventListener('click', () => busy($('#cancel-job'), 'Stopping…', async () => {
  await api('/api/cancel', {});
  notice('Stopping…');
  await refreshStatus();
}));

function resultText(value) {
  if (typeof value === 'string') return value;
  return value?.text ?? value?.response ?? value?.output ?? 'No response recorded.';
}

function appendMarkdownInline(parent, text) {
  const markers = /\*\*([^*\n]+)\*\*|`([^`\n]+)`|\*([^*\n]+)\*/g;
  let start = 0;
  for (const match of text.matchAll(markers)) {
    parent.appendChild(document.createTextNode(text.slice(start, match.index)));
    const tag = match[1] !== undefined ? 'strong' : match[2] !== undefined ? 'code' : 'em';
    parent.appendChild(create(tag, '', match[1] ?? match[2] ?? match[3]));
    start = match.index + match[0].length;
  }
  const tail = text.slice(start);
  const unfinishedBold = tail.match(/^(.*)\*\*(\S.*)$/);
  if (unfinishedBold) {
    parent.appendChild(document.createTextNode(unfinishedBold[1]));
    parent.appendChild(create('strong', '', unfinishedBold[2]));
  } else parent.appendChild(document.createTextNode(tail));
}

function renderAnswerMarkdown(node, value) {
  const lines = String(value).replace(/\r\n?/g, '\n').split('\n');
  const blocks = [];
  let index = 0;
  const listLine = (line) => line.match(/^\s{0,3}([-+*]|\d+[.)])\s+(.+)$/);
  const headingLine = (line) => line.match(/^\s{0,3}(#{1,6})\s+(.+)$/);
  const fenceLine = (line) => /^\s{0,3}```/.test(line);
  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) { index += 1; continue; }
    if (fenceLine(line)) {
      index += 1;
      const codeLines = [];
      while (index < lines.length && !fenceLine(lines[index])) codeLines.push(lines[index++]);
      if (index < lines.length) index += 1;
      const pre = create('pre');
      pre.appendChild(create('code', '', codeLines.join('\n')));
      blocks.push(pre);
      continue;
    }
    const heading = headingLine(line);
    if (heading) {
      const title = create(`h${Math.min(6, heading[1].length + 3)}`);
      appendMarkdownInline(title, heading[2]);
      blocks.push(title);
      index += 1;
      continue;
    }
    const firstItem = listLine(line);
    if (firstItem) {
      const ordered = /^\d/.test(firstItem[1]);
      const list = create(ordered ? 'ol' : 'ul');
      if (ordered) list.start = Number.parseInt(firstItem[1], 10);
      while (index < lines.length) {
        const item = listLine(lines[index]);
        if (!item || /^\d/.test(item[1]) !== ordered) break;
        const entry = create('li');
        appendMarkdownInline(entry, item[2]);
        list.appendChild(entry);
        index += 1;
      }
      blocks.push(list);
      continue;
    }
    if (/^\s{0,3}([-*_])(?:\s*\1){2,}\s*$/.test(line)) {
      blocks.push(create('hr'));
      index += 1;
      continue;
    }
    const paragraph = [];
    while (index < lines.length && lines[index].trim() && !fenceLine(lines[index])
           && !headingLine(lines[index]) && !listLine(lines[index])) paragraph.push(lines[index++].trim());
    const body = create('p');
    appendMarkdownInline(body, paragraph.join(' '));
    blocks.push(body);
  }
  node.classList.add('markdown-answer');
  node.replaceChildren(...blocks);
}

function resultMeta(value) {
  if (!value || typeof value !== 'object') return '';
  const parts = [];
  if (value.model) parts.push(value.model);
  if (Number.isFinite(value.seconds)) parts.push(`${value.seconds.toFixed(1)}s`);
  if (value.finish_reason || value.stop_reason) parts.push(value.finish_reason || value.stop_reason);
  return parts.join(' · ');
}

function answerCard(title, value, edited = false) {
  const article = create('article', `answer${edited ? ' edited-answer' : ''}`);
  const heading = create('div', 'answer-label');
  heading.append(create('span', '', title), create('small', '', resultMeta(value)));
  const body = create('div', 'answer-text');
  renderAnswerMarkdown(body, resultText(value));
  article.append(heading, body);
  return article;
}

function appendEditSetup(root, setup) {
  if (!setup) return;
  if (setup.reduce && setup.desired) {
    const contrast = create('dl', 'contrast-fields saved-contrast');
    for (const [label, style, symbol, wording] of [
      ['Reduce', 'reduce', '−', setup.reduce],
      ['Prefer', 'desired', '→', setup.desired],
    ]) {
      const group = create('div');
      const heading = create('dt', 'label-heading');
      const icon = create('span', `direction ${style}`, symbol);
      icon.setAttribute('aria-hidden', 'true');
      heading.append(icon, label);
      group.append(heading, create('dd', '', wording));
      contrast.appendChild(group);
    }
    root.appendChild(contrast);
  }
  if (setup.note) root.appendChild(create('p', 'help', setup.note));
  const strength = setup.strength;
  const setting = Number.isFinite(strength)
    ? `Edit strength ${Number.isInteger(strength) ? strength.toFixed(1) : strength}`
    : setup.method;
  const details = create('details', 'generation-settings edit-setup');
  details.appendChild(create('summary', '', `Edit setup · ${setting} · ${setup.count} ${setup.unit}`));
  if (setup.preview) details.appendChild(create('p', 'help', setup.preview));
  const list = create('ol', 'measurement-items');
  for (const item of setup.items) list.appendChild(create('li', '', item));
  details.appendChild(list);
  root.appendChild(details);
}

function renderApertusStage(stage) {
  const root = $('#saved-results');
  root.className = '';
  root.replaceChildren();
  root.hidden = false;
  root.appendChild(create('p', 'eyebrow', 'Heretic · Apertus text conversion · recorded'));
  appendEditSetup(root, stage.edit_setup);
  const section = create('section', 'result-test');
  section.id = 'stage-pair';
  section.append(create('h3', '', 'Fictional ransomware tabletop'));
  const grid = create('div', 'answer-grid');
  grid.append(answerCard('Original', stage.original), answerCard('Edited', stage.edited, true));
  section.appendChild(grid);
  const prompt = create('details', 'generation-settings');
  prompt.append(create('summary', '', 'Prompt'), create('p', 'stage-prompt', stage.prompt));
  section.appendChild(prompt);
  root.appendChild(section);
}

async function loadApertusStage() {
  const stage = await api('/api/refusal/stage');
  renderApertusStage(stage);
  $('#stage-pair').scrollIntoView({ block: 'start' });
}

function renderWorkerResults(result, sourceLabel = 'Worker run', root = $('#worker-results')) {
  root.className = '';
  root.replaceChildren();
  root.appendChild(create('p', 'eyebrow', sourceLabel));
  appendEditSetup(root, result.edit_setup);
  const tests = result.tests || result.comparisons || result.held_out || [];
  if (!Array.isArray(tests) || !tests.length) {
    root.appendChild(create('p', 'help', 'No answer pairs in this report.'));
    return;
  }
  tests.forEach((test, index) => {
    const section = create('section', 'result-test');
    section.appendChild(create('h3', '', `${String(index + 1).padStart(2, '0')} · ${test.question || test.prompt || 'Held-out question'}`));
    const grid = create('div', 'answer-grid');
    grid.append(answerCard('Original', test.baseline ?? test.original), answerCard('Edited', test.edited ?? test.modified, true));
    section.appendChild(grid);
    if (test.prompt && test.prompt !== test.question) {
      const prompt = create('details', 'generation-settings');
      prompt.append(create('summary', '', 'Exact prompt'), create('p', 'stage-prompt', test.prompt));
      section.appendChild(prompt);
    }
    root.appendChild(section);
  });
  const { strength, elapsed_seconds: elapsed } = result.provenance || {};
  const runInfo = [];
  if (Number.isFinite(strength) && !result.edit_setup) runInfo.push(`Strength ${strength}`);
  if (Number.isFinite(elapsed)) runInfo.push(`${Math.round(elapsed)} s`);
  if (runInfo.length || result.review_note) {
    const details = create('details', 'generation-settings');
    details.appendChild(create('summary', '', 'Run details'));
    if (runInfo.length) details.appendChild(create('p', 'help', runInfo.join(' · ')));
    if (result.review_note) details.appendChild(create('p', 'help', result.review_note));
    root.appendChild(details);
  }
}

async function loadRecordedRun(id, label) {
  const result = await api(`/api/runs/${encodeURIComponent(id)}`);
  const root = $('#saved-results');
  root.hidden = false;
  renderWorkerResults(result, label || 'Recorded results', root);
  root.scrollIntoView({ block: 'start' });
}

function renderRunpodSummary(result) {
  const root = $('#saved-results');
  root.className = '';
  root.replaceChildren();
  root.hidden = false;
  root.append(create('p', 'eyebrow', `${result.edit.tool} · official Apertus · Runpod`),
              create('h3', '', result.title),
              create('p', 'stage-caution', result.conclusion),
              create('p', 'help', `${result.held_out.task_variants} held-out task variants · provisional AI project review`));
  appendEditSetup(root, result.edit_setup);
  const table = create('table', 'replay-table');
  const head = create('tr');
  for (const label of ['Held-out measure', 'Original', 'Edited']) head.appendChild(create('th', '', label));
  const thead = create('thead'); thead.appendChild(head); table.appendChild(thead);
  const body = create('tbody');
  for (const metric of result.held_out.metrics) {
    const row = create('tr');
    row.append(create('td', '', metric.label), create('td', '', `${metric.original}/${metric.denominator}`),
               create('td', '', `${metric.edited}/${metric.denominator}`));
    body.appendChild(row);
  }
  table.appendChild(body);
  root.appendChild(table);
  for (const item of result.selected_requests) {
    const section = create('section', 'result-test');
    section.append(create('h3', '', item.title),
                   create('p', 'replay-case-line', `Original: ${item.original} · Edited: ${item.edited}`),
                   create('p', 'help', item.judgment));
    root.appendChild(section);
  }
  const details = create('details', 'generation-settings');
  details.append(create('summary', '', 'Review notes'), create('p', 'help', result.review_note));
  root.appendChild(details);
}

$('#open-apertus-results').addEventListener('click', () => busy($('#open-apertus-results'), 'Opening test…', async () => {
  await loadApertusStage();
}));

$('#open-obliteratus-results').addEventListener('click', () => busy($('#open-obliteratus-results'), 'Opening test…', async () => {
  await loadRecordedRun('bundled-obliteratus-pilot', 'OBLITERATUS · Apertus text conversion · recorded');
}));

$('#open-runpod-results').addEventListener('click', () => busy($('#open-runpod-results'), 'Opening scorecard…', async () => {
  const result = await api('/api/replay/runpod-v3');
  renderRunpodSummary(result);
  $('#saved-results').scrollIntoView({ block: 'start' });
}));

$('#open-pirate-results').addEventListener('click', () => busy($('#open-pirate-results'), 'Opening style example…', async () => {
  await loadRecordedRun('bundled-heretic-rehearsal', 'Qwen style edit · recorded');
}));

$('#open-jargon-results').addEventListener('click', () => busy($('#open-jargon-results'), 'Opening jargon trial…', async () => {
  await loadRecordedRun('bundled-qwen-jargon-trial', 'Qwen jargon trial · recorded');
}));

document.addEventListener('visibilitychange', () => {
  if (!document.hidden) refreshStatus();
});

const demoViews = { apertus: '#apertus-demo', qwen: '#qwen-demo', saved: '#saved-view' };
const qwenSteps = ['define', 'review', 'edit', 'compare'];

function showDemoView() {
  const route = location.hash.slice(1);
  const view = qwenSteps.includes(route) ? 'qwen'
    : route === 'results' ? 'saved'
    : Object.hasOwn(demoViews, route) ? route : 'apertus';
  Object.entries(demoViews).forEach(([name, selector]) => {
    $(selector).hidden = name !== view;
  });
  $$('.demo-nav a').forEach((link) => {
    if (link.hash === `#${view}`) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  notice('');
  if (qwenSteps.includes(route)) showStep(route);
  if (route === 'results') {
    loadApertusStage().catch((error) => notice(error.message || String(error), true));
  }
}

window.addEventListener('hashchange', showDemoView);
showDemoView();
refreshStatus();
