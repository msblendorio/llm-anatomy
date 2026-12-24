'use strict';
// interface language: the one chosen with the button, otherwise the browser's. tx(Italian, English) picks the text
const LANG = localStorage.getItem('lang') || (navigator.language.startsWith('it') ? 'it' : 'en');
const tx = (it, en) => LANG === 'it' ? it : en;
const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const visibleText = s => String(s).replace(/ /g, '·').replace(/\n/g, '↵').replace(/\t/g, '⇥').replace(/\r/g, '␍') || '∅';
const num = (x, d = 2) => x == null ? '–' : Number(x).toLocaleString(tx('it-IT', 'en-US'), { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = x => x == null ? '–' : x > 0 && x < 1e-4 ? tx('<0,01%', '<0.01%') : num(x * 100) + '%';
const rankLabel = n => tx(num(n, 0) + '°', '#' + num(n, 0));
const vector = o => { const b = Uint8Array.from(atob(o.b), c => c.charCodeAt(0)); return new Float32Array(b.buffer); };

const BASE = { temp: 1, top_k: 0, top_p: 1, min_p: 0.05, rep: 1, seed: 42 };
const KNOBS = [
  ['temp', tx('Temperatura', 'Temperature'), 0, 2, .05, tx('Divide i logit: bassa = distribuzione appuntita, alta = piatta. 0 = sempre il primo.', 'Divides the logits: low = peaked distribution, high = flat. 0 = always the top token.')],
  ['top_k', 'Top-k', 0, 200, 1, tx('Tiene solo i k token più probabili. 0 = spento.', 'Keeps only the k most likely tokens. 0 = off.')],
  ['top_p', 'Top-p', 0, 1, .01, tx('Tiene i primi token finché la loro somma arriva a p. 1 = spento.', 'Keeps the top tokens until their sum reaches p. 1 = off.')],
  ['min_p', 'Min-p', 0, 1, .005, tx('Tiene i token con almeno questa frazione della probabilità del primo. 0 = spento.', 'Keeps tokens with at least this fraction of the top token\'s probability. 0 = off.')],
  ['rep', tx('Penalità di ripetizione', 'Repetition penalty'), 1, 2, .05, tx('Abbassa i logit dei token comparsi negli ultimi 64. 1 = spenta.', 'Lowers the logits of tokens seen in the last 64. 1 = off.')],
  ['seed', tx('Seme', 'Seed'), 0, 9999, 1, tx('Stesso seme e stessi parametri = stesso testo.', 'Same seed and same settings = same text.')],
];
const ROUTE_TABS = [['architecture', tx('Architettura', 'Architecture')], ['attention', 'Attention Q·K·V'], ['block', tx('Blocco transformer', 'Transformer block')], ['router', tx('Router degli esperti', 'Expert router')], ['layer', tx('Tutti i layer', 'All layers')], ['next', tx('Prossimo token', 'Next token')], ['sampling', tx('Algoritmi di sampling', 'Sampling algorithms')]];
const TEST_TABS = [['decision', tx('Decisione', 'Decision')], ['similarity', tx('Somiglianza', 'Similarity')], ['experiments', tx('Spegni pezzi', 'Switch parts off')], ['knowledge', tx('Che cosa sa', 'What it knows')], ['efficiency', tx('Efficienza', 'Efficiency')], ['exercises', tx('Esercizi', 'Exercises')]];
const S = { models: [], model: null, xray: false, mode: 'direct', question: tx('Scrivi un racconto breve di qualità letteraria', 'Write a short story of literary quality'),
  answer: tx('La vecchia casa del faro', 'The old lighthouse'), ids: null, conf: { ...BASE }, tab: 'architecture', layer: 0, head: 0, pos: null,
  disabled: new Set(), data: null, vocab: [], vocabOf: null, cont: [], search: '', filter: 'all', n: 4, max: 64 };
let runId = 0, viewRunId = 0, busy = false, stop = null, // busy = S.data does not match the text yet
   timer = null, animation = null;

async function api(route, body) {
  let r;
  try {
    r = await fetch('/api/' + route, body === undefined ? { headers: { 'X-Lang': LANG } } : { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Lang': LANG }, body: JSON.stringify(body) });
  } catch { throw new Error(tx('Il server di LLM Anatomy non risponde: chiudilo e riavvialo.', 'The LLM Anatomy server is not responding: close it and start it again.')); }
  const d = await r.json();
  if (d.error) throw new Error(d.error);
  return d;
}
async function stream(route, body, onEvent, signal) {
  const r = await fetch('/api/' + route, { method: 'POST', signal: signal, headers: { 'Content-Type': 'application/json', 'X-Lang': LANG }, body: JSON.stringify(body) });
  const reader = r.body.getReader(), dec = new TextDecoder();
  let pending = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    pending += dec.decode(value, { stream: true });
    const rows = pending.split('\n'); pending = rows.pop();
    for (const x of rows) if (x) { const e = JSON.parse(x); if (e.error) throw new Error(e.error); onEvent(e); }
  }
}
const warn = t => { const a = $('#warning'); a.hidden = !t; a.innerHTML = t || ''; };
const request = extra => ({ model: S.model, xray: S.xray, mode: S.mode, question: S.question, answer: S.answer,
  answer_ids: S.ids, disabled: [...S.disabled], ...extra });
const tokenName = i => S.vocab[i] ?? '#' + i;

/* ---------- sampling: same logic as engine/sampling.py ---------- */
function apply_filters(logit, c, recent) {
  const n = logit.length, x = Float64Array.from(logit), r = c.rep || 1;
  if (r !== 1) for (const i of new Set(recent)) x[i] = x[i] > 0 ? x[i] / r : x[i] * r;
  const memo = apply_filters.memo ??= new WeakMap(); // without the penalty the ranking never changes: sort only once
  let ranked = r === 1 && memo.get(logit);
  if (!ranked) { ranked = Uint32Array.from(x.keys()).sort((a, b) => x[b] - x[a] || a - b); if (r === 1) memo.set(logit, ranked); }
  const p = new Float64Array(n), t = c.temp <= 0 ? 1 : c.temp, m = x[ranked[0]];
  let sum = 0;
  for (let j = 0; j < n; j++) sum += p[j] = Math.exp((x[ranked[j]] - m) / t); // p is in ranking order
  for (let j = 0; j < n; j++) p[j] /= sum;
  let keep = c.temp <= 0 ? 1 : c.top_k > 0 ? Math.min(c.top_k, n) : n;
  if (c.temp > 0) {
    if (c.top_p < 1) {
      let total = 0; for (let j = 0; j < keep; j++) total += p[j];
      let cum = 0, j = 0; while (j < keep && (cum += p[j] / total) < c.top_p) j++;
      keep = Math.min(j + 1, keep);
    }
    let j = 1; while (j < keep && p[j] >= c.min_p * p[0]) j++;
    keep = j;
  }
  let mass = 0; for (let j = 0; j < keep; j++) mass += p[j];
  return { ranked, p, keep, mass, x };
}
if (typeof module !== 'undefined') module.exports = { apply_filters };

/* ---------- refresh ---------- */
function soon(ms = 350) { ++runId; busy = true; clearTimeout(timer); timer = setTimeout(refresh, ms); }
async function refresh() {
  clearTimeout(timer);
  if (!S.model) return;
  const myRun = ++runId, hadIds = !!S.ids;
  busy = true; setStatus(tx('Calcolo…', 'Computing…'));
  try {
    if (S.leaving) { // free the memory first, then load the new model
      const x = S.leaving; S.leaving = null;
      await api('release', x).catch(() => {});
      if (myRun !== runId) return;
    }
    let d;
    if (S.xray) {
      const r = await api('step', request());
      if (myRun !== runId) return;
      if (S.vocabOf !== S.model) { const v = await api('vocabulary'); if (myRun !== runId) return; S.vocab = v.token; S.vocabOf = v.name; }
      d = { ...r, logit: vector(r.logit), base: r.base && vector(r.base) };
      S.ids = r.ids.slice(r.n_pre);
      if (hadIds && !stop) setAnswer(r.text, S.ids); // one emoji can span several tokens: the server puts it back together
      if (S.pos != null && S.pos >= r.ids.length) S.pos = null;
      S.layer = Math.min(S.layer, r.card.L - 1); S.head = Math.min(S.head, r.card.H - 1);
      warn(embedding() ? tx(`<b>${esc(S.model)}</b> trasforma un testo in un vettore, non scrive. <button class="link" data-go="similarity">Provalo nella scheda Somiglianza</button>. Le schede sulle previsioni sono nascoste.`, `<b>${esc(S.model)}</b> turns a text into a vector, it does not write. <button class="link" data-go="similarity">Try it in the Similarity tab</button>. The prediction tabs are hidden.`) : r.card.warning && esc(r.card.warning));
    } else if (decision() || embedding()) {
      d = { ids: null, logit: new Float32Array(0) };
      warn(embedding() ? tx(`<b>${esc(S.model)}</b> trasforma un testo in un vettore, non scrive. <button class="link" data-go="similarity">Provalo nella scheda Somiglianza</button>. Le schede sulle previsioni sono nascoste.`, `<b>${esc(S.model)}</b> turns a text into a vector, it does not write. <button class="link" data-go="similarity">Try it in the Similarity tab</button>. The prediction tabs are hidden.`) : tx(`<b>${esc(S.model)}</b> non scrive: gli dai un testo e delle opzioni, e dà la probabilità di ciascuna. <button class="link" data-go="decision">Provalo nella scheda Decisione</button>. Le schede sulle previsioni sono nascoste.`, `<b>${esc(S.model)}</b> does not write: you give it a text and some options, and it gives the probability of each. <button class="link" data-go="decision">Try it in the Decision tab</button>. The prediction tabs are hidden.`));
    } else {
      const r = await api('top20', request());
      if (myRun !== runId) return;
      d = { ids: null, ms: r.ms, logit: Float32Array.from(r.top_tokens, x => x[1]), names: r.top_tokens.map(x => x[0]) };
      warn('');
    }
    S.data = d;
  } catch (e) {
    if (myRun !== runId) return;
    S.data = null; warn(esc(e.message));
  }
  busy = false; S.opening = null;
  setStatus(S.data?.ms ? tx(`ultimo calcolo ${num(S.data.ms, 0)} ms`, `last run ${num(S.data.ms, 0)} ms`) : ''); renderTop(); render();
}
const setStatus = t => { $('#status').textContent = t; };

function renderTop() {
  const d = S.data, c = d?.card;
  $('#card').textContent = c ? `${c.arch} · ${tx(`${c.L} layer · ${c.H} head · d=`, `${c.L} layers · ${c.H} heads · d=`)}${c.d} · ${c.quant}` : S.model && !S.xray ? embedding() ? tx('modello di embedding, via Ollama', 'embedding model, via Ollama') : decision() ? tx('modello decisionale, via Ollama', 'decision model, via Ollama') : tx('struttura e previsioni, via Ollama', 'structure and predictions, via Ollama') : '';
  const free = S.mode === 'free';
  $('#lbl-question').textContent = free ? tx('Testo da continuare', 'Text to continue') : tx('Domanda', 'Question');
  $('#lbl-answer').textContent = free ? tx('Continuazione fin qui', 'Continuation so far') : tx('Risposta fin qui', 'Answer so far');
  $('#mode option[value=think]').disabled = !(S.xray && (!c || c.think));
  $('#note-mode').textContent = free ? tx('Il testo entra così com\'è, senza marcatori di chat.', 'The text goes in as it is, without chat markers.')
    : S.mode === 'think' ? tx('Il modello ragiona prima di rispondere: i primi token sono il suo ragionamento.', 'The model reasons before answering: the first tokens are its reasoning.')
      : c?.think ? tx('Il ragionamento viene chiuso subito, con un blocco <think></think> vuoto prima del tuo testo.', 'Reasoning is closed at once, with an empty <think></think> block before your text.') : tx('La domanda viene avvolta nei marcatori di chat del modello.', 'The question is wrapped in the model\'s chat markers.');
  $('#undo').disabled = !(S.ids ? S.ids.length : S.answer);
  $('#draw-one').parentElement.hidden = embedding() || decision();
  $('#draw-one').disabled = !!stop || !d?.logit.length; $('#autorun').disabled = !stop && !d?.logit.length;
  $('#prompt').hidden = !d?.ids;
  if (d?.ids) {
    $('#n-token').textContent = num(d.ids.length, 0);
    $('#token').innerHTML = d.ids.map((i, k) => `${tx(`<span title="posizione ${k} · #${i}">`, `<span title="position ${k} · #${i}">`)}${esc(visibleText(tokenName(i)))}</span>`).join('');
  }
}
function setAnswer(text, ids) { S.answer = text; S.ids = ids; $('#answer').value = text; }
function addToken(j) { // j = index in the current distribution
  const d = S.data;
  if (S.xray) S.ids = [...S.ids, j]; else S.answer += d.names[j];
  if (S.xray) S.answer = textOf(S.ids);
  $('#answer').value = S.answer;
  refresh();
}
const textOf = ids => ids.map(tokenName).join('');
function draw() {
  const d = S.data; if (!d || busy) return;
  const f = apply_filters(d.logit, S.conf, (d.ids || []).slice(-64));
  let u = Math.random() * f.mass, j = 0;
  while (j < f.keep - 1 && (u -= f.p[j]) > 0) j++;
  addToken(f.ranked[j]);
}

/* ---------- token popup ---------- */
function showPop(html, el) {
  const p = $('#pop'), r = el.getBoundingClientRect();
  p.innerHTML = html; p.hidden = false;
  const h = p.offsetHeight, w = p.offsetWidth;
  p.style.left = Math.max(8, Math.min(r.left + r.width / 2 - w / 2, innerWidth - w - 8)) + 'px';
  p.style.top = (r.top - h - 8 > 8 ? r.top - h - 8 : r.bottom + 8) + 'px';
}
const hidePop = () => { $('#pop').hidden = true; };
function popToken(g) {
  const v = (r, t, p, sc) => `<div class="v${sc ? ' sc' : ''}"><span>${r ?? '>20'}</span><span>${esc(visibleText(t))}</span><span>${pct(p)}</span></div>`;
  let h = `<b>${g.rank === 1 ? tx('Il più probabile', 'Most likely') : g.rank ? tx(g.rank + '° più probabile', '#' + g.rank + ' most likely') : tx('Oltre il 20° posto', 'Outside the top 20')}</b>`;
  h += g.top_tokens.map(([t, p], i) => v(i + 1, t, p, i + 1 === g.rank)).join('');
  if (!g.rank || g.rank > g.top_tokens.length) h += v(g.rank, g.t, g.p, true);
  return h + `<div class="note">${tx(`Prima dei filtri · temperatura `, `Before the filters · temperature `)}${num(g.temp, 2)}${g.ms ? ` · ${num(g.ms, 0)} ms` : ''}</div>`;
}

/* ---------- views ---------- */
// embedding models do not predict tokens: the prediction tabs make no sense
const PREDICTION_TABS = ['layer', 'next', 'sampling', 'experiments', 'knowledge', 'efficiency'];
const embedding = () => !!S.models?.find(x => x.name === S.model)?.embedding;
const decision = () => !!S.models?.find(x => x.name === S.model)?.decision; // chooses among given options, with an API of its own
const experts = () => S.xray && !!S.models?.find(x => x.name === S.model)?.experts; // MoE with visible internals
const isVisible = k => k === 'router' ? experts() : k === 'decision' ? decision() : k === 'similarity' ? embedding() : !(embedding() || decision()) || !PREDICTION_TABS.includes(k);
const VIEWS = {};
function render() {
  clearInterval(animation); animation = null; hidePop();
  if (!isVisible(S.tab)) S.tab = 'architecture';
  $('#question').closest('section').hidden = noModel() || embedding() && !S.xray || decision() || S.tab === 'similarity'; // boxes not needed here
  const entries = l => l.filter(x => isVisible(x[0])).map(([k, t]) => `<button role="tab" data-s="${k}" aria-selected="${S.tab === k}">${t}</button>`).join('');
  const focused = document.activeElement?.dataset.s;
  $('#tabs').innerHTML = `<div class="route"><p class="gr">${tx(`Il percorso di un token`, `A token's journey`)}</p>${entries(ROUTE_TABS)}</div><div><p class="gr">${tx(`Mettilo alla prova`, `Put it to the test`)}</p>${entries(TEST_TABS)}</div>`;
  if (focused) $(`[data-s="${focused}"]`).focus({ preventScroll: true });
  const sb = $('#disabled-bar');
  sb.hidden = !S.disabled.size;
  sb.innerHTML = `${tx(`Pezzi spenti: `, `Parts switched off: `)}<b>${[...S.disabled].map(disabledLabel).join(', ')}</b>${tx(`. Tutte le schede mostrano il modello modificato. `, `. Every tab shows the modified model. `)}<button class="link" id="enable-all">${tx(`Riaccendi tutto`, `Switch all back on`)}</button>`;
  const v = $('#view'); v.dataset.sch = S.tab;
  if (noModel()) return welcome(v);
  if (S.opening && S.tab !== 'exercises') {
    const x = S.models.find(m => m.name === S.model);
    v.innerHTML = `<h2>${tx(`Carico ${esc(S.model)}…</h2>`, `Loading ${esc(S.model)}…</h2>`)}<p>${tx(`${S.xray ? 'LLM Anatomy apre' : 'Ollama carica in memoria'} ${num(x.gb, 1)} GB di pesi: `, `${S.xray ? 'LLM Anatomy is opening' : 'Ollama is loading into memory'} ${num(x.gb, 1)} GB of weights: `)}<b id="seconds">0 s</b>.${x.gb > 15 ? tx(' Con un modello così grande possono volerci decine di secondi.', ' With a model this large it can take tens of seconds.') : ''}</p>`;
    return;
  }
  if (['layer', 'attention', 'block', 'router', 'experiments'].includes(S.tab) && S.model && !S.xray) return needsXray(v);
  if (!S.data && !['exercises', 'knowledge', 'efficiency', 'decision', 'similarity'].includes(S.tab)) { v.innerHTML = tx('<p class="note">In attesa del modello…</p>', '<p class="note">Waiting for the model…</p>'); return; }
  VIEWS[S.tab](v);
}
const disabledLabel = k => { const [l, p] = k.split('.'); return `layer ${l} ${p === 'mlp' ? experts() ? tx('esperti', 'experts') : 'MLP' : p === 'attn' ? 'attention' : 'head ' + p.slice(1)}`; };

// first start: Ollama is missing or closed (S.offline = the error), or it has no models yet
const noModel = () => !S.model && !!(S.offline || S.modelsSignature);
function welcome(v) {
  v.innerHTML = S.offline ? `<h2>${tx('Per cominciare serve Ollama', 'To begin you need Ollama')}</h2>
    <p>${tx('Ollama è un programma gratuito che scarica i modelli e li fa funzionare sul tuo computer. LLM Anatomy apre quei modelli e ti mostra come sono fatti.', 'Ollama is a free program that downloads models and runs them on your computer. LLM Anatomy opens those models and shows you how they are made.')}</p>
    <ol><li>${tx('Se non ce l\'hai, scaricalo da', 'If you do not have it, download it from')} <a href="https://ollama.com/download" target="_blank" rel="noopener">ollama.com/download</a>.</li>
    <li>${tx('Aprilo: questa pagina va avanti da sola entro pochi secondi.', 'Open it: this page moves on by itself within a few seconds.')}</li></ol>
    <p class="note">${esc(S.offline)}</p>`
    : `<h2>${tx('Scarica il primo modello', 'Download your first model')}</h2>
    <p>${tx('Ollama è pronto, ma non ha ancora modelli. Scegline uno: si apre da solo appena è scaricato. Il primo è il più adatto per iniziare: è piccolo e mostra tutti i suoi calcoli.', 'Ollama is ready, but it has no models yet. Choose one: it opens by itself as soon as it is downloaded. The first is the best to start with: it is small and shows all of its computations.')}</p>
    <div class="row">${downloadButtons(true)}</div><p id="downloading" class="note" role="status"></p>`;
}
const downloadButtons = first => S.suggested.filter(c => !S.models.some(x => x.name === c[0])).map((c, i) => `<button ${first && !i ? 'class="primary" ' : ''}data-download="${c[0]}">${c[0]} · ${tx(c[1], c[1].replace(',', '.'))}</button>`).join('');

function needsXray(v) {
  const m = S.models.find(x => x.name === S.model), ready = S.models.filter(x => x.xray);
  v.innerHTML = `${S.data ? `<h2>${esc(S.model)}${decision() || embedding() ? '' : tx(' è caricato in Ollama e pronto', ' is loaded in Ollama and ready')}</h2>
    <p>${tx(`Con questo modello puoi usare:`, `With this model you can use:`)}</p><div class="row">${[['architecture', tx('Architettura', 'Architecture')], ['next', tx('Prossimo token', 'Next token')], ['sampling', tx('Algoritmi di sampling', 'Sampling algorithms')], ['knowledge', tx('Che cosa sa', 'What it knows')], ['decision', tx('Decisione', 'Decision')], ['similarity', tx('Somiglianza', 'Similarity')]].filter(x => isVisible(x[0])).map(([k, t]) => `<button class="primary" data-go="${k}">${t}</button>`).join('')}</div>
    <div id="how"></div><h3>${tx(`Perché qui non ci sono i valori calcolati`, `Why there are no computed values here`)}</h3>` : tx('<h2>Questa scheda ha bisogno dei pesi del modello</h2>', '<h2>This tab needs the model\'s weights</h2>')}
    <p>${tx(`Ollama restituisce solo i token più probabili, non quello che succede dentro. Per vedere Q, K, V LLM Anatomy apre il file dei pesi con un motore suo, che conosce i transformer classici: Llama, Mistral, SmolLM, Qwen 2 e 3, Gemma 3, Granite a esperti.`, `Ollama returns only the most likely tokens, not what happens inside. To show Q, K, V, LLM Anatomy opens the weights file with an engine of its own, which knows the classic transformers: Llama, Mistral, SmolLM, Qwen 2 and 3, Gemma 3, Granite MoE.`)}</p>
    ${m ? `<p><b>${esc(m.name)}</b>: ${esc(m.reason || '')}.</p>` : ''}
    ${ready.length ? `<h3>${tx(`Pronti sul tuo computer`, `Ready on your computer`)}</h3><div class="row">${ready.map(x => `<button data-use="${esc(x.name)}">${esc(x.name)}${x.embedding ? ' (embedding)' : ''}</button>`).join('')}</div>` : ''}
    <h3>${tx(`Da scaricare con Ollama`, `To download with Ollama`)}</h3><p class="note">${tx(`Bastano modelli piccoli: il meccanismo è lo stesso dei grandi.`, `Small models are enough: the mechanism is the same as in large ones.`)}</p>
    <div class="row">${downloadButtons()}</div><p id="downloading" class="note"></p>`;
  const nm = S.model, sc = S.tab; // the real structure can be shown anyway
  if (S.data) structureOf(nm).then(s => {
    const el = $('#how'); if (!el || S.model !== nm || S.tab !== sc) return;
    const which = [...kindsOf(s, 'mix'), ...(sc === 'attention' ? [] : kindsOf(s, 'ffn'))];
    el.innerHTML = `<h3>${sc === 'attention' ? tx('Che attention usa', 'Which attention it uses') : tx('Com\'è fatto dentro', 'What is inside')}</h3>${blockStrip(s, false)}<div style="margin:12px 0 0 -46px">${which.map(k => kindCard(s, k) + (sc === 'attention' ? `<div class="scx" style="margin:8px 0 18px 46px">${insideMix(s, s.blocks.find(b => b.mix === k))}</div>` : '')).join('')}</div>${sc === 'attention' ? '' : `<ul>${blockNotes(s).map(x => `<li>${x}</li>`).join('')}</ul>`}`;
  }).catch(() => {});
}

/* ---------- architecture: read from the model files (engine/structure.py), same code for every model ---------- */
S.structures = {};
const mil = x => x >= 1e9 ? num(x / 1e9, 1) + tx(' miliardi', ' billion') : x >= 1e6 ? num(x / 1e6, 0) + tx(' milioni', ' million') : num(x, 0), shape = (...x) => x.map(y => num(y, 0)).join(' × ');
const KINDS = { full: ['A', tx('Attention completa', 'Full attention'), 'att'], window: ['F', tx('Attention a finestra', 'Sliding-window attention'), 'win'], linear: ['L', tx('Attention lineare', 'Linear attention'), 'lin'], ssm: ['S', 'State space (Mamba)', 'lin'], mlp: ['M', 'MLP', 'mlp'], experts: ['E', tx('Esperti (MoE)', 'Experts (MoE)'), 'exp'] };
const UNKNOWN = ['?', tx('Tipo non riconosciuto', 'Unrecognized type'), 'norm'];
async function structureOf(m) { return S.structures[m] ??= await api('structure', { model: m }); }
const kindsOf = (s, k) => [...new Set(s.blocks.map(b => b[k]))].filter(Boolean);
const layerRanges = b => { // 0, 1, 2, 4 -> "0-2, 4"
  const n = b.map(x => x.layers[0]), g = []; for (const x of n) g.length && g.at(-1)[1] === x - 1 ? g.at(-1)[1] = x : g.push([x, x]);
  return g.length > 9 ? '' : g.map(([a, z]) => a === z ? a : `${a}-${z}`).join(', ');
};
function blockStrip(s, clickable) {
  const cell = b => { const ib = s.blocks.indexOf(b); const [l, t, c] = KINDS[b.mix] || UNKNOWN, [l2, t2, c2] = KINDS[b.ffn] || ['', '', '']; const name = tx(`layer ${b.layers.join(' e ')}: ${t}${t2 ? ' + ' + t2 : ''} · ${mil(b.par)} parametri${b.memory ? ' · memoria di n-grammi' : ''}`, `layer ${b.layers.join(' and ')}: ${t}${t2 ? ' + ' + t2 : ''} · ${mil(b.par)} parameters${b.memory ? ' · n-gram memory' : ''}`);
    return `<${clickable ? `button data-block="${ib}"` : 'span'} class="cell" title="${name}" aria-label="${name}"><i class="p-${c}">${l}</i>${t2 ? `<i class="p-${c2}">${l2}</i>` : '<i class="empty"></i>'}<small>${b.layers[0]}</small></${clickable ? 'button' : 'span'}>`; };
  const g = s.loop, inside = b => g && b.layers[0] >= g.from && b.layers[0] <= g.to, piece = f => s.blocks.filter(f).map(cell).join('');
  const used = [...kindsOf(s, 'mix'), ...kindsOf(s, 'ffn')];
  return `<div class="legend">${used.map(k => `<span><i class="p-${KINDS[k][2]}">${KINDS[k][0]}</i>${KINDS[k][1]}: ${s.blocks.filter(b => b.mix === k || b.ffn === k).length}</span>`).join('')}${s.blocks.some(b => !b.mix) ? `<span><i class="p-norm">?</i>${UNKNOWN[1]}</span>` : ''}</div>
    <div class="scx"><div class="strip">${g ? piece(b => b.layers[0] < g.from) + `<div class="loop"><b>${tx(`× ${g.times} volte`, `× ${g.times} times`)}</b><div class="strip">${piece(inside)}</div></div>` + piece(b => b.layers[0] > g.to) : piece(() => true)}</div></div>`;
}
const stage = (p, t, rightText, text) => `<div class="stage p-${p} ${p === 'res' ? 'res' : ''}"><div class="header"><b>${t}</b><span class="mono muted">${rightText}</span></div>${text}</div>`;
function kindCard(s, k) {
  const b = s.blocks.filter(x => x.mix === k || x.ffn === k), which = layerRanges(b), where = b.length === s.blocks.length ? tx('in tutti i blocchi', 'in every block') : tx(`in ${b.length} blocchi su ${s.blocks.length}${which ? ` (layer ${which})` : ''}`, `in ${b.length} of ${s.blocks.length} blocks${which ? ` (layers ${which})` : ''}`);
  const c = (...p) => p.filter(Boolean).join(' ');
  const shared = c(s.Hkv && s.Hkv < s.H && tx(`Le ${s.H} head di Q condividono ${s.Hkv === 1 ? 'una sola head' : s.Hkv + ' head'} di K e V, per occupare meno memoria.`, `The ${s.H} Q heads share ${s.Hkv === 1 ? 'a single K and V head' : s.Hkv + ' K and V heads'}, to use less memory.`),
    s.qk_norm && tx('Q e K vengono normalizzati prima del confronto.', 'Q and K are normalized before being compared.'), s.has_gate && tx('Un cancello (gate) decide quanta parte del risultato far passare.', 'A gate decides how much of the result to let through.'));
  const x = {
    full: [tx('Attention completa', 'Full attention'), s.H ? tx(`${s.H} head${s.hd ? ' da ' + s.hd : ''}`, `${s.H} heads${s.hd ? ' of size ' + s.hd : ''}`) : '', c(tx(`<b>I token si parlano.</b> ${s.causal ? 'Ognuno guarda sé stesso e quelli prima, mai quelli dopo' : 'Ognuno guarda tutti gli altri, prima e dopo di sé'}, e raccoglie le informazioni che gli servono.`, `<b>Tokens talk to each other.</b> ${s.causal ? 'Each one looks at itself and at those before it, never at those after' : 'Each one looks at all the others, before and after it'}, and gathers the information it needs.`), shared,
      s.chosen && b.some(y => y.has_index) && tx(`Non li guarda tutti: un piccolo indice, con pesi suoi, sceglie prima i ${num(s.chosen, 0)} token più promettenti, poi l'attention lavora solo su quelli.`, `It does not look at all of them: a small index, with weights of its own, first picks the ${num(s.chosen, 0)} most promising tokens, then attention works only on those.`), s.blocks.some(y => y.qk_limit) && tx('La lunghezza di Q e K ha un limite massimo.', 'The length of Q and K is capped.'))],
    window: [tx('Attention a finestra', 'Sliding-window attention'), s.window ? tx(`ultimi ${num(s.window, 0)} token`, `last ${num(s.window, 0)} tokens`) : '', c(tx('Come quella completa, ma ogni token guarda solo i più vicini. Costa meno; ai ricordi lontani pensano i layer con attention completa.', 'Like full attention, but each token looks only at the nearest ones. It costs less; distant memories are left to the full-attention layers.'), !kindsOf(s, 'mix').includes('full') && shared)],
    linear: [tx('Attention lineare', 'Linear attention'), s.linear?.H ? s.linear.H + tx(' head', ' heads') + (s.linear.Hv && s.linear.Hv !== s.linear.H ? tx(` per Q e K, ${s.linear.Hv} per V`, ` for Q and K, ${s.linear.Hv} for V`) : '') : '', tx('Non confronta ogni token con tutti quelli prima. Tiene un <b>riassunto di dimensione fissa</b> del testo: a ogni token ne dimentica una parte e scrive qualcosa di nuovo. Il costo per token non cresce con la lunghezza del testo, ma i dettagli lontani si ritrovano peggio.', 'It does not compare each token with all the earlier ones. It keeps a <b>fixed-size summary</b> of the text: at each token it forgets part of it and writes something new. The cost per token does not grow with the length of the text, but distant details are harder to recover.')],
    ssm: ['State space (Mamba)', '', tx('Al posto dell\'attention tiene uno <b>stato di dimensione fissa</b> che si aggiorna a ogni token. Non confronta i token tra loro: il costo non cresce con la lunghezza del testo.', 'Instead of attention it keeps a <b>fixed-size state</b> that is updated at each token. It does not compare tokens with each other: the cost does not grow with the length of the text.')],
    mlp: ['MLP', s.d_ff ? `${shape(s.d)} → ${shape(s.d_ff)} → ${shape(s.d)}` : '', tx(`<b>Ogni token elabora da solo</b> quello che ha raccolto${s.d_ff ? `, passando per ${num(s.d_ff, 0)} neuroni` : ''}.`, `<b>Each token processes on its own</b> what it has gathered${s.d_ff ? `, passing through ${num(s.d_ff, 0)} neurons` : ''}.`)],
    experts: [tx('Esperti (MoE)', 'Experts (MoE)'), s.experts ? tx(`${s.experts.active ?? '?'} attivi su ${s.experts.n}`, `${s.experts.active ?? '?'} of ${s.experts.n} active`) : '', s.experts ? c(tx(`Al posto di una sola MLP ce ne sono <b>${s.experts.n} più piccole</b>. Per ogni token un selettore (router) ne accende ${s.experts.active ?? 'alcune'}${s.experts.shared ? ', più una comune sempre accesa' : ''}.`, `Instead of a single MLP there are <b>${s.experts.n} smaller ones</b>. For each token a router turns on ${s.experts.active ?? 'some'} of them${s.experts.shared ? ', plus a shared one that is always on' : ''}.`),
      s.experts.active && tx(`Dei ${mil(s.experts.par)} di parametri degli esperti, ogni token ne usa circa ${mil(s.experts.par * s.experts.active / s.experts.n)}: per questo un modello così grande può essere veloce.`, `Of the experts' ${mil(s.experts.par)} parameters, each token uses about ${mil(s.experts.par * s.experts.active / s.experts.n)}: that is why such a large model can be fast.`)) : tx('Più MLP piccole: per ogni token se ne accendono solo alcune.', 'Several small MLPs: only a few are turned on for each token.')],
  }[k];
  return stage(KINDS[k][2], x[0], x[1], `<p>${x[2]} <span class="note">${tx(`Presente ${where}.`, `Present ${where}.`)}</span></p>`);
}
function blockNotes(s) { // features that apply to the whole model
  const L = s.blocks.length, after = s.loop && L + (s.loop.times - 1) * s.blocks.filter(b => b.layers[0] >= s.loop.from && b.layers[0] <= s.loop.to).length, mem = s.blocks.find(b => b.memory);
  return [s.loop && tx(`<b>Layer ripetuti.</b> I layer da ${s.loop.from} a ${s.loop.to} vengono attraversati ${s.loop.times} volte con gli stessi pesi: ${L} blocchi nel file, ${after} passaggi per ogni token.`, `<b>Repeated layers.</b> Layers ${s.loop.from} to ${s.loop.to} are traversed ${s.loop.times} times with the same weights: ${L} blocks in the file, ${after} passes for each token.`),
    s.streams && tx(`<b>Residuo a ${s.streams} flussi.</b> Invece di un solo vettore per token ne scendono ${s.streams} in parallelo; ogni pezzo impara da quali leggere e in quali scrivere.`, `<b>Residual with ${s.streams} streams.</b> Instead of a single vector per token, ${s.streams} flow in parallel; each part learns which to read from and which to write to.`),
    s.residual_attention && tx('<b>Attention sul residuo.</b> Un pezzo non riceve soltanto la somma di quello che c\'è prima: sceglie con un\'attention quali uscite dei blocchi precedenti riprendere.', '<b>Attention over the residual.</b> A part does not just receive the sum of what came before: it uses attention to choose which outputs of the previous blocks to reuse.'),
    mem && tx(`<b>Memoria di n-grammi.</b> Nel layer ${mem.layers[0]} una grande tabella riconosce sequenze di token vicini e aggiunge un vettore già pronto: ${mil(s.parts.memory)} di parametri, consultati e non calcolati.`, `<b>N-gram memory.</b> In layer ${mem.layers[0]} a large table recognizes sequences of neighboring tokens and adds a ready-made vector: ${mil(s.parts.memory)} parameters, looked up rather than computed.`),
    s.post_norm && tx('<b>Normalizzazione doppia.</b> Attention e MLP vengono normalizzate anche in uscita, prima di sommarsi al residuo.', '<b>Double normalization.</b> Attention and MLP are also normalized on the way out, before being added to the residual.'),
    s.conv && tx(`<b>Piccole convoluzioni.</b> Mescolano ogni token con quelli subito accanto: ${s.blocks.some(b => b.conv_on.includes('q')) ? 'su Q, K e V' : 'su K e V, non su Q'}${s.blocks.every(b => b.conv_on.length) ? '' : ', solo in alcuni layer'}.${s.blocks.some(b => b.conv_vector) ? ' Altre due lavorano sul vettore intero, una per l\'attention e una per gli esperti: non sono disegnate, perché il file non dice in che punto.' : ''}`, `<b>Small convolutions.</b> They mix each token with those right next to it: ${s.blocks.some(b => b.conv_on.includes('q')) ? 'on Q, K and V' : 'on K and V, not on Q'}${s.blocks.every(b => b.conv_on.length) ? '' : ', only in some layers'}.${s.blocks.some(b => b.conv_vector) ? ' Two more work on the whole vector, one for attention and one for the experts: they are not drawn, because the file does not say where they sit.' : ''}`),
    s.emb_scale && tx(`<b>Fattori di scala fissi.</b> Gli embedding vengono moltiplicati per ${num(s.emb_scale, 0)}; ciò che attention ed esperti sommano al residuo viene moltiplicato per ${num(s.res_scale)}.`, `<b>Fixed scaling factors.</b> Embeddings are multiplied by ${num(s.emb_scale, 0)}; what attention and experts add to the residual is multiplied by ${num(s.res_scale)}.`),
    /^gemma/.test(s.arch) && tx(`<b>Embedding ingranditi.</b> Prima del primo blocco ogni embedding viene moltiplicato per √${num(s.d, 0)}.`, `<b>Scaled-up embeddings.</b> Before the first block every embedding is multiplied by √${num(s.d, 0)}.`),
    { rope: tx('<b>Posizione.</b> Entra nell\'attention ruotando Q e K (RoPE).', '<b>Position.</b> It enters the attention by rotating Q and K (RoPE).'), relative: tx('<b>Posizione.</b> Un punteggio imparato per ogni distanza fra due token, al posto di RoPE.', '<b>Position.</b> A learned score for each distance between two tokens, instead of RoPE.'), added: tx('<b>Posizione.</b> Un vettore imparato per ogni posizione, sommato all\'embedding.', '<b>Position.</b> A learned vector for each position, added to the embedding.'), none: tx('<b>Posizione.</b> L\'attention completa non riceve la posizione dei token (NoPE).', '<b>Position.</b> Full attention does not receive token positions (NoPE).') }[s.position],
    s.window && !kindsOf(s, 'mix').includes('window') && tx(`<b>Finestra.</b> La configurazione cita una finestra di ${num(s.window, 0)} token, senza dire in quali layer.`, `<b>Window.</b> The configuration mentions a window of ${num(s.window, 0)} tokens, without saying in which layers.`),
    s.unknown.length && tx(`<b>Pezzi non riconosciuti.</b> Il file contiene parti che LLM Anatomy non sa descrivere: ${s.unknown.slice(0, 6).map(x => `<code>${esc(x)}</code>`).join(' ')}${s.unknown.length > 6 ? ` e altre ${s.unknown.length - 6}` : ''}.`, `<b>Unrecognized parts.</b> The file contains parts that LLM Anatomy cannot describe: ${s.unknown.slice(0, 6).map(x => `<code>${esc(x)}</code>`).join(' ')}${s.unknown.length > 6 ? ` and ${s.unknown.length - 6} more` : ''}.`)].filter(Boolean);
}
const provenance = () => `<details><summary>${tx(`Da dove vengono queste informazioni</summary><p>Dai file che Ollama ha scaricato in <code>~/.ollama/models</code>. Dai <b>nomi e dalle forme dei tensori</b> si ricavano tipo di ogni layer, dimensioni e parametri; dalla <b>configurazione del modello</b> (config.json, o i metadati del GGUF) il numero di head, gli esperti attivi, la finestra, le ripetizioni. Fa eccezione Gemma 3: il file non dice quali layer usano la finestra, quindi si applica la regola nota della famiglia (uno completo ogni sei).</p><p>Le spiegazioni a parole descrivono la tecnica che quei nomi indicano: i dettagli possono variare da un modello all'altro. Quello che LLM Anatomy non riconosce viene segnalato.</p>`, `Where this information comes from</summary><p>From the files Ollama downloaded into <code>~/.ollama/models</code>. The <b>names and shapes of the tensors</b> give the type of each layer, the sizes and the parameters; the <b>model configuration</b> (config.json, or the GGUF metadata) gives the number of heads, the active experts, the window, the repetitions. Gemma 3 is an exception: the file does not say which layers use the window, so the family's known rule is applied (one full layer every six).</p><p>The explanations in words describe the technique those names point to: details can vary from one model to another. Whatever LLM Anatomy does not recognize is flagged.</p>`)}</details>`;

/* ---------- block diagram, bottom to top: each part is there only if the model has it ---------- */
S.block = 0; S.node = 'mix';
const fr = 'marker-end="url(#pu)"';
const arrowhead = '<defs><marker id="pu" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L8 4L0 8z"/></marker></defs>';
const lin = (d, c = '') => `<path class="fl ${c}" d="${d}" ${c.includes('np') ? '' : fr}/>`;
const rectNode = (x, y, w, h, t, sub, c, extra = '') => `<g class="node p-${c}" ${extra}><rect x="${x - w / 2}" y="${y - h}" width="${w}" height="${h}" rx="5"/><text x="${x}" y="${y - h / 2 + (sub ? -2 : 4)}" class="t">${t}</text>${sub ? `<text x="${x}" y="${y - h / 2 + 12}" class="s">${sub}</text>` : ''}</g>`;
const svgCanvas = (w, h, body, name) => `<svg class="diagram" viewBox="0 ${-h} ${w} ${h}" style="width:${w}px" role="group" aria-label="${name}">${arrowhead}${body}</svg>`;

// embedding models do not choose a token: they give one vector for the whole text
const givesVector = s => s.pooling > 0 || embedding();
const POOL = { 1: [tx('Media dei token', 'Mean of the tokens'), tx('fa la media dei vettori di tutti i token', 'averages the vectors of all the tokens')], 2: [tx('Primo token', 'First token'), tx('tiene solo il vettore del primo token', 'keeps only the vector of the first token')], 3: [tx('Ultimo token', 'Last token'), tx('tiene solo il vettore dell\'ultimo token, l\'unico che ha potuto guardare tutto il testo', 'keeps only the vector of the last token, the only one that could look at the whole text')] };
const pool = s => POOL[s.pooling] || [tx('Riduzione a un vettore', 'Reduction to one vector'), tx('riduce i vettori dei token a uno solo; il file non dice come', 'reduces the token vectors to a single one; the file does not say how')];
function tower(s, b) { // the whole model, with the chosen block in the middle
  const W = 440, cx = 240, xr = 92, o = []; let y = -8;
  const up = (h = 18) => { o.push(lin(`M${cx} ${y}V${y - h}`)); y -= h; };
  const box = (id, t, sub, c, h = sub ? 40 : 28, w = 200) => { o.push(rectNode(cx, y, w, h, t, sub, c, `data-node="${id}" tabindex="0" role="button" aria-label="${t}" ${S.node === id ? 'data-sel' : ''}`)); y -= h; };
  const f = s.streams || 1, N = s.norm_type;
  const branch = (id, t, sub, c, before, after, sum) => { // a branch: copy from the residual, work, add
    const y0 = y - 6; o.push(lin(`M${cx} ${y}V${y0}`, 'np')); y = y0;
    up(14);
    if (s.residual_attention && !(id === 'mix' && b === s.blocks[0])) { box('resat', tx('Attention sui residui', 'Attention over residuals'), tx('sceglie fra le uscite precedenti', 'chooses among earlier outputs'), 'res'); up(14); }
    if (before) { const triple = id === 'mix' && b.qkv_norms; box('norm', N, triple ? tx('una per Q, una per K, una per V', 'one each for Q, K and V') : '', 'norm', triple ? 40 : 24); up(14); }
    box(id, t, sub, c, 46); up(14); if (after) { box('norm', N, '', 'norm', 24); up(14); }
    const yp = y - 11;
    for (let k = 0; k < f; k++) o.push(lin(`M${cx} ${y0 - k * 3}H${xr - k * 5}V${yp + (k - (f - 1) / 2) * 3}H${cx - 12}`, `res ${k ? 'np' : ''}`));
    o.push(`<g class="node plus" data-node="res" tabindex="0" role="button" ${tx(`aria-label="Somma al residuo"`, `aria-label="Add to the residual"`)} ${S.node === 'res' ? 'data-sel' : ''}><circle cx="${cx}" cy="${yp}" r="11"/><path d="M${cx - 6} ${yp}h12M${cx} ${yp - 6}v12"/></g>`);
    y = yp - 11;
    if (sum) { up(14); box('norm', N, '', 'norm', 24); }
  };
  o.push(`<text x="${cx}" y="${y}" class="s">${tx(`il tuo testo</text>`, `your text</text>`)}`); y -= 16; up(14);
  box('token', tx('Tokenizzatore', 'Tokenizer'), tx(`vocabolario di ${num(s.V, 0)} voci`, `vocabulary of ${num(s.V, 0)} entries`), 'tok'); const yRit = y + 20; up();
  box('emb', 'Embedding', tx(`un vettore di ${num(s.d, 0)} numeri per token`, `a vector of ${num(s.d, 0)} numbers per token`), 'tok'); if (s.norm_emb) { up(14); box('normIn', tx(`${N} iniziale`, `Initial ${N}`), '', 'norm', 24); } up(30);
  const baseY = y + 12; let mix = KINDS[b.mix] || UNKNOWN, ffn = KINDS[b.ffn];
  if (b.memory) branch('mem', tx('Memoria di n-grammi', 'N-gram memory'), tx('posizione nel blocco dedotta', 'position in the block inferred'), 'q', false, false);
  branch('mix', mix[1], { full: s.H && tx(`${s.H} head`, `${s.H} heads`), window: s.window && tx(`ultimi ${num(s.window, 0)} token`, `last ${num(s.window, 0)} tokens`), linear: tx('riassunto di dimensione fissa', 'fixed-size summary'), ssm: tx('stato di dimensione fissa', 'fixed-size state') }[b.mix] || '', mix[2], b.norms.before_mix, b.norms.after_mix, b.norms.after_sum_mix);
  if (ffn) branch('ffn', ffn[1], b.ffn === 'experts' ? s.experts && tx(`${s.experts.active ?? '?'} attivi su ${s.experts.n}`, `${s.experts.active ?? '?'} of ${s.experts.n} active`) : s.d_ff ? tx(`${num(s.d_ff, 0)} neuroni`, `${num(s.d_ff, 0)} neurons`) : '', ffn[2], b.norms.before_ffn, b.norms.after_ffn, b.norms.after_sum_ffn);
  const topY = y - 8, same = s.blocks.filter(x => x.mix === b.mix && x.ffn === b.ffn && x.memory === b.memory).length;
  o.unshift(`<rect class="frame" x="62" y="${topY}" width="${W - 62 - 62}" height="${baseY - topY}" rx="12"/>`);
  o.push(`<text x="30" y="${(topY + baseY) / 2}" class="nx">×${same}</text><text x="30" y="${(topY + baseY) / 2 + 16}" ${tx(`class="s">su ${s.blocks.length}<`, `class="s">of ${s.blocks.length}<`)}/text>`);
  const g = s.loop; if (g && b.layers[0] >= g.from && b.layers[0] <= g.to) o.push(lin(`M${cx + 60} ${topY - 6}H${W - 48}V${baseY + 8}H${cx + 8}`, 'rounds'), [tx('layer', 'layers'), `${g.from}-${g.to}:`, tx(`${g.times} giri`, `${g.times} loops`)].map((t, i) => `<text x="${W - 66}" y="${(topY + baseY) / 2 + i * 13 - 13}" class="s" style="text-anchor:end">${t}</text>`).join(''));
  up(28);
  const merging = () => { if (f > 1) { box('merging', tx(`Unisce i ${f} flussi`, `Merges the ${f} streams`), '', 'res', 24); up(); } };
  if (!s.norm_on_streams) merging();
  if (s.final_norm) { box('normf', tx(`${N} finale`, `Final ${N}`), '', 'norm', 24); up(); }
  if (s.norm_on_streams) merging();
  if (givesVector(s)) {
    box('pool', pool(s)[0], tx('da un vettore per token a uno solo', 'from one vector per token to just one'), 'pred'); up(); box('unit', tx('Lunghezza 1', 'Length 1'), tx('fuori dalla rete', 'outside the network'), 'norm'); up(); box('vect', tx('Vettore del testo', 'Text vector'), tx(`${num(s.d, 0)} numeri`, `${num(s.d, 0)} numbers`), 'pred');
    return svgCanvas(W, -y + 8, o.join(''), tx(`Schema di ${esc(S.model)}, layer ${b.layers[0]}`, `Diagram of ${esc(S.model)}, layer ${b.layers[0]}`));
  }
  if (decision()) {
    box('output', tx('Lineare', 'Linear'), tx(`${num(s.d, 0)} → ${num(s.V, 0)} logit`, `${num(s.d, 0)} → ${num(s.V, 0)} logits`), 'pred'); up(); box('opts', tx('Solo le opzioni', 'Only the options'), tx('passaggio dedotto', 'inferred step'), 'norm'); up(); box('softOpts', 'Softmax', tx('una probabilità per opzione', 'one probability per option'), 'pred'); up(); box('reply', tx('Risposta', 'Answer'), tx('fuori dalla rete', 'outside the network'), 'tok');
    return svgCanvas(W, -y + 8, o.join(''), tx(`Schema di ${esc(S.model)}, layer ${b.layers[0]}`, `Diagram of ${esc(S.model)}, layer ${b.layers[0]}`));
  }
  box('output', tx('Lineare', 'Linear'), tx(`${num(s.d, 0)} → ${num(s.V, 0)} logit`, `${num(s.d, 0)} → ${num(s.V, 0)} logits`), 'pred'); up(); box('soft', 'Softmax', tx('una probabilità per token', 'one probability per token'), 'pred'); up(); box('pick', tx('Campionamento', 'Sampling'), tx('fuori dalla rete', 'outside the network'), 'tok');
  o.push(lin(`M${cx + 100} ${y + 20}H${W - 14}V${yRit}H${cx + 104}`, 'ret'), `<text x="${W - 22}" y="${topY - 60}" class="s" style="text-anchor:end">${tx(`il token nuovo</text>`, `the new token</text>`)}<text x="${W - 22}" y="${topY - 47}" class="s" style="text-anchor:end">${tx(`rientra</text>`, `goes back in</text>`)}`);
  return svgCanvas(W, -y + 8, o.join(''), tx(`Schema di ${esc(S.model)}, layer ${b.layers[0]}`, `Diagram of ${esc(S.model)}, layer ${b.layers[0]}`));
}

function insideMix(s, b) { // Q, K, V and how they meet
  const W = 480, q = 90, k = 230, v = 385, o = []; let y = -8;
  const column = (x, y0, l) => l.filter(Boolean).reduce((yy, [t, sub, c]) => { o.push(lin(`M${x} ${yy}V${yy - 14}`)); o.push(rectNode(x, yy - 14, 118, sub ? 38 : 26, t, sub, c)); return yy - 14 - (sub ? 38 : 26); }, y0);
  const above = (x, l) => { y = column(x, y, l); };
  if (!['full', 'window', 'linear', 'ssm'].includes(b.mix)) return '';
  const pre = b.norms.before_mix ? tx('dal residuo, normalizzato', 'from the residual, normalized') : tx('dal residuo', 'from the residual');
  if (b.mix === 'ssm') {
    o.push(`<text x="${k}" y="${y}" class="s">${pre}</text>`); y -= 16;
    above(k, [[tx('Proiezione', 'Projection'), '', 'norm'], b.conv && [tx('Convoluzione', 'Convolution'), tx('mescola i token vicini', 'mixes neighboring tokens'), 'norm'], [tx('Stato', 'State'), tx('dimentica e aggiorna', 'forgets and updates'), 'lin'], [tx('Proiezione d\'uscita', 'Output projection'), '', 'att']]);
    return svgCanvas(W, -y + 14, o.join(''), tx('Interno del layer state space', 'Inside the state space layer')) + tx('<p class="note">Ordine dei passaggi dedotto: dal file si sa quali pezzi ci sono, non in che punto lavorano.</p>', '<p class="note">Order of the steps inferred: the file tells which parts there are, not where they act.</p>');
  }
  const isFull = b.mix !== 'linear', pick = b.has_index && s.chosen;
  o.push(`<text x="${k}" y="${y}" class="s">${b.qkv_norms ? tx('dal residuo', 'from the residual') : pre}</text>`); y -= 16; o.push(lin(`M${k} ${y}V${y - 10}`, 'np')); y -= 10; o.push(lin(`M${q} ${y}H${v}`, 'np'));
  const y0 = y; let ykv = y0;
  if (pick) { // the index has its own weights and works first: K and V are needed only for the chosen tokens
    ykv = y0 - 54; o.push(lin(`M${(k + v) / 2} ${y0}V${y0 - 14}`), rectNode((k + v) / 2, y0 - 14, 273, 40, tx('Indice', 'Index'), tx(`sceglie i ${num(s.chosen, 0)} token più promettenti`, `picks the ${num(s.chosen, 0)} most promising tokens`), 'norm'));
  }
  const cv = c => b.conv_on.includes(c) && [tx('Convoluzione', 'Convolution'), tx('token vicini', 'neighboring tokens'), 'norm'], ni = b.qkv_norms && ['Norm', tx('una per ciascuno', 'one for each'), 'norm'];
  const tail = [b.qk_norm && ['Norm', '', 'norm'], b.qk_limit && [tx('Limite', 'Limit'), tx('lunghezza massima', 'maximum length'), 'norm'], isFull && s.position === 'rope' && ['RoPE', tx('posizione', 'position'), 'norm']];
  const yq = column(q, y0, [ni, ['W_Q', tx('che cosa cerco', 'what I look for'), 'q'], cv('q'), ...tail]);
  const yk = column(k, ykv, [ni, ['W_K', tx('che cosa offro', 'what I offer'), 'k'], cv('k'), ...tail]);
  const yv = column(v, ykv, [ni, ['W_V', tx('che cosa consegno', 'what I deliver'), 'v'], cv('v')]);
  y = Math.min(yq, yk);
  const wide = (x, w, t, sub, c) => { const h = sub ? 40 : 28; o.push(rectNode(x, y, w, h, t, sub, c)); y -= h; }, up = x => { o.push(lin(`M${x} ${y}V${y - 14}`)); y -= 14; };
  const xm = (q + k) / 2;
  if (isFull) {
    o.push(lin(`M${q} ${yq}V${y - 14}`), lin(`M${k} ${yk}V${y - 14}`)); y -= 14;
    wide(xm, 258, 'Q · K', pick ? tx('solo con i token scelti', 'only with the chosen tokens') : tx('ogni token confrontato con gli altri', 'each token compared with the others'), 'att'); up(xm);
    if (s.position === 'relative') { wide(xm, 258, tx('+ punteggio della distanza', '+ distance score'), '', 'norm'); up(xm); }
    wide(xm, 258, tx('Scala', 'Scale'), s.scale ? tx(`diviso ${num(1 / s.scale, 0)}`, `divided by ${num(1 / s.scale, 0)}`) : S.xray && s.hd ? tx(`diviso √${s.hd}`, `divided by √${s.hd}`) : '', 'norm'); up(xm);
    if (s.causal) { wide(xm, 258, tx('Maschera', 'Mask'), b.mix === 'window' ? tx(`niente futuro, solo gli ultimi ${num(s.window, 0)}`, `no future, only the last ${num(s.window, 0)}`) : tx('niente futuro', 'no future'), 'norm'); up(xm); }
    wide(xm, 258, 'Softmax', tx('i punteggi diventano pesi: somma 100%', 'scores become weights: they sum to 100%'), 'att');
    o.push(lin(`M${xm} ${y}V${y - 14}`), lin(`M${v} ${yv}V${y - 14}`)); y -= 14;
    wide((q + v) / 2, 414, tx('Pesi · V', 'Weights · V'), tx('media dei V, secondo i pesi', 'average of the Vs, by weight'), 'att');
  } else {
    o.push(lin(`M${q} ${yq}V${y - 26}`), lin(`M${k} ${yk}V${y - 26}`), lin(`M${v} ${yv}V${y - 26}`)); y -= 26;
    const ys = y; wide((q + v) / 2, 414, tx('Riassunto', 'Summary'), tx('K e V lo aggiornano, Q lo legge', 'K and V update it, Q reads it'), 'lin');
    o.push(lin(`M${v + 40} ${ys - 40}V${ys - 56}H${v + 78}V${ys - 20}H${v + 62}`, 'rounds'), `<text x="${v + 34}" y="${ys - 48}" class="s" style="text-anchor:end">${tx(`passa al token dopo`, `goes to the next token`)}</text>`); y -= 8; o.push(lin(`M${k} ${y + 8}V${y}`, 'np'));
  }
  const xc = k; up(xc);
  const head = isFull ? s.H : s.linear?.Hv || s.linear?.H;
  if (b.out_norm) { wide(xc, 230, 'Norm', '', 'norm'); up(xc); }
  if (head) { wide(xc, 230, tx(`Unisce le ${head} head`, `Merges the ${head} heads`), '', 'norm'); up(xc); }
  if (b.has_gate) { wide(xc, 230, tx('Cancello', 'Gate'), tx('quanta parte far passare', 'how much to let through'), 'norm'); up(xc); }
  wide(xc, 230, 'W_O', tx(`torna a ${num(s.d, 0)} numeri`, `back to ${num(s.d, 0)} numbers`), 'att'); up(xc); o.push(`<text x="${xc}" y="${y - 5}" ${tx(`class="s">al residuo</text>`, `class="s">to the residual</text>`)}`);
  const inferred = [b.has_gate && tx('il cancello', 'the gate'), b.conv_on.length && tx('le convoluzioni', 'the convolutions'), b.qk_limit && tx('il limite di lunghezza', 'the length limit'), b.out_norm && tx('la norm d\'uscita', 'the output norm')].filter(Boolean).join(', ');
  return svgCanvas(W, -y + 18, o.join(''), tx(`Interno: ${KINDS[b.mix][1]}`, `Inside: ${KINDS[b.mix][1]}`)) + (inferred ? `<p class="note">${tx(`Posizione dedotta per ${inferred}: il file dice quali pezzi ci sono, non in che punto lavorano.`, `Position inferred for ${inferred}: the file tells which parts there are, not where they act.`)}</p>` : '');
}
function insideFfn(s, b) {
  const W = 480, cx = 230, o = []; let y = -8;
  const wide = (x, w, t, sub, c) => { const h = sub ? 40 : 28; o.push(rectNode(x, y, w, h, t, sub, c)); y -= h; }, up = (x = cx) => { o.push(lin(`M${x} ${y}V${y - 14}`)); y -= 14; };
  const E = b.ffn === 'experts' && s.experts, dff = E ? E.d_ff : s.d_ff, inside = E && E.latent || s.d;
  const att = { silu: 'SiLU', gelu: 'GELU', gelu_pytorch_tanh: 'GELU', relu: 'ReLU', squared_relu: tx('ReLU al quadrato', 'squared ReLU') }[s.activation] || (S.xray && S.data?.card?.activation) || tx('Attivazione', 'Activation');
  o.push(`<text x="${cx}" y="${y}" class="s">${b.norms.before_ffn ? tx('dal residuo, normalizzato', 'from the residual, normalized') : tx('dal residuo', 'from the residual')}</text>`); y -= 16;
  if (E) {
    up(); wide(cx, 290, 'Router', tx(`sceglie ${E.active ?? 'alcuni'} esperti su ${E.n}`, `picks ${E.active ?? 'some'} of ${E.n} experts`), 'exp'); up();
    if (E.latent) { wide(cx, 290, tx('Riduzione', 'Reduction'), tx(`${num(s.d, 0)} → ${num(E.latent, 0)} numeri`, `${num(s.d, 0)} → ${num(E.latent, 0)} numbers`), 'norm'); up(); }
    const y1 = y, names = ['1', '2', '3', '4', '…', E.n]; o.push(lin(`M50 ${y}H410`, 'np'));
    names.forEach((n, i) => { const x = 50 + i * 72, isOn = i === 1 || i === 3; o.push(lin(`M${x} ${y1}V${y1 - 14}`, isOn ? '' : 'dimmed np'), `<g class="${isOn ? '' : 'dimmed'}">${rectNode(x, y1 - 14, 58, 30, n, '', 'exp')}</g>`, lin(`M${x} ${y1 - 44}V${y1 - 58}`, isOn ? 'np' : 'dimmed np')); });
    y = y1 - 58; o.push(lin(`M50 ${y}H410`, 'np')); up(); wide(cx, 290, tx('Somma pesata', 'Weighted sum'), tx('dei soli esperti accesi', 'of the active experts only'), 'exp');
    if (b.expert_norm) { up(); wide(cx, 290, 'Norm', '', 'norm'); }
    if (E.latent) { up(); wide(cx, 290, tx('Espansione', 'Expansion'), tx(`${num(E.latent, 0)} → ${num(s.d, 0)} numeri`, `${num(E.latent, 0)} → ${num(s.d, 0)} numbers`), 'norm'); }
    if (E.shared) { up(); wide(cx, 290, tx('+ esperto comune', '+ shared expert'), tx('acceso per ogni token', 'on for every token'), 'exp'); }
    up(); o.push(`<text x="${cx}" y="${y - 5}" ${tx(`class="s">al residuo</text>`, `class="s">to the residual</text>`)}`);
    const upperSvg = svgCanvas(W, -y + 16, o.join(''), tx('Interno degli esperti', 'Inside the experts')); o.length = 0; y = -8;
    return upperSvg + `<p class="note">${tx(`Gli esperti accesi nel disegno sono un esempio. ${experts() ? '<button class="link" data-go="router">Guarda quelli scelti davvero per la tua frase</button>' : 'Per vedere le scelte vere servono i calcoli interni: prova <code>granite3.1-moe:1b</code>, scheda Router.'}`, `The active experts in the drawing are an example. ${experts() ? '<button class="link" data-go="router">See the ones really chosen for your sentence</button>' : 'Seeing the real choices requires the internal computations: try <code>granite3.1-moe:1b</code>, Router tab.'}`)}</p>` + (b.shortcut ? tx('<p class="note">Gli esperti hanno anche un secondo ingresso (nel file: shortcut_moe). Non è disegnato: il file non dice da dove legge.</p>', '<p class="note">The experts also have a second input (in the file: shortcut_moe). It is not drawn: the file does not say where it reads from.</p>') : '') + tx('<p><b>Dentro ogni esperto: una piccola MLP</b></p>', '<p><b>Inside each expert: a small MLP</b></p>') + net(false);
  }
  return net(true);
  function net(isWhole) {
    if (!isWhole) { o.push(`<text x="${cx}" y="${y}" ${tx(`class="s">all'esperto</text>`, `class="s">to the expert</text>`)}`); y -= 16; }
    const plus = `${num(inside, 0)}${dff ? ` → ${num(dff, 0)}` : ''}`, c = isWhole ? 'mlp' : 'exp';
    if (b.gated_net) {
      o.push(lin(`M${cx} ${y}V${y - 10}`, 'np'), lin(`M130 ${y - 10}H330`, 'np')); y -= 10; const y0 = y;
      o.push(lin(`M130 ${y0}V${y0 - 14}`), rectNode(130, y0 - 14, 150, 40, 'W_gate', plus, c), lin(`M130 ${y0 - 54}V${y0 - 68}`), rectNode(130, y0 - 68, 150, 28, att, '', 'norm'), lin(`M130 ${y0 - 96}V${y0 - 110}`), lin(`M330 ${y0}V${y0 - 14}`), rectNode(330, y0 - 14, 150, 40, 'W_up', plus, c), lin(`M330 ${y0 - 54}V${y0 - 110}`));
      y = y0 - 110; wide(cx, 350, '×', tx('un ramo decide quanto dell\'altro far passare', 'one branch decides how much of the other to let through'), 'norm');
    } else { up(); wide(cx, 230, 'W_up', plus, c); up(); wide(cx, 230, att, '', 'norm'); }
    up(); wide(cx, 230, 'W_down', `${dff ? num(dff, 0) + ' → ' : ''}${num(inside, 0)}`, c); up(); o.push(`<text x="${cx}" y="${y - 5}" class="s">${isWhole ? tx('al residuo', 'to the residual') : tx('alla somma pesata', 'to the weighted sum')}</text>`);
    return svgCanvas(W, -y + 18, o.join(''), tx('Interno della MLP', 'Inside the MLP'));
  }
}
function tensorsOf(b, parts) { // the proof: the weights that are really in the file
  const t = b.tensors.filter(x => parts.includes(x[0])); if (!t.length) return '';
  return `<details><summary>${tx(`I pesi veri di questo pezzo, nel layer ${b.layers[0]}`, `The real weights of this part, in layer ${b.layers[0]}`)}</summary><div class="scx"><table><thead><tr><th>${tx(`Nome nel file`, `Name in the file`)}</th>${tx(`<th>Forma</th>`, `<th>Shape</th>`)}</tr></thead><tbody>${t.map(([, n, f, c]) => `<tr><td class="mono">${esc(n)}${c > 1 ? ` (${c})` : ''}</td><td class="n">${f.map(x => num(x, 0)).join(' × ') || '1'}</td></tr>`).join('')}</tbody></table></div></details>`;
}
function panel(s, b) { // the part chosen in the diagram
  const d = S.data, T = d.ids?.length, openLink = (k, t) => `<button class="link" data-go="${k}">${t}</button>`, f = d.logit.length ? apply_filters(d.logit, NO_FILTER, []) : null, l = b.layers[0];
  const tally = k => { const c = document.createElement('div'); c.innerHTML = kindCard(s, k); return c.querySelector('p').innerHTML; };
  const n = { token: [tx('Tokenizzatore', 'Tokenizer'), `${tx(`<p>Spezza il testo in pezzi presi da un vocabolario fisso di ${num(s.V, 0)} voci. Il modello non vede lettere, solo i numeri dei pezzi.</p>`, `<p>Splits the text into pieces taken from a fixed vocabulary of ${num(s.V, 0)} entries. The model does not see letters, only the numbers of the pieces.</p>`)}${T ? `<p>${tx(`Gli ultimi della tua frase: `, `The last ones in your sentence: `)}${d.ids.slice(-5).map(i => `<code>${esc(visibleText(tokenName(i)))}</code> <span class="mono muted">#${i}</span>`).join(' ')}</p>` : ''}`],
    emb: ['Embedding', `<p>${tx(`Ogni numero sceglie una riga di una tabella da ${shape(s.V, s.d)}. Quella riga è il vettore del token: dice quale token è, ma non sa nulla di quelli vicini.`, `Each number selects a row of a ${shape(s.V, s.d)} table. That row is the token's vector: it says which token it is, but knows nothing about its neighbors.`)}</p>${T ? `<p>${tx(`La tua frase diventa una matrice ${shape(T, s.d)}.`, `Your sentence becomes a ${shape(T, s.d)} matrix.`)}</p>` : ''}`],
    norm: [s.norm_type, `<p>${tx(`Riporta ogni vettore a una scala standard, così i conti restano stabili anche dopo decine di blocchi.`, `Brings every vector back to a standard scale, so the computation stays stable even after dozens of blocks.`)}</p><p>${tx(`In questo blocco si trova: `, `In this block it is found: `)}${[['before_mix', tx('prima dell\'attention', 'before the attention')], ['after_mix', tx('dopo l\'attention', 'after the attention')], ['before_ffn', tx('prima della parte che elabora', 'before the part that processes')], ['after_ffn', tx('dopo la parte che elabora', 'after the part that processes')], ['after_sum_mix', tx('dopo la prima somma al residuo', 'after the first addition to the residual')], ['after_sum_ffn', tx('dopo la seconda somma al residuo', 'after the second addition to the residual')]].filter(x => b.norms[x[0]]).map(x => x[1]).join(', ')}.</p>${tensorsOf(b, ['norm'])}`],
    res: [tx('Somma al residuo', 'Add to the residual'), `<p>${tx(`La linea a sinistra è il <b>residuo</b>: aggira ogni pezzo e porta avanti il vettore com'era. Il pezzo aggiunge la sua parte, senza sostituire niente. Senza questa scorciatoia sarebbe molto difficile addestrare reti così profonde.`, `The line on the left is the <b>residual</b>: it goes around each part and carries the vector forward as it was. The part adds its contribution without replacing anything. Without this shortcut, networks this deep would be very hard to train.`)}</p>${s.streams ? `<p>${tx(`In questo modello le linee sono ${s.streams}: i flussi scendono in parallelo e ogni pezzo impara da quali leggere e in quali scrivere.`, `This model has ${s.streams} lines: the streams flow in parallel and each part learns which to read from and which to write to.`)}</p>` : ''}${s.residual_attention ? tx('<p>Qui la somma non è l\'unica via: un\'attention sceglie quali uscite dei blocchi precedenti riprendere.</p>', '<p>Here the sum is not the only path: attention chooses which outputs of the previous blocks to reuse.</p>') : ''}${tensorsOf(b, ['links'])}`],
    mem: [tx('Memoria di n-grammi', 'N-gram memory'), `<p>${tx(`Una grande tabella riconosce sequenze di token vicini e aggiunge un vettore già pronto: ${mil(s.parts.memory || 0)} di parametri, consultati e non calcolati.`, `A large table recognizes sequences of neighboring tokens and adds a ready-made vector: ${mil(s.parts.memory || 0)} parameters, looked up rather than computed.`)}</p>${tensorsOf(b, ['memory'])}`],
    mix: [(KINDS[b.mix] || UNKNOWN)[1], KINDS[b.mix] ? `<p>${tally(b.mix)}</p>${insideMix(s, b)}${S.xray ? `<p><button class="link" data-layer="${l}" data-tab="attention">${tx(`Vedi Q, K e V calcolati sulla tua frase, layer ${l}`, `See Q, K and V computed on your sentence, layer ${l}`)}</button></p>` : ''}${tensorsOf(b, ['attention', 'linear', 'ssm'])}` : `<p>${tx(`Questo tipo di layer non è fra quelli che LLM Anatomy riconosce.`, `This type of layer is not among those LLM Anatomy recognizes.`)}</p>${tensorsOf(b, ['other'])}`],
    ffn: [(KINDS[b.ffn] || UNKNOWN)[1], b.ffn ? `<p>${tally(b.ffn)}</p>${insideFfn(s, b)}${S.xray ? `<p><button class="link" data-layer="${l}">${tx(`Vedi i valori calcolati sulla tua frase, layer ${l}`, `See the values computed on your sentence, layer ${l}`)}</button></p>` : ''}${tensorsOf(b, ['mlp', 'experts'])}` : ''],
    merging: [tx(`Unisce i ${s.streams} flussi`, `Merges the ${s.streams} streams`), `<p>${tx(`Dopo l'ultimo blocco i ${s.streams} flussi paralleli del residuo diventano di nuovo un solo vettore per token, con proporzioni imparate in addestramento.`, `After the last block the ${s.streams} parallel residual streams become a single vector per token again, in proportions learned during training.`)}</p>`],
    resat: [tx('Attention sui residui', 'Attention over residuals'), tx('<p>Di solito un pezzo riceve la somma di tutto quello che è stato scritto prima. Qui invece un\'attention sceglie quali uscite dei blocchi precedenti riprendere, e in che misura.</p>', '<p>Usually a part receives the sum of everything written before. Here instead attention chooses which outputs of the previous blocks to reuse, and how much of each.</p>') + (b.qkv_norms ? tx('<p>In questo layer la scelta è fatta tre volte: Q, K e V leggono ognuno una miscela propria.</p>', '<p>In this layer the choice is made three times: Q, K and V each read a mixture of their own.</p>') : '') + tx('<p class="note">Dedotto dai nomi e dalle forme dei pesi: la posizione esatta non è scritta nel file.</p>', '<p class="note">Inferred from the names and shapes of the weights: the exact position is not written in the file.</p>')],
    normIn: [tx(`${s.norm_type} iniziale`, `Initial ${s.norm_type}`), tx('<p>Riporta gli embedding a una scala standard prima del primo blocco.</p>', '<p>Brings the embeddings to a standard scale before the first block.</p>')],
    normf: [tx(`${s.norm_type} finale`, `Final ${s.norm_type}`), tx('<p>L\'ultima normalizzazione, dopo tutti i blocchi. ', '<p>The last normalization, after all the blocks. ') + (givesVector(s) ? '' : tx('Da qui in poi conta solo il vettore dell\'ultimo token.', 'From here on only the vector of the last token matters.')) + '</p>'],
    opts: [tx('Solo le opzioni', 'Only the options'), `<p>${tx(`Invece di considerare tutte le ${num(s.V, 0)} voci del vocabolario, tiene soltanto i punteggi delle opzioni che hai dato.</p><p class="note">Dedotto: nel file non ci sono pesi dedicati alla decisione, quindi la risposta passa per la normale uscita sul vocabolario. Come Ollama ne ricavi le probabilità non è scritto nel file.`, `Instead of considering all ${num(s.V, 0)} vocabulary entries, it keeps only the scores of the options you gave.</p><p class="note">Inferred: the file has no weights dedicated to the decision, so the answer goes through the normal vocabulary output. How Ollama derives the probabilities from it is not written in the file.`)}</p>`],
    softOpts: ['Softmax', tx('<p>Trasforma i punteggi delle opzioni in probabilità che sommano a 100%.</p>', '<p>Turns the option scores into probabilities that sum to 100%.</p>')],
    reply: [tx('Risposta', 'Answer'), tx('<p>La probabilità di ogni opzione. Non c\'è un token che rientra dal basso: basta una lettura del testo, per questo è veloce.</p>', '<p>The probability of each option. No token goes back in from the bottom: one reading of the text is enough, which is why it is fast.</p>')],
    pool: [pool(s)[0], `<p>${tx(`Dopo l'ultimo blocco c'è un vettore per ogni token. Questo passo ${pool(s)[1]}.</p><p>Qui un modello che scrive confronterebbe il vettore con tutto il vocabolario per scegliere il prossimo token. Questo modello si ferma prima.`, `After the last block there is one vector per token. This step ${pool(s)[1]}.</p><p>Here a model that writes would compare the vector with the whole vocabulary to choose the next token. This model stops earlier.`)}</p>`],
    unit: [tx('Lunghezza 1', 'Length 1'), tx('<p>Ollama divide il vettore per la sua lunghezza. Così, per confrontare due testi, conta solo la direzione dei loro vettori.</p>', '<p>Ollama divides the vector by its length. This way, when comparing two texts, only the direction of their vectors counts.</p>')],
    vect: [tx('Vettore del testo', 'Text vector'), `<p>${tx(`${num(s.d, 0)} numeri che riassumono il significato del testo. Testi simili danno vettori vicini: serve per cercare documenti, raggrupparli o trovare quelli che si somigliano.`, `${num(s.d, 0)} numbers that summarize the meaning of the text. Similar texts give nearby vectors: useful to search documents, group them or find the ones that resemble each other.`)}</p>`],
    output: [tx('Lineare', 'Linear'), `<p>${tx(`Confronta il vettore finale con una riga per ogni token del vocabolario: ne escono ${num(s.V, 0)} punteggi, i <b>logit</b>. ${s.tied ? 'Usa la stessa tabella degli embedding.' : 'Usa una tabella sua, diversa da quella degli embedding.'}`, `Compares the final vector with one row for each vocabulary token: the result is ${num(s.V, 0)} scores, the <b>logits</b>. ${s.tied ? 'It uses the same table as the embeddings.' : 'It uses a table of its own, different from the embedding one.'}`)}</p>`],
    soft: ['Softmax', `<p>${tx(`Trasforma i punteggi in probabilità che sommano a 100%.`, `Turns the scores into probabilities that sum to 100%.`)}</p>${f ? `<p>${tx(`Sulla tua frase, in testa:`, `On your sentence, at the top:`)}</p>${[0, 1, 2, 3, 4].filter(j => j < f.ranked.length).map(j => { const p = S.xray ? f.p[j] : Math.exp(d.logit[f.ranked[j]]); return `<div class="alt p-pred"><code>${esc(visibleText(localTokenName(f.ranked[j])))}</code><div class="bar"><i style="width:${p * 100}%"></i></div><span class="mono">${pct(p)}</span></div>`; }).join('')}` : ''}<p>${openLink('next', tx('Vedi la classifica', 'See the ranking'))}</p>`],
    pick: [tx('Campionamento', 'Sampling'), `<p>${tx(`Non fa parte della rete: estrae un token secondo le probabilità. Il token si aggiunge al testo e il giro ricomincia dal basso. Una risposta lunga è questo ciclo ripetuto centinaia di volte.`, `It is not part of the network: it draws a token according to the probabilities. The token is added to the text and the loop starts again from the bottom. A long answer is this loop repeated hundreds of times.`)}</p><p><button class="link" id="draw-loop">${tx(`Estrai un token e rifai il giro`, `Draw a token and go around again`)}</button> · ${openLink('sampling', tx('Come si sceglie', 'How the choice is made'))}</p>`] };
  const [t, x] = n[S.node] || n.mix; return `<h3>${t}</h3>${x}`;
}
function renderDiagram(s) {
  S.block = Math.min(S.block, s.blocks.length - 1); const b = s.blocks[S.block];
  $('#title-b').textContent = `${tx(`Layer ${b.layers.join(' e ')}: `, `Layer ${b.layers.join(' and ')}: `)}${(KINDS[b.mix] || UNKNOWN)[1]}${b.ffn ? ' + ' + KINDS[b.ffn][1] : ''}`;
  $('#tower').innerHTML = tower(s, b);
  if (!$(`#tower [data-node="${S.node}"]`)) { S.node = 'mix'; $('#tower').innerHTML = tower(s, b); } // part missing in this block or model
  $('#panel').innerHTML = panel(s, b);
  document.querySelectorAll('[data-block]').forEach(e => e.setAttribute('aria-pressed', +e.dataset.block === S.block));
}
function comparison2017(s) { // what has changed since the figure in "Attention Is All You Need"
  const mix = kindsOf(s, 'mix'), n = s.blocks, before = n.every(b => b.norms.before_mix), after = n.some(b => b.norms.after_mix);
  const r = [[tx('Struttura', 'Structure'), tx('Encoder e decoder, per tradurre', 'Encoder and decoder, for translation'), decision() ? tx('Solo decoder: sceglie fra opzioni date', 'Decoder only: chooses among given options') : !s.causal ? tx('Solo encoder: legge in entrambe le direzioni e dà un vettore', 'Encoder only: reads in both directions and gives a vector') : givesVector(s) ? tx('Solo decoder, senza l\'uscita: dà un vettore, non un testo', 'Decoder only, without the output: gives a vector, not a text') : tx('Solo decoder: continua un testo', 'Decoder only: continues a text')], [tx('Blocchi', 'Blocks'), tx('6 + 6, tutti uguali fra loro', '6 + 6, all alike'), `${n.length}${new Set(n.map(b => b.mix + b.ffn)).size > 1 ? tx(`, di ${new Set(n.map(b => b.mix + b.ffn)).size} tipi diversi`, `, of ${new Set(n.map(b => b.mix + b.ffn)).size} different types`) : tx(', tutti uguali', ', all alike')}${s.loop ? tx(`, in parte ripetuti ${s.loop.times} volte`, `, some repeated ${s.loop.times} times`) : ''}`],
    ['Attention', tx('Completa, 8 head', 'Full, 8 heads'), mix.map(k => KINDS[k][1].toLowerCase()).join(tx(' e ', ' and ')) + (s.Hkv < s.H ? tx(`; ${s.H} head di Q su ${s.Hkv} di K e V`, `; ${s.H} Q heads on ${s.Hkv} K and V heads`) : '')], [tx('Posizione', 'Position'), tx('Sommata agli embedding', 'Added to the embeddings'), { rope: tx('Rotazione di Q e K (RoPE)', 'Rotation of Q and K (RoPE)'), relative: tx('Punteggio per ogni distanza', 'A score for each distance'), added: tx('Sommata agli embedding, come nel 2017', 'Added to the embeddings, as in 2017'), none: tx('Non indicata all\'attention completa (NoPE)', 'Not given to full attention (NoPE)') }[s.position] || tx('Non indicata nel file', 'Not stated in the file')],
    [tx('Normalizzazione', 'Normalization'), tx('LayerNorm, dopo la somma', 'LayerNorm, after the sum'), `${s.norm_type}, ${n.every(b => b.norms.after_sum_mix) ? tx('dopo la somma, come nel 2017', 'after the sum, as in 2017') : before && after ? tx('prima e dopo ogni pezzo', 'before and after each part') : before ? tx('prima di ogni pezzo', 'before each part') : tx('dopo ogni pezzo', 'after each part')}`], [tx('Elaborazione', 'Processing'), tx('MLP a due strati con ReLU', 'Two-layer MLP with ReLU'), kindsOf(s, 'ffn').map(k => k === 'mlp' ? (n.some(b => b.ffn === 'mlp' && b.gated_net) ? tx('MLP con cancello', 'Gated MLP') : 'MLP') : tx(`${s.experts?.n ?? ''} esperti`, `${s.experts?.n ?? ''} experts`)).join(tx(' e ', ' and '))]];
  return `<h3>${tx(`Che cosa è cambiato dalla figura del 2017</h3><p>Lo schema segue la stessa logica della celebre figura di "Attention Is All You Need". Queste sono le differenze di ${esc(S.model)}.</p>`, `What has changed since the 2017 figure</h3><p>The diagram follows the same logic as the famous figure in "Attention Is All You Need". These are the differences in ${esc(S.model)}.</p>`)}<div class="scx"><table><thead><tr><th></th><th>${tx(`Transformer originale`, `Original transformer`)}</th><th>${esc(S.model)}</th></tr></thead><tbody>${r.map(x => `<tr><td><b>${x[0]}</b></td><td>${x[1]}</td><td>${x[2]}</td></tr>`).join('')}</tbody></table></div>`;
}

VIEWS.architecture = async v => {
  const m = S.model, d = S.data;
  if (!S.structures[m]) v.innerHTML = tx('<p class="note">Leggo la struttura del modello…</p>', '<p class="note">Reading the model structure…</p>');
  let s; try { s = await structureOf(m); } catch (e) { if (S.model === m && S.tab === 'architecture') v.innerHTML = `${tx(`<h2>Architettura</h2><p>Non riesco a leggere la struttura di ${esc(m)}: `, `<h2>Architecture</h2><p>Cannot read the structure of ${esc(m)}: `)}${esc(e.message)}</p>`; return; }
  if (S.model !== m || S.tab !== 'architecture' || S.data !== d) return;
  const L = s.blocks.length, mx = d.measures && Math.max(...d.measures.flatMap(x => [x[1], x[2]])), P = s.parts, notes = blockNotes(s);
  const entries = [['embedding', 'Embedding', 'tok', tx('una riga per ogni token del vocabolario', 'one row for each vocabulary token')], ['attention', 'Attention', 'att', tx('le matrici di Q, K, V e dell\'uscita', 'the Q, K, V and output matrices')], ['linear', tx('Attention lineare', 'Linear attention'), 'lin', tx('le matrici che aggiornano il riassunto', 'the matrices that update the summary')], ['ssm', 'State space', 'lin', tx('le matrici che aggiornano lo stato', 'the matrices that update the state')], ['mlp', 'MLP', 'mlp', tx('i neuroni che elaborano ogni token', 'the neurons that process each token')],
    ['experts', tx('Esperti', 'Experts'), 'exp', tx('le MLP piccole e chi le sceglie', 'the small MLPs and what chooses them')], ['memory', tx('Memoria di n-grammi', 'N-gram memory'), 'q', tx('tabella di sequenze di token', 'table of token sequences')], ['links', tx('Collegamenti', 'Connections'), 'res', tx('gestiscono i flussi del residuo', 'manage the residual streams')], ['norm', tx('Normalizzazioni', 'Normalizations'), 'norm', tx('fattori di scala', 'scaling factors')], ['other', tx('Non riconosciuti', 'Unrecognized'), 'norm', tx('pezzi che LLM Anatomy non sa descrivere', 'parts LLM Anatomy cannot describe')], ['output', tx('Uscita', 'Output'), 'pred', tx('una riga per ogni token del vocabolario', 'one row for each vocabulary token')]].filter(x => P[x[0]]);
  v.innerHTML = `${tx(`<h2>L'architettura di ${esc(m)}</h2>`, `<h2>The architecture of ${esc(m)}</h2>`)}
    <p>${tx(`Lo schema si legge <b>dal basso verso l'alto</b>: il testo entra sotto, ${givesVector(s) ? 'un vettore che ne riassume il significato' : decision() ? 'la probabilità di ogni opzione' : 'la probabilità del prossimo token'} esce sopra. È disegnato con i dati del file di ${esc(m)}: ogni pezzo c'è solo se c'è nel modello.${S.xray || !d.logit.length ? '' : ' Ollama non mostra i calcoli interni, quindi i valori sulla tua frase si vedono solo all\'uscita.'}`, `Read the diagram <b>from bottom to top</b>: the text goes in at the bottom, ${givesVector(s) ? 'a vector that summarizes its meaning' : decision() ? 'the probability of each option' : 'the probability of the next token'} comes out at the top. It is drawn with the data in the file of ${esc(m)}: a part is there only if the model has it.${S.xray || !d.logit.length ? '' : ' Ollama does not expose the internal computations, so values for your sentence appear only at the output.'}`)}</p>
    <h3>${tx(`1. Scegli un layer`, `1. Choose a layer`)}</h3><p class="note">${tx(`I ${L} blocchi, nell'ordine reale${s.numbered && s.numbered !== L ? `. Il file numera attention e MLP separatamente e ne conta ${s.numbered}` : ''}.`, `The ${L} blocks, in their real order${s.numbered && s.numbered !== L ? `. The file numbers attention and MLP separately and counts ${s.numbered}` : ''}.`)}</p>${blockStrip(s, true)}
    <h3>${tx(`2. Guarda com'è collegato, e clicca un pezzo per aprirlo`, `2. See how it is connected, and click a part to open it`)}</h3><p class="note" id="title-b"></p>
    <div class="diagram-grid"><div class="scx" id="tower"></div><div id="panel" aria-live="polite"></div></div>
    ${notes.length ? `<h3>${tx(`Particolarità di questo modello`, `What is special about this model`)}</h3><ul>${notes.map(x => `<li>${x}</li>`).join('')}</ul>` : ''}
    ${comparison2017(s)}
    ${S.xray ? `<h3>${tx(`Chi scrive di più sulla tua frase`, `Who writes the most on your sentence`)}</h3><p class="note">${tx(`Quanto aggiungono al residuo dell'ultimo token <span class="lg a"></span> attention e <span class="lg m"></span> MLP in ogni layer. Clic per aprire i valori.`, `How much <span class="lg a"></span> attention and <span class="lg m"></span> MLP add to the residual of the last token in each layer. Click to open the values.`)}</p>
    <div class="stack" style="margin-left:0">${d.measures.map((x, l) => `<button data-layer="${l}" ${tx(`aria-label="Apri il layer ${l}"`, `aria-label="Open layer ${l}"`)} title="layer ${l} · attention ${num(x[1], 1)} · MLP ${num(x[2], 1)}"><span><i style="height:${x[1] / mx * 100}%"></i><i class="m" style="height:${x[2] / mx * 100}%"></i></span>${l}</button>`).join('')}</div>` : ''}
    <h3>${tx(`Dove stanno i ${mil(s.par)} di parametri</h3><p class="note">I parametri sono i numeri imparati in addestramento: restano fissi mentre il modello scrive.`, `Where the ${mil(s.par)} parameters are</h3><p class="note">Parameters are the numbers learned during training: they stay fixed while the model writes.`)}</p>
    <div class="scx"><table><thead><tr>${tx(`<th>Parte</th><th>Parametri</th><th>Quota</th><th style="width:30%"></th><th>Che cosa sono</th>`, `<th>Part</th><th>Parameters</th><th>Share</th><th style="width:30%"></th><th>What they are</th>`)}</tr></thead><tbody>${entries.map(([k, t, c, x]) => `<tr class="p-${c}"><td><b class="tag">${t}</b></td><td class="n">${mil(P[k])}</td><td class="n">${pct(P[k] / s.par)}</td><td><div class="bar"><i style="width:${P[k] / s.par * 100}%"></i></div></td><td>${x}</td></tr>`).join('')}</tbody></table></div>
    ${Object.keys(s.extra).length ? `<p class="note">${tx(`Il file contiene anche parti fuori da questo percorso: ${[s.extra.media && `${mil(s.extra.media)} di parametri per immagini o audio`, s.extra.future && `${mil(s.extra.future)} per provare a prevedere più token alla volta e andare più veloce`].filter(Boolean).join('; ')}.`, `The file also contains parts outside this path: ${[s.extra.media && `${mil(s.extra.media)} parameters for images or audio`, s.extra.future && `${mil(s.extra.future)} to try predicting several tokens at once and go faster`].filter(Boolean).join('; ')}.`)}</p>` : ''}
    ${provenance()}${S.xray ? source('forward') : ''}`;
  renderDiagram(s);
};

VIEWS.next = v => {
  const d = S.data;
  v.innerHTML = `${tx(`<h2>Prossimo token</h2>`, `<h2>Next token</h2>`)}<div class="with-side"><div>
    <div class="summary" id="sum"></div>
    <div class="row"><label for="n-cont">${tx(`Continuazioni</label>`, `Continuations</label>`)}<select id="n-cont">${[1, 2, 4, 6, 8].map(n => `<option ${n === S.n ? 'selected' : ''}>${n}</option>`).join('')}</select>
      <label for="max">${tx(`Token massimi`, `Max tokens`)}</label><input type="number" id="max" min="1" max="1024" value="${S.max}" style="width:90px">
      <button class="primary" id="generate">${stop ? tx('Ferma', 'Stop') : tx('Genera', 'Generate')}</button></div>
    <div id="cont"></div>
    <div class="row" style="margin:16px 0 8px"><input type="text" id="search" ${tx(`placeholder="Cerca un token o #ID"`, `placeholder="Search a token or #ID"`)} value="${esc(S.search)}" style="flex:1" ${tx(`aria-label="Cerca un token"`, `aria-label="Search a token"`)}>
      <select id="filter" ${tx(`aria-label="Quali token"><option value="all">Tutti i token</option><option value="kept">Solo i tenuti</option><option value="dropped">Solo i tagliati</option>`, `aria-label="Which tokens"><option value="all">All tokens</option><option value="kept">Kept only</option><option value="dropped">Cut only</option>`)}</select></div>
    <p class="note"><span id="count"></span>${tx(`. Fai clic su una riga per aggiungere quel token alla risposta.`, `. Click a row to add that token to the answer.`)}</p>
    <div class="scx"><div style="min-width:620px"><div class="grid-t thead"><span>#</span><span>Token</span><span>Logit</span>${tx(`<span>Probabilità</span><span>Relativa</span><span>Dopo i filtri</span>`, `<span>Probability</span><span>Relative</span><span>After filters</span>`)}</div>
    <div class="scroller" id="scroller" tabindex="0"><div id="body"></div></div></div></div></div>
    <aside class="side"><div class="header">${tx(`<h3>Campionamento</h3>`, `<h3>Sampling</h3>`)}<button class="link" ${tx(`id="reset">Ripristina<`, `id="reset">Reset<`)}/button></div>
    <p class="note">${tx(`Dai logit al token, in quest'ordine: penalità, top-k, temperatura, top-p, min-p. Poi si estrae a sorte fra i rimasti.`, `From logits to token, in this order: penalty, top-k, temperature, top-p, min-p. Then one of the remaining tokens is drawn at random.`)}</p><div id="knobs"></div></aside></div>`;
  knobs();
  $('#filter').value = S.filter;
  $('#scroller').onscroll = rows;
  ranking(); continuations();
};
let F = null, matches = [];
function ranking() {
  const d = S.data; if (!d || S.tab !== 'next' || !$('#sum')) return;
  F = apply_filters(d.logit, S.conf, (d.ids || []).slice(-64));
  if (!d.logit.length) { $('#sum').innerHTML = tx('<p>Il modello considera conclusa la risposta: non c\'è un prossimo token.</p>', '<p>The model considers the answer finished: there is no next token.</p>'); return; }
  let H = 0; for (const p of F.p) if (p > 0) H -= p * Math.log(p);
  const threshold = S.conf.min_p * F.p[0];
  $('#sum').innerHTML = `<div class="big">${tx(`${num(F.keep, 0)} token in gioco`, `${num(F.keep, 0)} tokens in play`)}</div><span class="note">${S.xray ? tx(`su ${num(F.ranked.length, 0)} del vocabolario`, `out of ${num(F.ranked.length, 0)} in the vocabulary`) : tx('sui primi 20 dati da Ollama: percentuali ricalcolate fra questi, quindi più alte del vero', 'among the top 20 given by Ollama: percentages are recomputed over these, so they are higher than the real ones')}</span>
    <div class="bar"><i style="width:${F.mass * 100}%"></i></div>
    <p class="note">${tx(`${pct(1 - F.mass)} di probabilità scartata${S.conf.min_p ? ` · soglia min-p ${pct(threshold)}` : ''} · incertezza: come scegliere fra ${num(Math.exp(H), 1)} token equiprobabili`, `${pct(1 - F.mass)} of probability discarded${S.conf.min_p ? ` · min-p threshold ${pct(threshold)}` : ''} · uncertainty: like choosing among ${num(Math.exp(H), 1)} equally likely tokens`)}</p>`;
  search();
}
const localTokenName = i => S.xray ? tokenName(i) : S.data.names[i];
function search() {
  const q = S.search, n = F.ranked.length; matches = [];
  const id = /^#\d+$/.test(q) ? +q.slice(1) : null, t = q.toLowerCase().replace(/·/g, ' ');
  for (let j = 0; j < n; j++) {
    if (S.filter === 'kept' && j >= F.keep) break;
    if (S.filter === 'dropped' && j < F.keep) continue;
    if (id != null ? F.ranked[j] !== id : t && !localTokenName(F.ranked[j]).toLowerCase().includes(t)) continue;
    matches.push(j);
  }
  $('#count').textContent = tx(`${num(matches.length, 0)} di ${num(n, 0)} token`, `${num(matches.length, 0)} of ${num(n, 0)} tokens`);
  $('#body').style.height = matches.length * 34 + 'px';
  rows();
}
function rows() {
  const s = $('#scroller'), from = Math.max(0, Math.floor(s.scrollTop / 34) - 5), a = Math.min(matches.length, from + 25);
  let h = '';
  for (let r = from; r < a; r++) {
    const j = matches[r], i = F.ranked[j], ok = j < F.keep;
    h += `<div class="grid-t ${ok ? '' : 'excluded'} ${j === F.keep - 1 && F.keep < F.ranked.length ? 'cut' : ''}" style="top:${r * 34}px" data-add="${i}" title="${S.xray ? '#' + i : ''}${j === F.keep - 1 ? tx(' · ultimo prima del taglio', ' · last before the cut') : ''}"><span>${j + 1}</span><span class="tok">${esc(visibleText(localTokenName(i)))}</span><span>${num(F.x[i])}</span><span class="pbar" style="--w:${F.p[j] / F.p[0] * 100}%">${pct(F.p[j])}</span><span>${pct(F.p[j] / F.p[0])}</span><span>${ok ? pct(F.p[j] / F.mass) : '–'}</span></div>`;
  }
  $('#body').innerHTML = h;
}
const tint = r => r === 1 ? '' : `--s:${r == null || r > 20 ? 48 : r > 5 ? 30 : 14}%`;
const spanTok = (g, c, k) => `<span class="g" tabindex="0" data-g="${c},${k}" style="${tint(g.rank)}">${esc(g.t)}</span>`;
function continuations() {
  const el = $('#cont'); if (!el) return;
  if (!S.cont.length) { el.innerHTML = ''; return; }
  el.innerHTML = `<p class="note">${tx(`Passa il mouse su un token per vedere le alternative. Più è colorato, più era in basso in classifica.${S.prefill ? ` Lettura iniziale: ${S.prefill.n_ctx} token in ${num(S.prefill.prefill, 0)} ms, KV cache ${num(S.prefill.kv_mb, 1)} MB; poi un token alla volta.` : ''}`, `Hover over a token to see the alternatives. The stronger the color, the lower it was in the ranking.${S.prefill ? ` Initial reading: ${S.prefill.n_ctx} tokens in ${num(S.prefill.prefill, 0)} ms, KV cache ${num(S.prefill.kv_mb, 1)} MB; then one token at a time.` : ''}`)}</p>
    <div class="cont">${S.cont.map((c, i) => `<div data-c="${i}"><small>#${i + 1} · <span class="ending">${tx(`${c.g.length} token${c.ending ? ' · ' + c.ending : ''}</span>`, `${c.g.length} tokens${c.ending ? ' · ' + c.ending : ''}</span>`)}</small><span class="pre">${esc(c.pre)}</span>${c.g.map((g, k) => spanTok(g, i, k)).join('')}</div>`).join('')}</div>`;
}
let timings = [];
async function generate(n, autorun) {
  if (stop) { stop.abort(); return; }
  const mine = stop = new AbortController(), temp = S.conf.temp || 1, pre = S.answer, idsBefore = S.ids;
  const cont = S.cont = Array.from({ length: autorun ? 1 : n }, () => ({ pre, g: [], ending: '' })); S.prefill = null; timings = [];
  $('#autorun').textContent = tx('Ferma', 'Stop'); $('#draw-one').disabled = true;
  if (S.tab !== 'next') { S.tab = 'next'; }
  render();
  try {
    await stream('generate', request({ conf: S.conf, n: autorun ? 1 : n, max: S.max }), e => {
      if (S.cont !== cont) return mine.abort(); // text or model changed in the meantime
      if (e.prefill != null) { S.prefill = e; continuations(); return; }
      const c = S.cont[e.c]; if (!c) return;
      const box = $(`#cont [data-c="${e.c}"]`);
      if (e.ms) { timings.push(e.ms); if (timings.length > 12) timings.shift(); $('#r-speed').textContent = num(1000 * timings.length / timings.reduce((a, b) => a + b, 0), 1) + ' tok/s'; }
      if (e.ending) c.ending = e.ending;
      else { c.g.push({ ...e, temp }); box?.insertAdjacentHTML('beforeend', spanTok(c.g.at(-1), e.c, c.g.length - 1)); }
      if (box) $('.ending', box).textContent = tx(`${c.g.length} token${c.ending ? ' · ' + c.ending : ''}`, `${c.g.length} tokens${c.ending ? ' · ' + c.ending : ''}`);
      if (autorun && !e.ending) { S.answer = pre + c.g.map(g => g.t).join(''); $('#answer').value = S.answer; }
    }, mine.signal);
  } catch (e) { if (e.name !== 'AbortError') warn(esc(e.message)); }
  for (const c of cont) if (!c.ending) c.ending = tx('interrotta', 'stopped');
  stop = null; $('#autorun').textContent = tx('Continua', 'Continue');
  if (S.cont !== cont) { if (!busy) { renderTop(); render(); } return; }
  if (autorun) { if (S.xray && idsBefore) S.ids = [...idsBefore, ...S.cont[0].g.map(g => g.id)]; refresh(); }
  else { $('#draw-one').disabled = false; render(); }
}

/* ---------- sampling algorithms ---------- */
const NO_FILTER = { temp: 1, top_k: 0, top_p: 1, min_p: 0, rep: 1 };
const ALGORITHMS = [
  ['Greedy', tx('Prende sempre il primo. Ripetibile, ma tende a girare in tondo.', 'Always takes the top token. Repeatable, but tends to go around in circles.'), 'argmax(logit)', { ...NO_FILTER, temp: 0 }],
  [tx('Campionamento puro', 'Pure sampling'), tx('Estrae da tutta la distribuzione. La coda è enorme: ogni token è raro, ma insieme pesano.', 'Draws from the whole distribution. The tail is huge: each token is rare, but together they weigh a lot.'), 'softmax(logit)', { ...NO_FILTER }],
  [tx('Temperatura 0,7', 'Temperature 0.7'), tx('Appuntisce la distribuzione senza scartare nessuno.', 'Sharpens the distribution without discarding anything.'), tx('softmax(logit / 0,7)', 'softmax(logit / 0.7)'), { ...NO_FILTER, temp: .7 }],
  ['Top-k 40', tx('Tiene un numero fisso di token, che il modello sia sicuro o no.', 'Keeps a fixed number of tokens, whether the model is confident or not.'), tx('i primi 40', 'the top 40'), { ...NO_FILTER, top_k: 40 }],
  [tx('Top-p 0,9 (nucleus)', 'Top-p 0.9 (nucleus)'), tx('Tiene il gruppo più piccolo che copre il 90%. Si adatta all\'incertezza.', 'Keeps the smallest group that covers 90%. It adapts to uncertainty.'), tx('Σ p ≥ 0,9', 'Σ p ≥ 0.9'), { ...NO_FILTER, top_p: .9 }],
  [tx('Min-p 0,05', 'Min-p 0.05'), tx('La soglia dipende dal primo: se il modello è sicuro taglia molto, se è incerto poco.', 'The threshold depends on the top token: if the model is confident it cuts a lot, if it is uncertain only a little.'), tx('p ≥ 0,05 · p_max', 'p ≥ 0.05 · p_max'), { ...NO_FILTER, min_p: .05 }],
];
const recent = () => (S.data.ids || []).slice(-64);
VIEWS.sampling = v => {
  const d = S.data;
  if (!d.logit.length) { v.innerHTML = tx('<h2>Algoritmi di sampling</h2><p>Il modello considera conclusa la risposta: non c\'è un token da scegliere.</p>', '<h2>Sampling algorithms</h2><p>The model considers the answer finished: there is no token to choose.</p>'); return; }
  const algorithmRows = ALGORITHMS.map(([t, x, form, c], i) => {
    const f = apply_filters(d.logit, c, []); let H = 0;
    for (let j = 0; j < f.keep; j++) { const p = f.p[j] / f.mass; if (p > 0) H -= p * Math.log(p); }
    return `<tr><td><b>${t}</b><br><span class="note">${x}</span></td><td><code>${form}</code></td><td class="n">${num(f.keep, 0)}</td><td class="n">${pct(1 / f.mass * f.p[0])}</td><td class="n">${num(Math.exp(H), 1)}</td><td><button data-alg="${i}"${tx(`>Usa</button>`, `>Use</button>`)}</td></tr>`;
  }).join('');
  v.innerHTML = `${tx(`<h2>Dai logit al token scelto</h2><p>Il modello finisce il suo lavoro quando ha dato un punteggio (logit) a ogni token. Scegliere è un passo separato, fuori dalla rete: gli stessi logit, con un altro algoritmo, danno un altro testo.${S.xray ? '' : ' Con questo modello si vedono solo i primi 20 token, quindi i numeri sono indicativi.'}</p>`, `<h2>From logits to the chosen token</h2><p>The model's work ends when it has given a score (logit) to every token. Choosing is a separate step, outside the network: the same logits, with another algorithm, give another text.${S.xray ? '' : ' With this model only the top 20 tokens are visible, so the numbers are indicative.'}</p>`)}
    <div class="with-side"><div><h3 style="margin-top:0">${tx(`Che cosa fa ogni passaggio, sui primi 15 token</h3><p class="note">Ogni colonna applica un filtro in più, da sinistra a destra. Le probabilità vengono ricalcolate fra i rimasti.`, `What each step does, on the top 15 tokens</h3><p class="note">Each column applies one more filter, from left to right. Probabilities are recomputed over the remaining tokens.`)}</p>
    <div class="scx" id="steps"></div>
    ${tx(`<h3>L'estrazione</h3><p>Una probabilità del 20% vuol dire una volta su cinque, non "poco probabile". Provalo.</p><button id="thousand" class="primary">Estrai 1.000 volte`, `<h3>The draw</h3><p>A 20% probability means one time out of five, not "unlikely". Try it.</p><button id="thousand" class="primary">Draw 1,000 times`)}</button><div id="result" class="scx"></div></div>
    <aside class="side"><div class="header">${tx(`<h3>Parametri</h3>`, `<h3>Settings</h3>`)}<button class="link" ${tx(`id="reset">Ripristina<`, `id="reset">Reset<`)}/button></div><div id="knobs"></div></aside></div>
    <h3>${tx(`Gli algoritmi a confronto, su questa frase</h3><p class="note">"Scelte equivalenti" misura l'incertezza rimasta: fra quanti token ugualmente probabili è come scegliere. Cambia frase e guarda chi si adatta: top-k 40 tiene sempre 40 token, top-p e min-p no.`, `The algorithms compared, on this sentence</h3><p class="note">"Equivalent choices" measures the remaining uncertainty: how many equally likely tokens it is like choosing among. Change the sentence and see which ones adapt: top-k 40 always keeps 40 tokens, top-p and min-p do not.`)}</p>
    <div class="scx"><table><thead><tr>${tx(`<th>Algoritmo</th><th>Regola</th><th>Token in gioco</th><th>Prob. del primo</th><th>Scelte equivalenti</th>`, `<th>Algorithm</th><th>Rule</th><th>Tokens in play</th><th>Prob. of the top one</th><th>Equivalent choices</th>`)}<th></th></tr></thead><tbody>${algorithmRows}</tbody></table></div>${source('apply_filters')}`;
  knobs(); steps();
};
function steps() {
  const c = S.conf, d = S.data, r = recent(); if (!$('#steps')) return;
  const phases = [[tx('Partenza', 'Start'), {}], [tx('Penalità ', 'Penalty ') + num(c.rep), { rep: c.rep }], ['Top-k ' + (c.top_k || tx('spento', 'off')), { top_k: c.top_k }], [tx('Temperatura ', 'Temperature ') + num(c.temp), { temp: c.temp }],
    ['Top-p ' + (c.top_p < 1 ? num(c.top_p) : tx('spento', 'off')), { top_p: c.top_p }], ['Min-p ' + (c.min_p ? num(c.min_p, 3) : tx('spento', 'off')), { min_p: c.min_p }]];
  let acc = { ...NO_FILTER };
  const col = phases.map(([t, x]) => {
    acc = { ...acc, ...x }; const f = apply_filters(d.logit, acc, r), p = new Map();
    for (let j = 0; j < f.keep; j++) p.set(f.ranked[j], f.p[j] / f.mass);
    return { t, f, p };
  });
  const top_tokens = [...col[0].f.ranked].slice(0, 15), mx = Math.max(...col.map(k => k.f.p[0] / k.f.mass));
  $('#steps').innerHTML = `<table><thead><tr><th>Token</th><th>Logit</th>${col.map(k => `<th>${k.t}</th>`).join('')}</tr></thead><tbody>
    ${top_tokens.map(i => `<tr><td class="tok">${esc(visibleText(localTokenName(i)))}</td><td class="n">${num(d.logit[i])}</td>${col.map(k => k.p.has(i) ? `<td class="n pbar" style="--w:${k.p.get(i) / mx * 100}%">${pct(k.p.get(i))}</td>` : tx('<td class="n" style="color:var(--warm)">fuori</td>', '<td class="n" style="color:var(--warm)">out</td>')).join('')}</tr>`).join('')}
    <tr><td colspan="2" ${tx(`class="note">Token in gioco</td>`, `class="note">Tokens in play</td>`)}${col.map(k => `<td class="n"><b>${num(k.f.keep, 0)}</b></td>`).join('')}</tr></tbody></table>`;
  $('#result').innerHTML = '';
}
function thousand() {
  const f = apply_filters(S.data.logit, S.conf, recent()), tally = new Map(), cum = new Float64Array(f.keep); let a = 0;
  for (let j = 0; j < f.keep; j++) cum[j] = a += f.p[j];
  for (let k = 0; k < 1000; k++) { const u = Math.random() * a; let lo = 0, hi = f.keep - 1; while (lo < hi) { const m = lo + hi >> 1; if (cum[m] > u) hi = m; else lo = m + 1; } tally.set(lo, (tally.get(lo) || 0) + 1); }
  const v = [...tally].sort((x, y) => y[1] - x[1]);
  $('#result').innerHTML = `<p class="note">${tx(`Sono usciti ${num(v.length, 0)} token diversi. I dieci più estratti:`, `${num(v.length, 0)} different tokens came up. The ten drawn most often:`)}</p><table><thead><tr><th>Token</th>${tx(`<th>Usciti</th><th>Attesi</th>`, `<th>Drawn</th><th>Expected</th>`)}</tr></thead><tbody>${v.slice(0, 10).map(([j, n]) => `<tr><td class="tok">${esc(visibleText(localTokenName(f.ranked[j])))}</td><td class="n">${n}</td><td class="n">${num(f.p[j] / f.mass * 1000, 0)}</td></tr>`).join('')}</tbody></table>`;
}

/* drawing vectors and matrices */
const isDark = matchMedia('(prefers-color-scheme: dark)');
const TINTS = { light: { zero: [255, 255, 255], plus: [10, 108, 125], minus: [185, 80, 28], att: [194, 52, 124], future: '#dde4e7' }, dark: { zero: [22, 33, 38], plus: [110, 212, 228], minus: [245, 150, 96], att: [224, 96, 156], future: '#0a1013' } };
const theme = () => TINTS[isDark.matches ? 'dark' : 'light'];
const color = (x, t = theme()) => (x >= 0 ? t.plus : t.minus).map((c, i) => t.zero[i] + (c - t.zero[i]) * Math.abs(x));
isDark.addEventListener('change', () => render());
function drawStrip(c, v, max) {
  max ??= Math.max(1e-9, [...v].map(Math.abs).sort((a, b) => a - b)[Math.floor(v.length * .98)]);
  c.width = v.length; c.height = 1;
  const g = c.getContext('2d'), im = g.createImageData(v.length, 1);
  const t = theme();
  v.forEach((x, i) => { const [r, gg, b] = color(Math.max(-1, Math.min(1, x / max)), t); im.data.set([r, gg, b, 255], i * 4); });
  g.putImageData(im, 0, 0);
}
function heatmap(c, a, n, side = 1) {
  c.width = c.height = n * side;
  const g = c.getContext('2d'), t = { ...theme(), plus: theme().att };
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const x = j > i ? null : Math.sqrt(a[i * n + j]);
    g.fillStyle = x == null ? t.future : `rgb(${color(x, t).map(Math.round)})`;
    g.fillRect(j * side, i * side, side, side);
  }
}
const vecRow = (id, t, note, p) => `<div class="vecRow ${p ? 'p-' + p : ''}"><span>${t}</span><canvas class="str" id="${id}"></canvas><span class="mono">${note}</span></div>`;
const vecLength = v => Math.sqrt(v.reduce((s, x) => s + x * x, 0));
const chipsHtml = ids => ids.map(i => `<code>${esc(visibleText(tokenName(i)))}</code>`).join(' ');
const tokenPicker = pos => `<div class="chips" id="positions">${S.data.ids.map((i, k) => `<button data-pos="${k}" ${tx(`class="${k === pos ? 'sel' : ''}" title="posizione ${k}"`, `class="${k === pos ? 'sel' : ''}" title="position ${k}"`)}>${esc(visibleText(tokenName(i)))}</button>`).join('')}</div>`;
const layerControl = () => `<div class="row"><button id="l-" ${tx(`aria-label="Layer precedente"`, `aria-label="Previous layer"`)}>‹</button><label for="lay">Layer <span class="mono">${S.layer}${tx(`</span> di ${S.data.card.L - 1}</label>`, `</span> of ${S.data.card.L - 1}</label>`)}<input type="range" id="lay" min="0" max="${S.data.card.L - 1}" value="${S.layer}"><button id="l+" ${tx(`aria-label="Layer successivo"`, `aria-label="Next layer"`)}>›</button></div>`;
const currentPos = () => S.pos ?? S.data.ids.length - 1;
async function load(v, route, extra) { // requests data for a view and discards outdated answers
  const myRun = ++viewRunId;
  if (!v.childElementCount || v.dataset.forKey !== S.tab) v.innerHTML = tx('<p class="note">Calcolo…</p>', '<p class="note">Computing…</p>');
  v.dataset.forKey = S.tab;
  if (busy) return null; // refresh() takes care of redrawing
  try { const d = await api(route, request(extra)); return myRun === viewRunId && !busy ? d : null; }
  catch (e) { if (myRun === viewRunId) warn(esc(e.message)); return null; }
}

VIEWS.layer = async v => {
  const d = await load(v, 'lens'); if (!d) return;
  const ids = S.data.ids, L = S.data.card.L;
  const first = d.trail.findIndex((x, i) => d.trail.slice(i).every(y => y[1] === 1));
  const mx = Math.max(...S.data.measures.map(m => Math.max(m[1], m[2])));
  v.innerHTML = `${tx(`<h2>Il viaggio in tutti i layer</h2>
    <p>Ogni riga è un layer, ogni colonna un token del testo. La casella dice: <b>se il modello si fermasse qui, che token verrebbe dopo?</b> Più è colorata, più ne è sicuro. Questa tecnica si chiama <i>logit lens</i>; nei primi layer è poco leggibile, perché quei vettori non sono ancora pensati per l'uscita.</p>`, `<h2>The journey through all the layers</h2>
    <p>Each row is a layer, each column a token of the text. The cell says: <b>if the model stopped here, which token would come next?</b> The stronger the color, the more confident it is. This technique is called <i>logit lens</i>; in the first layers it is hard to read, because those vectors are not yet meant for the output.</p>`)}
    <p>${tx(`Previsione finale: <code>${esc(visibleText(tokenName(d.final)))}</code>. ${first < 0 ? '' : first === L ? 'Diventa la prima scelta solo dopo l\'ultimo layer.' : `È stabilmente la prima scelta ${first ? `dopo il layer ${first - 1}` : 'fin dall\'inizio'}.`}`, `Final prediction: <code>${esc(visibleText(tokenName(d.final)))}</code>. ${first < 0 ? '' : first === L ? 'It becomes the first choice only after the last layer.' : `It is steadily the first choice ${first ? `after layer ${first - 1}` : 'from the very start'}.`}`)}</p>
    <div class="scx"><table class="lens"><thead><tr>${tx(`<th>dopo</th>`, `<th>after</th>`)}${d.pos.map(p => `${tx(`<th title="posizione ${p}">`, `<th title="position ${p}">`)}${esc(visibleText(tokenName(ids[p])))}</th>`).join('')}</tr></thead>
    <tbody>${d.grid.map((r, l) => `<tr><th>${l ? 'layer ' + (l - 1) : tx('ingresso', 'input')}</th>${r.map(([i, p], k) => `<td><button data-cell="${Math.max(0, l - 1)},${d.pos[k]}" style="background:color-mix(in srgb,var(--accent) ${Math.round(4 + p * 96)}%,var(--surface));color:${p > .55 ? 'var(--on-accent)' : 'inherit'}" title="${esc(visibleText(tokenName(i)))} ${pct(p)}">${esc(visibleText(tokenName(i)))}</button></td>`).join('')}</tr>`).join('')}</tbody></table></div>
    <p class="note">${ids.length > d.pos.length ? tx(`Ultime ${d.pos.length} posizioni. `, `Last ${d.pos.length} positions. `) : ''}${tx(`Clic su una casella per aprire quel layer e quel token.`, `Click a cell to open that layer and that token.`)}</p>
    <h3>${tx(`Chi scrive di più, layer per layer</h3><p>Lunghezza di ciò che attention e MLP sommano al vettore dell'ultimo token, e posto in classifica della previsione finale in quel punto.`, `Who writes the most, layer by layer</h3><p>Length of what attention and MLP add to the vector of the last token, and rank of the final prediction at that point.`)}</p>
    <div class="scx"><table><thead><tr><th>Layer</th><th style="width:28%">Attention</th><th style="width:28%">${experts() ? tx('Esperti', 'Experts') : 'MLP'}</th>${tx(`<th>Lunghezza del residuo</th><th>Prob. di <code>`, `<th>Length of the residual</th><th>Prob. of <code>`)}${esc(visibleText(tokenName(d.final)))}</code></th>${tx(`<th>Posto</th></tr></thead><tbody>`, `<th>Rank</th></tr></thead><tbody>`)}
    ${S.data.measures.map((m, l) => `<tr><td>${l}</td>${[m[1], m[2]].map((x, k) => `<td><div class="bar p-${k ? 'mlp' : 'att'}" title="${num(x)}"><i style="width:${x / mx * 100}%"></i></div></td>`).join('')}<td class="n">${num(m[3], 1)}</td><td class="n">${pct(d.trail[l + 1][0])}</td><td class="n">${rankLabel(d.trail[l + 1][1])}</td></tr>`).join('')}</tbody></table></div>`;
};

/* ---------- router of mixture-of-experts models ---------- */
const ROUTER_ROWS = 40; // last tokens shown in the map
VIEWS.router = async v => {
  const pos = currentPos(), d = await load(v, 'router'); if (!d) return;
  const c = S.data.card, ids = S.data.ids, [L, T, n] = d.shares.f, q = vector(d.shares), l = Math.min(S.layer, L - 1), even = c.active / n;
  const row = (la, t) => q.subarray((la * T + t) * n, (la * T + t + 1) * n), mine = row(l, pos);
  const chosen = [...mine.keys()].filter(e => mine[e] > 0).sort((a, b) => mine[b] - mine[a]);
  const uses = Array.from({ length: n }, (_, e) => { let k = 0; for (let t = 0; t < T; t++) k += q[(l * T + t) * n + e] > 0; return k / T; });
  const order = [...uses.keys()].sort((a, b) => uses[b] - uses[a]), idle = uses.filter(x => !x).length;
  const cell = (x, e) => `<td ${tx(`title="esperto ${e}: ${x ? pct(x) : 'non scelto'}"`, `title="expert ${e}: ${x ? pct(x) : 'not chosen'}"`)} style="${x ? `background:color-mix(in srgb,var(--tint) ${Math.round(18 + Math.min(1, x * 2) * 82)}%,var(--surface))` : ''}"></td>`;
  const routerMap = (name, rows) => `<div class="scx"><table class="experts"><caption>${name}</caption><thead><tr><th></th>${uses.map((_, e) => `<th scope="col">${e}</th>`).join('')}</tr></thead><tbody>${rows.map(([header, r, sel]) => `<tr class="${sel ? 'sel' : ''}"><th scope="row">${header}</th>${[...r].map(cell).join('')}</tr>`).join('')}</tbody></table></div>`;
  const bars = (l, x, mx) => l.map(e => `<div class="row-e">${tx(`<span>esperto ${e}</span>`, `<span>expert ${e}</span>`)}<div class="bar"><i style="width:${x[e] / mx * 100}%"></i></div><b class="mono">${pct(x[e])}</b></div>`).join('');
  const from = Math.max(0, T - ROUTER_ROWS), tok = t => esc(visibleText(tokenName(ids[t])));
  v.innerHTML = `${tx(`<h2>Il router: chi lavora su ogni token</h2>
    <p>In questo modello ogni layer ha <b>${n} esperti</b>, cioè ${n} piccole MLP. Il router dà un punteggio a tutti, <b>accende i ${c.active} più alti</b> e trasforma i loro punteggi in pesi che sommano a 100%. Gli altri non fanno nessun conto: per questo un modello a esperti è più veloce di quanto direbbe la sua dimensione.</p>`, `<h2>The router: who works on each token</h2>
    <p>In this model every layer has <b>${n} experts</b>, that is ${n} small MLPs. The router scores them all, <b>turns on the top ${c.active}</b> and turns their scores into weights that sum to 100%. The others compute nothing: that is why a mixture-of-experts model is faster than its size suggests.</p>`)}
    ${layerControl()}${S.disabled.has(l + '.mlp') ? tx('<p class="note">Gli esperti di questo layer sono spenti: il router sceglie, ma la loro uscita viene azzerata.</p>', '<p class="note">The experts of this layer are switched off: the router still chooses, but their output is set to zero.</p>') : ''}
    <h3>${tx(`1. Gli esperti scelti per ogni token</h3><p class="note">Ogni riga è un token${from ? ` (gli ultimi ${ROUTER_ROWS} di ${T})` : ''}, ogni colonna un esperto. Casella vuota = spento; più è scura, più conta. Clic su un token per seguirlo.`, `1. The experts chosen for each token</h3><p class="note">Each row is a token${from ? ` (the last ${ROUTER_ROWS} of ${T})` : ''}, each column an expert. Empty cell = off; the darker, the more it counts. Click a token to follow it.`)}</p>
    ${routerMap(`Layer ${l}`, Array.from({ length: T - from }, (_, i) => from + i).map(t => [`${tx(`<button data-pos="${t}" title="posizione ${t}">`, `<button data-pos="${t}" title="position ${t}">`)}${tok(t)}</button>`, row(l, t), t === pos]))}
    <div class="two"><div><h3>${tx(`2. Il token <code>${tok(pos)}</code></h3><p class="note">I ${chosen.length} esperti accesi nel layer ${l} e quanto pesa ognuno.`, `2. The token <code>${tok(pos)}</code></h3><p class="note">The ${chosen.length} experts turned on in layer ${l} and how much each one weighs.`)}</p>${bars(chosen, mine, mine[chosen[0]])}</div>
    <div><h3>${tx(`3. Chi lavora di più</h3><p class="note">Su quanti dei ${T} token viene acceso ogni esperto, nel layer ${l}. Se si dividessero il lavoro in parti uguali sarebbe ${pct(even)} per tutti.`, `3. Who works the most</h3><p class="note">For how many of the ${T} tokens each expert is turned on, in layer ${l}. If they shared the work equally it would be ${pct(even)} for everyone.`)}</p>${bars(order.slice(0, 8), uses, 1)}
      <p class="note">${tx(`${idle === 1 ? 'Un esperto non è mai stato acceso.' : idle ? `${idle} esperti su ${n} non sono mai stati accesi.` : 'Tutti gli esperti sono stati accesi almeno una volta.'} Con testi corti è normale che il lavoro sia diviso in modo irregolare.`, `${idle === 1 ? 'One expert was never turned on.' : idle ? `${idle} of ${n} experts were never turned on.` : 'Every expert was turned on at least once.'} With short texts it is normal for the work to be split unevenly.`)}</p></div></div>
    <h3>${tx(`4. Lo stesso token, layer per layer</h3><p class="note">Il percorso di <code>${tok(pos)}</code> attraverso il modello. Lo stesso numero in due layer diversi indica due esperti diversi: ogni layer ha i suoi. Clic su un layer per aprirlo.`, `4. The same token, layer by layer</h3><p class="note">The path of <code>${tok(pos)}</code> through the model. The same number in two different layers means two different experts: each layer has its own. Click a layer to open it.`)}</p>
    ${routerMap(tx(`Token in posizione ${pos}`, `Token at position ${pos}`), Array.from({ length: L }, (_, la) => [`<button data-lay="${la}">layer ${la}</button>`, row(la, pos), la === l]))}
    <p>${tx(`Gli esperti non hanno un mestiere assegnato: si dividono il lavoro da soli durante l'addestramento, spesso in base a tipi di parole o di segni più che ad argomenti. Prova a scrivere numeri, codice o un'altra lingua e guarda quali colonne si accendono.`, `Experts have no assigned job: they split the work by themselves during training, often by type of word or symbol rather than by topic. Try writing numbers, code or another language and see which columns light up.`)}</p>
    ${source('dispatch')}`;
};

let A = null;
VIEWS.attention = async v => {
  await structureOf(S.model).catch(() => {});
  const pos = currentPos(), d = await load(v, 'attention', { layer: S.layer, head: S.head, pos }); if (!d) return;
  const c = S.data.card, ids = S.data.ids, T = ids.length, y = v.scrollTop;
  A = { d, T, weights: vector(d.weights), points: vector(d.scores), q: vector(d.q), q_r: vector(d.q_r), k: vector(d.k_r), v: vector(d.v), z: vector(d.z), x: vector(d.x), hd: c.hd };
  const row = A.weights.subarray(pos * T, pos * T + T), mini = vector(d.mini), n = d.mini.f[1], mn = Math.max(...d.norms);
  A.sel = row.indexOf(Math.max(...row));
  A.side = Math.max(2, Math.min(22, Math.floor(560 / T)));
  const nv = j => vecLength(A.v.subarray(j * A.hd, (j + 1) * A.hd));
  v.innerHTML = `${tx(`<h2>Attention: chi guarda chi</h2>
    <p>L'attention è l'unico punto in cui i token si parlano. Ogni token crea tre vettori: <b class="tag p-q">Q</b> (query, che cosa cerco), <b class="tag p-k">K</b> (key, che etichetta espongo) e <b class="tag p-v">V</b> (value, che cosa consegno). Q di un token si confronta con le K di quelli prima; il risultato decide quanto prendere dei loro V.</p>`, `<h2>Attention: who looks at whom</h2>
    <p>Attention is the only place where tokens talk to each other. Each token creates three vectors: <b class="tag p-q">Q</b> (query, what I look for), <b class="tag p-k">K</b> (key, the label I show) and <b class="tag p-v">V</b> (value, what I deliver). A token's Q is compared with the Ks of those before it; the result decides how much of their Vs to take.</p>`)}
    ${layerControl()}
    <h3>${tx(`1. Scegli una head</h3><p class="note">${c.H} head lavorano in parallelo, ognuna con le sue Q, K, V${c.Hkv < c.H ? ` (qui K e V sono condivise a gruppi di ${c.H / c.Hkv})` : ''}. La barra dice quanto ognuna scrive sul token scelto.${d.is_global ? '' : ` In questo layer si vedono solo gli ultimi ${c.window} token.`}`, `1. Choose a head</h3><p class="note">${c.H} heads work in parallel, each with its own Q, K, V${c.Hkv < c.H ? ` (here K and V are shared by groups of ${c.H / c.Hkv})` : ''}. The bar shows how much each one writes on the chosen token.${d.is_global ? '' : ` In this layer only the last ${c.window} tokens are visible.`}`)}</p>
    <div class="heads">${d.norms.map((x, h) => `<button data-head="${h}" class="${h === d.head ? 'sel' : ''}" ${tx(`title="scrive ${num(x)}"`, `title="writes ${num(x)}"`)}><canvas data-mini="${h}"></canvas><span>head ${h}</span><span class="bar" style="width:58px;margin:0"><i style="width:${x / mn * 100}%"></i></span></button>`).join('')}</div>
    <h3>${tx(`2. Scegli il token che guarda`, `2. Choose the token that looks`)}</h3>${tokenPicker(pos)}
    <div class="two"><div><h3>${tx(`Matrice dei pesi · head ${d.head}</h3><p class="note">Riga = token che guarda, colonna = token guardato. Il triangolo vuoto è il futuro, vietato dalla maschera causale. Clic per scegliere.`, `Weight matrix · head ${d.head}</h3><p class="note">Row = token that looks, column = token looked at. The empty triangle is the future, forbidden by the causal mask. Click to choose.`)}</p>
      <div class="scx"><canvas id="matrix" style="cursor:crosshair"></canvas></div></div>
    <div>${tx(`<h3>Dove guarda <code>`, `<h3>Where it looks: <code>`)}${esc(visibleText(tokenName(ids[pos])))}</code></h3><div class="keys"><table><thead><tr><th>Token</th>${tx(`<th title="prodotto fra Q e K, già moltiplicato per la scala">Q·K scalato</th><th>Peso</th><th></th><th title="lunghezza del vettore V">`, `<th title="product of Q and K, already multiplied by the scale">Scaled Q·K</th><th>Weight</th><th></th><th title="length of the V vector">`)}|V|</th></tr></thead><tbody>
      ${[...row].slice(0, pos + 1).map((w, j) => `<tr data-k="${j}"><td class="tok">${esc(visibleText(tokenName(ids[j])))}</td><td class="n">${num(A.points[j])}</td><td class="n">${pct(w)}</td><td style="width:35%"><div class="bar"><i style="width:${w * 100}%"></i></div></td><td class="n">${num(nv(j), 1)}</td></tr>`).join('')}</tbody></table></div></div></div>
    <h3>${tx(`3. Il conto, con i numeri veri</h3><p class="note">Ogni strisciolina è un vettore: petrolio positivo, ruggine negativo.`, `3. The computation, with the real numbers</h3><p class="note">Each strip is a vector: teal is positive, rust is negative.`)}</p>
    ${vecRow('s-x', tx(`x · ingresso normalizzato`, `x · normalized input`), 'd=' + c.d)}
    ${vecRow('s-q', `Q = x · W<sub>Q</sub>${S.structures[S.model]?.qk_norm ? tx(', normalizzato', ', normalized') : ''}`, 'hd=' + c.hd, 'q')}${vecRow('s-qr', tx('Q dopo RoPE', 'Q after RoPE'), tx('posizione ', 'position ') + pos, 'q')}
    <p>${tx(`RoPE ruota Q e K secondo la posizione: così il loro prodotto dipende anche da quanto sono distanti i due token. V non viene ruotato.`, `RoPE rotates Q and K according to position: this way their product also depends on how far apart the two tokens are. V is not rotated.`)}</p>
    <div id="pair"></div>
    <h3>${tx(`4. Somma e uscita</h3><p>Softmax trasforma i punteggi in pesi che sommano a 100%. L'uscita Z è la media dei V secondo quei pesi; W<sub>O</sub> la riporta a d=${c.d} e la somma al residuo.`, `4. Sum and output</h3><p>Softmax turns the scores into weights that sum to 100%. The output Z is the average of the Vs by those weights; W<sub>O</sub> brings it back to d=${c.d} and adds it to the residual.`)}</p>
    ${vecRow('s-z', tx('Z = Σ peso · V', 'Z = Σ weight · V'), '|Z|=' + num(vecLength(A.z), 1), 'att')}
    ${embedding() ? '' : `<p>${tx(`Presa da sola, questa head spinge verso: `, `Taken alone, this head pushes towards: `)}${chipsHtml(d.promoted)}. <button class="link" data-toggle="${d.layer}.h${d.head}">${S.disabled.has(`${d.layer}.h${d.head}`) ? tx('Riaccendila', 'Switch it back on') : tx('Spegnila e guarda cosa cambia', 'Switch it off and see what changes')}</button></p>`}
    ${source('layer')}`;
  v.querySelectorAll('[data-mini]').forEach(e => heatmap(e, mini.subarray(e.dataset.mini * n * n, (+e.dataset.mini + 1) * n * n), n));
  drawStrip($('#s-x'), A.x); drawStrip($('#s-q'), A.q); drawStrip($('#s-qr'), A.q_r); drawStrip($('#s-z'), A.z);
  const m = $('#matrix'); heatmap(m, A.weights, T, A.side);
  const g = m.getContext('2d'); g.strokeStyle = isDark.matches ? '#fff' : '#15242c'; g.lineWidth = 1.5; g.strokeRect(0, pos * A.side, (pos + 1) * A.side, A.side);
  pair();
};
function pair() {
  const { d, sel: j, hd } = A, k = A.k.subarray(j * hd, (j + 1) * hd), val = A.v.subarray(j * hd, (j + 1) * hd), ids = S.data.ids;
  document.querySelectorAll('[data-k]').forEach(r => r.classList.toggle('sel', +r.dataset.k === j));
  const prod = A.q_r.map((x, i) => x * k[i]), sim = prod.reduce((a, b) => a + b, 0);
  $('#pair').innerHTML = `${tx(`<p>Confronto fra <code>${esc(visibleText(tokenName(ids[d.pos])))}</code> e <code>${esc(visibleText(tokenName(ids[j])))}</code> <span class="note">(scegli un'altra riga nella tabella sopra)`, `<p>Comparison between <code>${esc(visibleText(tokenName(ids[d.pos])))}</code> and <code>${esc(visibleText(tokenName(ids[j])))}</code> <span class="note">(choose another row in the table above)`)}</span></p>
    ${vecRow('s-k', `K = x · W<sub>K</sub>, ${tx(`${S.structures[S.model]?.qk_norm ? 'normalizzato, ' : ''}dopo RoPE`, `${S.structures[S.model]?.qk_norm ? 'normalized, ' : ''}after RoPE`)}`, tx('posizione ', 'position ') + j, 'k')}${vecRow('s-p', tx('Q × K, dimensione per dimensione', 'Q × K, dimension by dimension'), tx('somma ', 'sum ') + num(sim))}
    <p class="mono">${num(sim)} × ${num(d.scale, 4)} ${tx(`(cioè 1/`, `(that is 1/`)}${S.structures[S.model]?.scale ? num(1 / d.scale, 0) : '√' + num(1 / d.scale ** 2, 0)}) = ${num(sim * d.scale)} → softmax → ${pct(A.weights[d.pos * A.T + j])}</p>${vecRow('s-v', `V = x · W<sub>V</sub>`, tx('pesato ', 'weighted ') + pct(A.weights[d.pos * A.T + j]), 'v')}`;
  drawStrip($('#s-k'), k); drawStrip($('#s-p'), prod); drawStrip($('#s-v'), val);
}

VIEWS.block = async v => {
  const pos = currentPos(), d = await load(v, 'block', { layer: S.layer, pos }); if (!d) return;
  const c = S.data.card, s = d.stages, T = S.data.ids.length;
  const st = (k, t, text, res) => `<div class="stage p-${{ attn: 'att', mlp: 'mlp', h: 'norm', h2: 'norm' }[k] || 'res'} ${res ? 'res' : ''}"><div class="header"><b>${t}</b><span class="mono muted">d=${c.d} · ${tx(`lunghezza ${num(s[k].length, 1)}`, `length ${num(s[k].length, 1)}`)}</span></div><canvas class="str" id="b-${k}"></canvas><p>${text}</p>
    ${s[k].top_tokens && !embedding() ? `<p class="note">${tx(`Se il modello finisse qui: `, `If the model ended here: `)}${s[k].top_tokens.map(([i, p]) => `<code>${esc(visibleText(tokenName(i)))}</code> ${pct(p)}`).join(' · ')}</p>` : ''}${s[k].promoted && !embedding() ? `<p class="note">${tx(`Spinge verso: `, `Pushes towards: `)}${chipsHtml(s[k].promoted)}</p>` : ''}</div>`;
  const gem = c.arch === 'gemma3' ? tx(', poi un\'altra RMSNorm', ', then another RMSNorm') : '';
  v.innerHTML = `<div class="header">${tx(`<h2>Il loop del transformer</h2>`, `<h2>The transformer loop</h2>`)}${tx(`<button id="animate">Attraversa i layer`, `<button id="animate">Go through the layers`)}</button></div>
    <p>${embedding() ? tx(`Il vettore di ogni token passa attraverso ${c.L} blocchi uguali nella forma ma con pesi diversi. Il testo si legge una volta sola: non c'è un token nuovo da aggiungere.`, `The vector of each token goes through ${c.L} blocks with the same shape but different weights. The text is read only once: there is no new token to add.`) : tx(`Due cicli, uno dentro l'altro. Quello <b>interno</b> passa il vettore di ogni token attraverso ${c.L} blocchi uguali nella forma ma con pesi diversi. Quello <b>esterno</b> prende il token estratto, lo aggiunge al testo e ricomincia.`, `Two loops, one inside the other. The <b>inner</b> one takes the vector of each token through ${c.L} blocks with the same shape but different weights. The <b>outer</b> one takes the drawn token, adds it to the text and starts again.`)}</p>
    ${layerControl()}${tx(`<h3>Token seguito</h3>`, `<h3>Token followed</h3>`)}${tokenPicker(pos)}<h3>${tx(`Dentro il layer ${d.layer}</h3><p class="note">La colonna colorata è il residuo, che attraversa tutto il modello. Attention e MLP sono deviazioni: leggono il residuo e ci sommano qualcosa.`, `Inside layer ${d.layer}</h3><p class="note">The colored column is the residual, which runs through the whole model. Attention and MLP are detours: they read the residual and add something to it.`)}</p><div class="stream">
    ${st('x', tx('Residuo in ingresso', 'Incoming residual'), d.layer ? tx(`Quello che i ${d.layer} layer precedenti hanno scritto finora.`, `What the ${d.layer} previous layers have written so far.`) : tx('È l\'embedding: la riga del vocabolario che corrisponde a questo token. Non sa ancora nulla degli altri.', 'It is the embedding: the vocabulary row that matches this token. It knows nothing about the others yet.'), 1)}
    <div class="arrow">${tx(`↓ una copia va all'attention`, `↓ a copy goes to the attention`)}</div>
    ${st('h', 'RMSNorm', tx('Riporta il vettore a una scala standard, così i conti restano stabili.', 'Brings the vector back to a standard scale, so the computation stays stable.'))}
    ${st('attn', tx('Uscita dell\'attention', 'Attention output'), tx(`${c.H} head raccolgono informazioni dai token precedenti; W<sub>O</sub> le ricombina${gem}. <button class="link" data-go="attention">Apri Q·K·V</button>`, `${c.H} heads gather information from the previous tokens; W<sub>O</sub> recombines it${gem}. <button class="link" data-go="attention">Open Q·K·V</button>`))}
    <div class="arrow">${tx(`↓ + si somma al residuo, non lo sostituisce`, `↓ + is added to the residual, does not replace it`)}</div>
    ${st('mid', tx('Residuo dopo l\'attention', 'Residual after the attention'), tx('Il token ora contiene anche il contesto che ha raccolto.', 'The token now also contains the context it has gathered.'), 1)}
    <div class="arrow">${tx(`↓ una copia va ${c.experts ? 'al router e agli esperti' : 'alla MLP'}`, `↓ a copy goes ${c.experts ? 'to the router and the experts' : 'to the MLP'}`)}</div>
    ${st('h2', 'RMSNorm', tx('Di nuovo normalizzato.', 'Normalized again.'))}
    ${c.experts ? st('mlp', tx('Uscita degli esperti', 'Experts output'), tx(`Il router sceglie ${c.active} esperti su ${c.experts}, ognuno una piccola MLP da ${num(c.d, 0)} a ${num(c.d_ff, 0)} neuroni e ritorno; le uscite si sommano secondo i pesi del router. Lavora su ogni token da solo. <button class="link" data-go="router">Apri il router</button>`, `The router picks ${c.active} of ${c.experts} experts, each a small MLP from ${num(c.d, 0)} to ${num(c.d_ff, 0)} neurons and back; the outputs are summed by the router's weights. It works on each token separately. <button class="link" data-go="router">Open the router</button>`)) : st('mlp', tx('Uscita della MLP', 'MLP output'), tx(`Da ${num(c.d, 0)} a ${num(c.d_ff, 0)} neuroni e ritorno${gem}: <code>W_down · (${c.activation}(W_gate·x) × W_up·x)</code>. Lavora su ogni token da solo. Il ${pct(d.lit)} dei neuroni supera un decimo del più acceso.`, `From ${num(c.d, 0)} to ${num(c.d_ff, 0)} neurons and back${gem}: <code>W_down · (${c.activation}(W_gate·x) × W_up·x)</code>. It works on each token separately. ${pct(d.lit)} of the neurons exceed a tenth of the most active one.`))}
    <details><summary>${tx(`I neuroni che pesano di più su questo token`, `The neurons that weigh the most on this token`)}</summary><table><thead><tr><th>${c.experts ? tx('Esperto · neurone', 'Expert · neuron') : tx('Neurone', 'Neuron')}</th>${tx(`<th>Attivazione</th><th>Peso</th>`, `<th>Activation</th><th>Weight</th>`)}${embedding() ? '' : tx('<th>Spinge verso</th>', '<th>Pushes towards</th>')}</tr></thead><tbody>${d.neurons.map(x => `<tr><td class="n">${x.i}</td><td class="n">${num(x.a)}</td><td class="n">${num(x.p)}</td>${embedding() ? '' : `<td>${chipsHtml(x.tok)}</td>`}</tr>`).join('')}</tbody></table></details>
    <div class="arrow">${tx(`↓ + si somma al residuo</div>`, `↓ + is added to the residual</div>`)}
    ${st('out', tx('Residuo in uscita', 'Outgoing residual'), d.layer < c.L - 1 ? tx(`Entra nel layer ${d.layer + 1}.`, `Enters layer ${d.layer + 1}.`) : embedding() ? tx('Era l\'ultimo layer: ora RMSNorm, poi un solo vettore per tutto il testo.', 'That was the last layer: now RMSNorm, then a single vector for the whole text.') : tx(`Era l'ultimo layer: ora RMSNorm e confronto con le ${num(c.V, 0)} righe del vocabolario danno i logit${c.tied ? ' (è la stessa matrice degli embedding)' : ''}.`, `That was the last layer: now RMSNorm and a comparison with the ${num(c.V, 0)} vocabulary rows give the logits${c.tied ? ' (it is the same matrix as the embeddings)' : ''}.`), 1)}</div>
    ${embedding() ? '' : `<h3>${tx(`Il ciclo esterno e la KV cache</h3>
    <p>Le K e le V dei token già letti non cambiano più, perché nessun token vede il futuro. Quindi si conservano: al primo giro il modello legge ${T} token insieme, poi solo quello nuovo. Qui la cache pesa 2 × ${c.L} layer × ${c.Hkv} head × ${c.hd} × ${T} token × 4 byte = <b>${num(2 * c.L * c.Hkv * c.hd * T * 4 / 1e6, 1)} MB</b>, e cresce a ogni token.</p>`, `The outer loop and the KV cache</h3>
    <p>The Ks and Vs of tokens already read never change again, because no token sees the future. So they are kept: on the first pass the model reads ${T} tokens together, then only the new one. Here the cache takes 2 × ${c.L} layers × ${c.Hkv} heads × ${c.hd} × ${T} tokens × 4 bytes = <b>${num(2 * c.L * c.Hkv * c.hd * T * 4 / 1e6, 1)} MB</b>, and it grows with every token.</p>`)}`}
    ${source('forward')}${source('layer')}`;
  for (const k in s) drawStrip($('#b-' + k), vector(s[k].v));
};
function animate() {
  if (animation) { clearInterval(animation); animation = null; $('#animate').textContent = tx('Attraversa i layer', 'Go through the layers'); return; }
  S.layer = 0;
  const step = async () => {
    await VIEWS.block($('#view')); if (!animation) return;
    $('#animate').textContent = tx('Ferma', 'Stop');
    if (++S.layer >= S.data.card.L) { S.layer = S.data.card.L - 1; clearInterval(animation); animation = null; $('#animate').textContent = tx('Attraversa i layer', 'Go through the layers'); }
  };
  animation = setInterval(step, 1100); step();
}

VIEWS.experiments = v => {
  const d = S.data, c = d.card, on = k => S.disabled.has(k) ? 'off' : '';
  let conf = tx('<p class="note">Spegni qualcosa per vedere il confronto.</p>', '<p class="note">Switch something off to see the comparison.</p>');
  if (d.base) {
    const a = apply_filters(d.base, { ...BASE, min_p: 0 }, []), b = apply_filters(d.logit, { ...BASE, min_p: 0 }, []), after = new Map([...b.ranked].map((i, j) => [i, j]));
    let kl = 0; a.ranked.forEach((i, j) => { if (a.p[j] > 1e-12) kl += a.p[j] * Math.log(a.p[j] / Math.max(b.p[after.get(i)], 1e-12)); });
    conf = `<table><thead><tr><th>Token</th>${tx(`<th>Intero</th><th>Modificato</th><th>Posto dopo</th>`, `<th>Intact</th><th>Modified</th><th>Rank after</th>`)}</tr></thead><tbody>${[...a.ranked].slice(0, 10).map((i, j) => `<tr><td class="tok">${esc(visibleText(tokenName(i)))}</td><td class="n">${pct(a.p[j])}</td><td class="n">${pct(b.p[after.get(i)])}</td><td class="n">${rankLabel(after.get(i) + 1)}</td></tr>`).join('')}</tbody></table>
      <p>${tx(`Ora il primo è <code>${esc(visibleText(tokenName(b.ranked[0])))}</code> (${pct(b.p[0])}). Distanza fra le due distribuzioni (KL): <b>${num(kl, 3)}</b>; zero vuol dire nessun effetto.`, `The top token is now <code>${esc(visibleText(tokenName(b.ranked[0])))}</code> (${pct(b.p[0])}). Distance between the two distributions (KL): <b>${num(kl, 3)}</b>; zero means no effect.`)}</p>`;
  }
  v.innerHTML = `${tx(`<h2>Spegni pezzi del modello</h2><p>Azzera l'uscita di una head, di tutta l'attention o della MLP di un layer e guarda come cambia la previsione. È così che si scopre a che cosa serve un componente. Una head può contare molto in una frase e niente in un'altra.`, `<h2>Switch off parts of the model</h2><p>Zero out the output of a head, of the whole attention or of a layer's MLP and see how the prediction changes. This is how you find out what a component is for. A head can matter a lot in one sentence and not at all in another.`)}</p>
    <div class="two"><div class="scx"><table class="abl"><thead><tr><th></th><th></th><th></th><th colspan="${c.H}">Head</th></tr></thead><tbody>${Array.from({ length: c.L }, (_, l) => `<tr><th>${l}</th><td class="l"><button class="p-att ${on(l + '.attn')}" data-toggle="${l}.attn" aria-label="attention layer ${l}">Attn</button></td><td class="l"><button class="p-mlp ${on(l + '.mlp')}" data-toggle="${l}.mlp" aria-label="${c.experts ? tx('esperti', 'experts') : 'MLP'} layer ${l}">${c.experts ? tx('Esp', 'Exp') : 'MLP'}</button></td>${Array.from({ length: c.H }, (_, h) => `<td><button class="${on(`${l}.h${h}`)}" data-toggle="${l}.h${h}" aria-label="head ${h} layer ${l}">${h}</button></td>`).join('')}</tr>`).join('')}</tbody></table></div>
    <div><h3 style="margin-top:0">${tx(`Effetto sul prossimo token</h3><p class="note">Temperatura 1, nessun filtro.`, `Effect on the next token</h3><p class="note">Temperature 1, no filters.`)}</p>${conf}</div></div>`;
};

/* ---------- decision models: a text, a question, some options ---------- */
const DECISION_KINDS = { choice: [tx('Scegli fra opzioni', 'Choose among options'), tx('Una per riga. Dopo i due punti puoi spiegare che cosa significa.', 'One per line. After the colon you can explain what it means.')], noul: [tx('Vero o falso', 'True or false'), ''], score: [tx('Dai un voto', 'Give a score'), tx('Un livello per riga, dal più basso al più alto.', 'One level per line, from lowest to highest.')] };
S.dec = { kind: 'choice', text: tx('Ho controllato l\'estratto conto: a ottobre mi avete addebitato due volte l\'abbonamento. Non ho cambiato piano.', 'I checked my bank statement: in October you charged me twice for the subscription. I did not change plan.'),
  choice: { question: tx('Qual è il motivo del messaggio?', 'What is the reason for the message?'), options: tx('Doppio addebito: il cliente ha pagato più di una volta\nDisdetta: vuole chiudere l\'abbonamento\nCarta rifiutata: il pagamento non è riuscito\nAltro', 'Double charge: the customer paid more than once\nCancellation: wants to close the subscription\nCard declined: the payment did not go through\nOther') },
  noul: { question: tx('Il cliente chiede in modo esplicito un rimborso?', 'Does the customer explicitly ask for a refund?'), options: '' }, score: { question: tx('Quanto è urgente la richiesta?', 'How urgent is the request?'), options: tx('Per niente\nUn po\'\nMolto', 'Not at all\nSomewhat\nVery') } };
const decisionKey = () => JSON.stringify([S.model, S.dec.kind, S.dec.text, S.dec[S.dec.kind]]);
VIEWS.decision = v => {
  const x = S.dec, q = x[x.kind], [, hint] = DECISION_KINDS[x.kind];
  v.innerHTML = `${tx(`<h2>Fai decidere il modello</h2><p>Questo modello non scrive: legge una volta sola il testo, la domanda e le opzioni, e dà una probabilità a ciascuna. Cambia qualcosa e guarda come si spostano.`, `<h2>Let the model decide</h2><p>This model does not write: it reads the text, the question and the options just once, and gives a probability to each option. Change something and see how they shift.`)}</p>
    <div class="two"><div><label for="d-text">${tx(`<b>Testo da giudicare</b>`, `<b>Text to judge</b>`)}</label><textarea id="d-text" data-d="text" rows="4">${esc(x.text)}</textarea>
      <div class="row" role="group" ${tx(`aria-label="Tipo di domanda"`, `aria-label="Question type"`)} style="margin:12px 0">${Object.entries(DECISION_KINDS).map(([k, [t]]) => `<button data-kind-d="${k}" aria-pressed="${k === x.kind}" class="${k === x.kind ? 'primary' : ''}">${t}</button>`).join('')}</div>
      <label for="d-question">${tx(`<b>Domanda</b>`, `<b>Question</b>`)}</label><textarea id="d-question" data-d="question" rows="2">${esc(q.question)}</textarea>
      ${hint ? `<label for="d-options"><b>${x.kind === 'score' ? tx('Livelli', 'Levels') : tx('Opzioni', 'Options')}</b> <span class="note">${hint}</span></label><textarea id="d-options" data-d="options" rows="5">${esc(q.options)}</textarea>` : ''}</div>
    <div id="result-d" aria-live="polite"></div></div>`;
  showDecision(); if (x.forKey !== decisionKey()) decide();
};
function showDecision() { // touches only the result: the boxes stay still while typing
  const el = $('#result-d'), x = S.dec, e = x.result; if (!el) return;
  if (x.error) { el.innerHTML = `<p class="warning">${esc(x.error)}</p>`; return; }
  if (!e || x.forKey !== decisionKey()) { el.innerHTML = tx('<p class="note">Calcolo…</p>', '<p class="note">Computing…</p>'); return; }
  const [first, p] = e.options.reduce((a, b) => b[1] > a[1] ? b : a), isScore = x.kind === 'score';
  el.innerHTML = `<div class="p-pred"><span class="note">${isScore ? tx('Il voto del modello', 'The model\'s score') : tx('Il modello sceglie', 'The model chooses')}</span><div class="big">${isScore ? `${num(e.score, 2)} <span ${tx(`class="muted">su ${e.options.length - 1}`, `class="muted">out of ${e.options.length - 1}`)}</span>` : `${esc(first)} <span class="muted">${pct(p)}</span>`}</div>
    ${e.options.map(([n, q], i) => `<div class="pick-d"><div class="header"><span>${isScore ? `<span class="mono muted">${i}</span> ` : ''}${esc(n)}</span><span class="mono">${pct(q)}</span></div><div class="bar"><i style="width:${q * 100}%"></i></div></div>`).join('')}
    ${isScore ? tx('<p class="note">Il voto è la media dei livelli (il primo vale 0), pesata con le probabilità.</p>', '<p class="note">The score is the average of the levels (the first counts as 0), weighted by their probabilities.</p>') : ''}
    ${e.confidence == null ? '' : `<p>${tx(`Concentrazione: <b>${pct(e.confidence)}</b> <span class="note">Alta se la probabilità sta quasi tutta su un'opzione. Non dice se la risposta è giusta.`, `Concentration: <b>${pct(e.confidence)}</b> <span class="note">High when almost all the probability is on one option. It does not say whether the answer is right.`)}</span></p>`}
    <p class="note">${tx(`Token letti: ${num(e.n_read, 0)} · token scritti: ${num(e.written, 0)} · ${num(e.ms, 0)} ms. ${e.n_read ? 'I token letti comprendono le istruzioni che Ollama aggiunge al tuo testo.' : ''}`, `Tokens read: ${num(e.n_read, 0)} · tokens written: ${num(e.written, 0)} · ${num(e.ms, 0)} ms. ${e.n_read ? 'Tokens read include the instructions Ollama adds to your text.' : ''}`)}</p></div>`;
}
async function decide() {
  const x = S.dec, forKey = x.forKey = decisionKey(); x.result = x.error = null; showDecision();
  let result = null, error = null;
  try { result = await api('decide', { model: S.model, kind: x.kind, text: x.text, ...x[x.kind] }); } catch (e) { error = e.message; }
  if (x.forKey !== forKey || decisionKey() !== forKey) return; // outdated by an edit
  x.result = result; x.error = error; showDecision();
}

/* ---------- embedding models: similar texts, nearby vectors ---------- */
S.sim = { text: tx('Come faccio a riavere i miei soldi?', 'How do I get my money back?'), others: tx('Per ottenere un rimborso compila il modulo entro 30 giorni\nIl negozio è aperto dalle 9 alle 18\nLa consegna richiede due giorni lavorativi\nI gatti dormono fino a sedici ore al giorno', 'To obtain a refund, fill in the form within 30 days\nThe shop is open from 9 to 18\nDelivery takes two working days\nCats sleep up to sixteen hours a day') };
const similarityKey = () => JSON.stringify([S.model, S.sim.text, S.sim.others]);
VIEWS.similarity = v => {
  const x = S.sim;
  v.innerHTML = `${tx(`<h2>Trova i testi che si somigliano</h2><p>Il modello trasforma ogni testo in un vettore. Testi con un significato vicino danno vettori che puntano quasi nella stessa direzione, <b>anche se non hanno parole in comune</b>. È così che funziona la ricerca per significato.`, `<h2>Find texts that are alike</h2><p>The model turns each text into a vector. Texts with a close meaning give vectors that point almost in the same direction, <b>even if they share no words</b>. This is how search by meaning works.`)}</p>
    <div class="two"><div><label for="so-text">${tx(`<b>Testo di partenza</b>`, `<b>Starting text</b>`)}</label><textarea id="so-text" data-so="text" rows="2">${esc(x.text)}</textarea>
      <label for="so-others">${tx(`<b>Testi da confrontare</b> <span class="note">Uno per riga.`, `<b>Texts to compare</b> <span class="note">One per line.`)}</span></label><textarea id="so-others" data-so="others" rows="7">${esc(x.others)}</textarea></div>
    <div id="result-so" aria-live="polite"></div></div>`;
  showSimilarity(); if (x.forKey !== similarityKey()) similar();
};
function showSimilarity() {
  const el = $('#result-so'), x = S.sim, e = x.result; if (!el) return;
  if (x.error) { el.innerHTML = `<p class="warning">${esc(x.error)}</p>`; return; }
  if (!e || x.forKey !== similarityKey()) { el.innerHTML = tx('<p class="note">Calcolo…</p>', '<p class="note">Computing…</p>'); return; }
  el.innerHTML = `<div class="p-pred"><span class="note">${tx(`Dal più simile al meno simile`, `From most to least similar`)}</span>
    ${e.texts.map(([t, c]) => `<div class="pick-d"><div class="header" style="flex-wrap:nowrap"><span>${esc(t)}</span><span class="mono">${num(c, 3)}</span></div><div class="bar"><i style="width:${Math.max(0, c) * 100}%"></i></div></div>`).join('')}
    <p class="note">${tx(`Il numero è la somiglianza del coseno: 1 vuol dire stessa direzione, 0 nessuna relazione. Conta l'ordine più del valore, e i valori di modelli diversi non si confrontano.`, `The number is the cosine similarity: 1 means same direction, 0 no relation. The order matters more than the value, and values from different models are not comparable.`)}</p>
    <p class="note">${tx(`Il testo di partenza è diventato ${num(e.n_numbers, 0)} numeri: `, `The starting text became ${num(e.n_numbers, 0)} numbers: `)}<span class="mono">${e.start.map(n => num(n, 3)).join(' · ')} …</span></p>
    <p class="note">${tx(`Token letti: ${num(e.n_read, 0)} · ${num(e.ms, 0)} ms, con Ollama. I testi entrano così come sono. Se l'ordine ti sembra sbagliato, può essere la lingua: alcuni modelli, come nomic-embed-text v1.5, conoscono bene solo l'inglese. Altri rendono meglio con un prefisso, indicato nella loro pagina.`, `Tokens read: ${num(e.n_read, 0)} · ${num(e.ms, 0)} ms, with Ollama. Texts go in as they are. If the order looks wrong, it may be the language: some models, such as nomic-embed-text v1.5, know only English well. Others work better with a prefix, given on their page.`)}</p></div>`;
}
async function similar() {
  const x = S.sim, forKey = x.forKey = similarityKey(); x.result = x.error = null; showSimilarity();
  let result = null, error = null;
  try { result = await api('similar', { model: S.model, text: x.text, others: x.others }); } catch (e) { error = e.message; }
  if (x.forKey !== forKey || similarityKey() !== forKey) return; // outdated by an edit
  x.result = result; x.error = error; showSimilarity();
}

const FACTS = [[tx('Umberto Eco è nato ad Alessandria nel ', 'Umberto Eco was born in Alessandria, Italy, in '), '1932'], [tx('La capitale dell\'Australia è', 'The capital of Australia is'), ' Canberra'], [tx('Ermenegildo Brustolazzi è nato a Frascati nel ', 'Ermenegildo Brustolazzi was born in Frascati, Italy, in '), '1932']];
S.probes = FACTS.map(([start, expected]) => ({ start, expected }));
VIEWS.knowledge = v => {
  v.innerHTML = `${tx(`<h2>Che cosa sa il modello</h2>
    <p>Un modello non consulta un archivio: i fatti sono sparsi nei pesi. Scrivi l'inizio di una frase e <b>il modello la completa con quello che ha imparato in addestramento</b>. Se un fatto è stato imparato bene, la probabilità si concentra su una sola risposta.</p>`, `<h2>What the model knows</h2>
    <p>A model does not look things up in an archive: facts are spread across its weights. Write the beginning of a sentence and <b>the model completes it with what it learned during training</b>. If a fact was learned well, the probability concentrates on a single answer.</p>`)}
    <p class="note">${tx(`Una data o una parola può essere fatta di più token (1, 9, 3, 2): qui vengono uniti, e la percentuale vale per la risposta intera.`, `A date or a word can be made of several tokens (1, 9, 3, 2): here they are joined, and the percentage refers to the whole answer.`)}</p>
    ${larger()}
    <p>${tx(`Se aggiungi il seguito che ti aspetti, vedi anche quanto se lo aspetta il modello, un token alla volta.`, `If you add the continuation you expect, you also see how much the model expects it, one token at a time.`)}</p>
    <p class="note">${tx(`Probabilità alta vuol dire sicuro, non vero: un modello può essere sicuro di un errore. Per questo il terzo esempio usa una persona inventata: confronta quanto è incerto lì. Il testo entra senza marcatori di chat.`, `High probability means confident, not true: a model can be confident about a mistake. That is why the third example uses an invented person: compare how uncertain it is there. The text goes in without chat markers.`)}</p>
    ${S.probes.map((x, i) => `<div class="ex"><div class="row"><input type="text" data-si="${i}" value="${esc(x.start)}" ${tx(`placeholder="Inizio della frase"`, `placeholder="Beginning of the sentence"`)} style="flex:3;min-width:220px" ${tx(`aria-label="Inizio"`, `aria-label="Beginning"`)}><input type="text" data-sa="${i}" value="${esc(x.expected)}" ${tx(`placeholder="Seguito atteso (facoltativo)"`, `placeholder="Expected continuation (optional)"`)} style="flex:1;min-width:110px" ${tx(`aria-label="Seguito atteso, facoltativo"`, `aria-label="Expected continuation, optional"`)}></div><div data-result="${i}" aria-live="polite"></div></div>`).join('')}
    <div class="row"><button id="probe-new">${tx(`Aggiungi una riga`, `Add a row`)}</button></div>`;
  S.probes.forEach((x, i) => { showProbe(i); if (!busy && S.model && x.forKey !== probeKey(x)) probe(i); });
};
function larger() { // small models know few facts: suggests the larger ones already installed
  const gb = S.models.find(m => m.name === S.model)?.gb, l = S.models.filter(m => !m.embedding && m.gb > gb).sort((a, b) => a.gb - b.gb).slice(0, 3);
  return l.length ? `<div class="row"><span class="note">${tx(`Un modello più grande ricorda più fatti. Prova le stesse frasi con:`, `A larger model remembers more facts. Try the same sentences with:`)}</span>${l.map(m => `<button data-use="${esc(m.name)}">${esc(m.name)}</button>`).join('')}</div>` : '';
}
const probeKey = x => JSON.stringify([S.model, [...S.disabled], x.start, x.expected]);
function showProbe(i) { // touches only the result: the boxes stay still while typing
  const el = $(`[data-result="${i}"]`), x = S.probes[i]; if (!el) return;
  el.innerHTML = probeResult(x, i);
  x.result?.token.forEach((t, k) => { const c = $(`[data-trail="${i},${k}"]`); if (c) drawStrip(c, t.trail, 1); });
}
function probeResult(x, i) {
  if (x.error) return `<p class="warning">${esc(x.error)}</p>`;
  if (!x.start) return tx('<p class="note">Scrivi un inizio per vedere come lo completa il modello.</p>', '<p class="note">Write a beginning to see how the model completes it.</p>');
  if (!x.result) return tx('<p class="note">Calcolo…</p>', '<p class="note">Computing…</p>');
  const t = x.result.token, known = t.every(y => y.p != null), total = t.reduce((a, y) => a * (y.p ?? 0), 1);
  if (!x.result.words.length) return tx('<p class="note">Il modello considera finito il testo.</p>', '<p class="note">The model considers the text finished.</p>');
  const [[first, pp], ...others] = x.result.words, pretty = s => esc(visibleText(s.trim() || s));
  return `<div class="next-word p-pred"><div><span class="note">${tx(`Il modello risponde`, `The model answers`)}</span><div class="big">${pretty(first)} <span class="muted">${pct(pp)}</span></div>
    <p class="sentence">${esc(x.start)}<b class="tag">${esc(first)}</b>${esc(x.result.sentence.trimEnd())}</p>${pp < .5 ? tx('<p class="note">È incerto: anche la risposta migliore ha meno di una probabilità su due. Può essere sbagliata.</p>', '<p class="note">It is uncertain: even the best answer has less than a one-in-two chance. It may be wrong.</p>') : ''}</div>
    <div><span class="note">${tx(`Le altre risposte più probabili`, `The other most likely answers`)}</span>${others.map(([a, p]) => `<div class="alt"><code>${pretty(a)}</code><div class="bar"><i style="width:${p * 100}%"></i></div><span class="mono">${pct(p)}</span></div>`).join('')}</div></div>
    ${t.length ? `<p>${tx(`Probabilità del seguito atteso: `, `Probability of the expected continuation: `)}<b>${known ? pct(total) : tx('non misurabile, fuori dai primi 20', 'not measurable, outside the top 20')}</b></p><div class="scx"><table><thead><tr>${tx(`<th>Token atteso</th><th>Prob.</th><th>Posto</th><th>Le prime scelte del modello</th>`, `<th>Expected token</th><th>Prob.</th><th>Rank</th><th>The model's top choices</th>`)}${t[0].trail ? tx('<th style="width:170px">Quando emerge, dal primo all\'ultimo layer</th>', '<th style="width:170px">When it emerges, from first to last layer</th>') : ''}</tr></thead><tbody>
    ${t.map((y, k) => `<tr><td class="tok">${esc(visibleText(y.t))}</td><td class="n">${pct(y.p)}</td><td class="n">${y.rank ? rankLabel(y.rank) : '>20'}</td><td>${y.top_tokens.map(([a, p]) => `<code>${esc(visibleText(a))}</code> ${pct(p)}`).join(' ')}</td>${y.trail ? `<td><canvas class="str" data-trail="${i},${k}"></canvas></td>` : ''}</tr>`).join('')}</tbody></table></div>` : ''}`;
}
async function probe(i) {
  const x = S.probes[i], forKey = x.forKey = probeKey(x); // if the key changes, the answer is outdated
  x.error = null;
  if (!x.start) { x.result = null; return showProbe(i); }
  let result = null, error = null;
  try { result = await api('probe', { model: S.model, xray: S.xray, disabled: [...S.disabled], start: x.start, expected: x.expected }); }
  catch (e) { error = e.message; }
  if (x.forKey !== forKey || probeKey(x) !== forKey) return;
  x.result = result; x.error = error; showProbe(i);
}
function editProbe(i, field, text) {
  const x = S.probes[i]; x[field] = text;
  clearTimeout(x.timer); x.timer = setTimeout(() => probe(i), 400);
}

/* ---------- engine efficiency ---------- */
S.measures = []; S.measuring = '';
VIEWS.efficiency = v => {
  const mx = k => Math.max(...S.measures.map(m => m[k])), bar = (m, k, p) => `<td class="n">${num(m[k], m[k] < 100 ? 1 : 0)}</td><td style="width:16%"><div class="bar p-${p}"><i style="width:${m[k] / mx(k) * 100}%"></i></div></td>`;
  const c = S.measures.find(m => m.name === S.model && m.no_cache), o = S.measures.find(m => m.name === S.model && !m.xray);
  v.innerHTML = `${tx(`<h2>Quanto è efficiente il motore</h2>
    <p>Il motore di inferenza è il programma che fa i conti del modello. Lavora in due fasi molto diverse:</p>`, `<h2>How efficient the engine is</h2>
    <p>The inference engine is the program that does the model's computations. It works in two very different phases:</p>`)}
    <div class="two"><div class="stage p-tok" style="margin-left:0">${tx(`<b>Lettura (prefill)</b><p>Tutti i token del testo passano insieme nei layer: tanti conti in parallelo, quindi molti token al secondo. Decide quanto aspetti la prima parola.`, `<b>Reading (prefill)</b><p>All the tokens of the text go through the layers together: a lot of computation in parallel, so many tokens per second. It decides how long you wait for the first word.`)}</p></div>
    <div class="stage p-pred" style="margin-left:0">${tx(`<b>Scrittura (decode)</b><p>Un token alla volta, perché ognuno dipende da quello prima. A ogni giro si usano di nuovo tutti i pesi: per questo è molto più lenta. Decide quanto scorre veloce la risposta.`, `<b>Writing (decode)</b><p>One token at a time, because each depends on the one before. Every pass uses all the weights again: that is why it is much slower. It decides how fast the answer flows.`)}</p></div></div>
    <div class="row" style="margin:16px 0"><button class="primary" id="measure" ${S.measuring || !S.model ? 'disabled' : ''}${tx(`>Misura ${esc(S.model || '')}`, `>Measure ${esc(S.model || '')}`)}</button><span class="note" role="status">${esc(S.measuring) || (S.xray ? tx('Prova lo stesso modello sui due motori: LLM Anatomy e Ollama.', 'Tests the same model on both engines: LLM Anatomy and Ollama.') : tx('Per confrontare più modelli, cambiali in alto e ripeti: i risultati restano qui.', 'To compare several models, change model at the top and repeat: the results stay here.'))}</span></div>
    ${S.measures.length ? `<div class="scx"><table><thead><tr>${tx(`<th>Modello</th><th>Motore</th><th colspan="2">Lettura, token/s</th><th colspan="2">Scrittura, token/s</th><th>Attesa prima parola</th><th>RAM</th><th title="Velocità di scrittura divisa per la RAM occupata">Token/s per GB</th>`, `<th>Model</th><th>Engine</th><th colspan="2">Reading, tokens/s</th><th colspan="2">Writing, tokens/s</th><th>Wait for first word</th><th>RAM</th><th title="Writing speed divided by the RAM used">Tokens/s per GB</th>`)}</tr></thead><tbody>
    ${S.measures.map(m => `<tr><td><b>${esc(m.name)}</b></td><td>${m.xray ? 'LLM Anatomy (NumPy, CPU)' : 'Ollama' + (m.gpu ? ' (GPU)' : ' (CPU)')}</td>${bar(m, 'read', 'tok')}${bar(m, 'write', 'pred')}<td class="n">${num(m.wait, 0)} ms</td><td class="n">${GB(m.ram)}</td><td class="n">${m.ram ? num(m.write / (m.ram / 1e9), 1) : '–'}</td></tr>`).join('')}</tbody></table></div>
    <p class="note">${tx(`Stesso testo per tutti: circa 400 token letti e fino a 64 scritti, a temperatura 0. Il caricamento del modello è escluso. Le barre confrontano le righe della stessa colonna. I valori cambiano un po' a ogni prova, anche per gli altri programmi aperti.`, `Same text for all: about 400 tokens read and up to 64 written, at temperature 0. Model loading is excluded. The bars compare the rows of the same column. Values change a little with every run, also because of other open programs.`)}</p>` : ''}
    ${S.measures.length ? prefillChart() : ''}
    ${c ? tx(`<h3>Quanto fa risparmiare la KV cache</h3><p>Con la cache il motore di LLM Anatomy scrive <b>${num(c.write, 1)} token/s</b>. Senza, dovrebbe rileggere tutti i ${num(c.n_read + c.written, 0)} token ogni volta e scenderebbe a <b>${num(c.no_cache, 1)} token/s</b>: ${num(c.write / c.no_cache, 1)} volte più lento, e peggio a ogni token in più.</p>`, `<h3>How much the KV cache saves</h3><p>With the cache the LLM Anatomy engine writes <b>${num(c.write, 1)} tokens/s</b>. Without it, it would have to reread all ${num(c.n_read + c.written, 0)} tokens every time and would drop to <b>${num(c.no_cache, 1)} tokens/s</b>: ${num(c.write / c.no_cache, 1)} times slower, and worse with every extra token.</p>`) : ''}
    ${c && o ? tx(`<h3>Perché Ollama è diverso</h3><p>I conti del transformer sono gli stessi. Ollama li fa ${o.gpu ? 'sulla GPU, ' : ''}con codice ottimizzato e con i pesi quantizzati, cioè scritti con pochi bit. LLM Anatomy usa NumPy sulla CPU e pesi a 32 bit, per restare leggibile. Su questo modello Ollama legge ${num(o.read / c.read, 1)} volte e scrive ${num(o.write / c.write, 1)} volte la velocità di LLM Anatomy, con ${GB(o.ram)} di RAM contro ${GB(c.ram)}.</p><p class="note">La RAM di Ollama comprende la KV cache, che viene riservata subito per tutto il contesto previsto. LLM Anatomy invece la fa crescere a ogni token. Per questo un modello piccolo può occupare in Ollama molto più del suo file.</p>`, `<h3>Why Ollama is different</h3><p>The transformer computations are the same. Ollama does them ${o.gpu ? 'on the GPU, ' : ''}with optimized code and with quantized weights, that is, written with few bits. LLM Anatomy uses NumPy on the CPU and 32-bit weights, to stay readable. On this model Ollama reads at ${num(o.read / c.read, 1)} times and writes at ${num(o.write / c.write, 1)} times the speed of LLM Anatomy, with ${GB(o.ram)} of RAM against ${GB(c.ram)}.</p><p class="note">Ollama's RAM includes the KV cache, which is reserved right away for the whole expected context. LLM Anatomy instead grows it with every token. That is why a small model can take up much more in Ollama than its file.</p>`) : ''}`;
};
const engineName = m => `${m.name} · ${m.xray ? 'LLM Anatomy' : 'Ollama'}`;
function prefillChart() { // wait for the first word as the text grows: one line per model and engine
  const M = S.measures, W = 860, H = 320, marginL = 62, marginR = 200, up = 14, down = 44;
  const step = x => { const b = 10 ** Math.floor(Math.log10(x)); return [1, 2, 5, 10].map(k => k * b).find(k => k >= x); };
  const ceiling = Math.max(...M.flatMap(m => m.points.map(p => p[1]))), py = step(ceiling / 5), my = Math.ceil(ceiling / py) * py;
  const mxx = Math.ceil(Math.max(...M.flatMap(m => m.points.map(p => p[0]))) / 200) * 200;
  const X = t => marginL + t / mxx * (W - marginL - marginR), Y = ms => H - down - ms / my * (H - up - down);
  const grid = Array.from({ length: Math.round(my / py) + 1 }, (_, i) => i * py).map(y => `<line class="gr" x1="${marginL}" x2="${W - marginR}" y1="${Y(y)}" y2="${Y(y)}"/><text x="${marginL - 8}" y="${Y(y) + 4}" text-anchor="end">${num(y, 0)}</text>`).join('')
    + Array.from({ length: mxx / 200 + 1 }, (_, i) => i * 200).map(x => `<text x="${X(x)}" y="${H - down + 18}" text-anchor="middle">${num(x, 0)}</text>`).join('');
  const lines = M.map(m => `<g style="--c:var(--s${m.col})"><polyline points="${m.points.map(p => X(p[0]) + ',' + Y(p[1])).join(' ')}"/>${m.points.map(p => `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="4.5"/>`).join('')}</g>`).join('');
  // names at the end of the lines, spaced so they do not overlap
  const ending = M.map(m => ({ m, y: Y(m.points.at(-1)[1]) })).sort((a, b) => b.y - a.y);
  ending.forEach((f, i) => { f.t = i ? Math.min(f.y, ending[i - 1].t - 15) : f.y; });
  const names = ending.map(({ m, y, t }) => { const x = X(m.points.at(-1)[0]); return `<line class="gu" x1="${x + 7}" y1="${y}" x2="${x + 18}" y2="${t}"/><text class="no" x="${x + 21}" y="${t + 4}">${esc(engineName(m).length > 27 ? engineName(m).slice(0, 26) + '…' : engineName(m))}</text>`; }).join('');
  const centers = M[0].points.map((_, i) => X(M.reduce((a, m) => a + m.points[i][0], 0) / M.length));
  const bands = centers.map((c, i) => { const a = i ? (centers[i - 1] + c) / 2 : marginL, b = i < centers.length - 1 ? (c + centers[i + 1]) / 2 : W - marginR + 10;
    return `<g class="hit" tabindex="0" data-band="${i}" ${tx(`aria-label="Valori a circa ${num(M[0].points[i][0], 0)} token"`, `aria-label="Values at about ${num(M[0].points[i][0], 0)} tokens"`)}><line x1="${c}" x2="${c}" y1="${up}" y2="${H - down}"/><rect x="${a}" y="${up}" width="${b - a}" height="${H - up - down}"/></g>`; }).join('');
  const q = M.filter(m => m.name === S.model), growth = q.map(m => { const [a, b] = [m.points[0], m.points.at(-1)]; const x = num(b[0] / a[0], 1), y = num(b[1] / a[1], 1), route = m.xray ? 'LLM Anatomy' : 'Ollama'; return tx(`con ${route} il testo diventa ${x} volte più lungo e l'attesa ${y} volte`, `with ${route} the text becomes ${x} times longer and the wait ${y} times longer`); });
  return `${tx(`<h3>Prefill: quanto aspetti se il testo si allunga</h3><p>Millisecondi per leggere tutto il testo, prima che esca la prima parola. Più la linea è bassa e piatta, meglio è.`, `<h3>Prefill: how long you wait as the text gets longer</h3><p>Milliseconds to read the whole text, before the first word comes out. The lower and flatter the line, the better.`)}</p>
    <div class="legend">${M.map(m => `<span><i style="background:var(--s${m.col})"></i>${esc(engineName(m))}</span>`).join('')}</div>
    <div class="scx"><svg class="chart" viewBox="0 0 ${W} ${H}" role="group" ${tx(`aria-label="Attesa della prima parola in millisecondi secondo i token letti"`, `aria-label="Wait for the first word in milliseconds by tokens read"`)}>${grid}<text x="${(marginL + W - marginR) / 2}" y="${H - 6}" text-anchor="middle"${tx(`>token letti</text>`, `>tokens read</text>`)}<text x="14" y="${(H - down + up) / 2}" text-anchor="middle" transform="rotate(-90 14 ${(H - down + up) / 2})"${tx(`>attesa, ms</text>`, `>wait, ms</text>`)}${bands}${lines}${names}</svg></div>
    ${growth.length ? `${tx(`<p>Per <b>${esc(S.model)}</b>: `, `<p>For <b>${esc(S.model)}</b>: `)}${growth.join('; ')}.</p>` : ''}
    <p class="note">${tx(`Ogni punto è la mediana di tre prove. Lo stesso testo può dare un numero di token diverso, perché ogni famiglia di modelli lo spezza a modo suo. Una parte del tempo è fissa e pesa di più sui testi corti. Il resto dipende dal tipo di attention: quella completa confronta ogni token con tutti quelli prima, quindi il suo costo cresce più in fretta del testo; quella a finestra e quella lineare crescono in proporzione. Il tipo di ogni layer è nella scheda <button class="link" data-go="architecture">Architettura</button>.`, `Each point is the median of three runs. The same text can give a different number of tokens, because each family of models splits it in its own way. Part of the time is fixed and weighs more on short texts. The rest depends on the type of attention: full attention compares each token with all the earlier ones, so its cost grows faster than the text; sliding-window and linear attention grow in proportion. The type of each layer is in the <button class="link" data-go="architecture">Architecture</button> tab.`)}</p>
    <details><summary>${tx(`I numeri del grafico</summary><div class="scx"><table><thead><tr><th>Modello e motore</th>`, `The numbers behind the chart</summary><div class="scx"><table><thead><tr><th>Model and engine</th>`)}${M[0].points.map((_, i) => tx(`<th>Prova ${i + 1}</th>`, `<th>Test ${i + 1}</th>`)).join('')}</tr></thead><tbody>${M.map(m => `<tr><td>${esc(engineName(m))}</td>${m.points.map(([t, ms]) => `<td class="n">${tx(`${num(t, 0)} token: ${num(ms, 0)} ms`, `${num(t, 0)} tokens: ${num(ms, 0)} ms`)}</td>`).join('')}</tr>`).join('')}</tbody></table></div></details>`;
}
function popBand(i) {
  return `${tx(`<b>Attesa della prima parola</b>`, `<b>Wait for the first word</b>`)}${[...S.measures].sort((a, b) => b.points[i][1] - a.points[i][1]).map(m => `<div class="rg"><i style="background:var(--s${m.col})"></i><span>${esc(engineName(m))}</span><span class="mono">${num(m.points[i][0], 0)} tok</span><span class="mono">${num(m.points[i][1], 0)} ms</span></div>`).join('')}`;
}
async function measure() {
  const model = S.model, engines = S.xray ? [true, false] : [false], show = () => { if (S.tab === 'efficiency' && !S.opening) VIEWS.efficiency($('#view')); };
  try {
    for (const xray of engines) {
      S.measuring = tx(`Misuro ${model} con ${xray ? 'LLM Anatomy' : 'Ollama'}: può volerci qualche decina di secondi…`, `Measuring ${model} with ${xray ? 'LLM Anatomy' : 'Ollama'}: it can take a few tens of seconds…`); show();
      const m = await api('measure', { model, xray }), r = await api('resources', { model, xray });
      const otherRuns = S.measures.filter(x => x.name !== model || x.xray !== xray).slice(-7), old = S.measures.find(x => x.name === model && x.xray === xray);
      const col = old?.col ?? [1, 2, 3, 4, 5, 6, 7, 8].find(k => otherRuns.every(x => x.col !== k)); // the model keeps its color
      S.measures = [...otherRuns, { ...m, col, name: model, xray, ram: r.ram, gpu: r.gpu }];
    }
    warn('');
  } catch (e) { warn(esc(e.message)); }
  if (engines.length > 1) await api('release', { model, xray: false }).catch(() => {}); // the copy in Ollama was only needed for the comparison
  S.measuring = ''; show();
}

const EXERCISES = [
  [tx('La temperatura non cambia la classifica', 'Temperature does not change the ranking'), tx('Muovi la temperatura da 0,3 a 2 e guarda la tabella. L\'ordine dei token resta uguale: che cosa cambia? Poi genera con temperatura 2 e min-p 0, e di nuovo con min-p 0,05.', 'Move the temperature from 0.3 to 2 and watch the table. The order of the tokens stays the same: what changes? Then generate with temperature 2 and min-p 0, and again with min-p 0.05.'), { tab: 'next', conf: { ...BASE, min_p: 0, temp: 2 } }],
  [tx('Un fatto contro un racconto', 'A fact versus a story'), tx('Confronta l\'incertezza dopo "Umberto Eco (1" e dopo l\'inizio di un racconto. Quanti token restano con lo stesso min-p nei due casi?', 'Compare the uncertainty after "Umberto Eco (1" and after the beginning of a story. How many tokens remain with the same min-p in the two cases?'), { tab: 'next', mode: 'direct', question: tx('Dimmi ciò che sai su Umberto Eco', 'Tell me what you know about Umberto Eco'), answer: 'Umberto Eco (1', conf: { ...BASE } }],
  [tx('Dove nasce la risposta', 'Where the answer is born'), tx('Trova il layer in cui la previsione finale diventa la prima scelta. Cambia città: il layer è sempre lo stesso?', 'Find the layer where the final prediction becomes the first choice. Change the city: is it always the same layer?'), { tab: 'layer', mode: 'free', question: tx('La capitale della Francia è', 'The capital of France is'), answer: '', xray: 1 }],
  [tx('A caccia della head che copia', 'Hunting for the head that copies'), tx('Una sequenza si ripete. Cerca, di solito dai layer centrali in poi, una head in cui l\'ultimo token guarda quello che la volta prima veniva subito dopo. Si chiama induction head.', 'A sequence repeats. Look, usually from the middle layers on, for a head where the last token looks at the one that came right after it the first time. It is called an induction head.'), { tab: 'attention', mode: 'free', question: tx('gatto luna treno pane gatto luna treno', 'cat moon train bread cat moon train'), answer: '', xray: 1 }],
  [tx('Il token parcheggio', 'The parking token'), tx('Con qualsiasi frase, guarda quante head puntano quasi tutto il peso sul primissimo token. È dove una head guarda quando non ha niente da fare. Controlla la lunghezza del suo V.', 'With any sentence, see how many heads put almost all their weight on the very first token. It is where a head looks when it has nothing to do. Check the length of its V.'), { tab: 'attention', xray: 1 }],
  [tx('Verifica un conto a mano', 'Check a computation by hand'), tx('Nella tabella dell\'attention prendi due punteggi, calcola e<sup>a</sup>/e<sup>b</sup> e confrontalo col rapporto fra i due pesi. Devono coincidere: è la softmax.', 'In the attention table take two scores, compute e<sup>a</sup>/e<sup>b</sup> and compare it with the ratio of the two weights. They must match: that is softmax.'), { tab: 'attention', xray: 1 }],
  [tx('Esperti e tipi di parole', 'Experts and types of words'), tx('La frase mescola parole, numeri e codice. Cambia layer e cerca una colonna che si accende quasi solo per un tipo di token. Succede in tutti i layer?', 'The sentence mixes words, numbers and code. Change layer and look for a column that lights up almost only for one type of token. Does it happen in every layer?'), { tab: 'router', mode: 'free', question: tx('Il gatto dorme. 12 + 30 = 42. def somma(a, b): return a + b', 'The cat is sleeping. 12 + 30 = 42. def add(a, b): return a + b'), answer: '' }],
  [tx('Togli un pezzo', 'Remove a part'), tx('Spegni la MLP del layer 0, poi quella di un layer centrale. Quale fa più danni? Poi prova con una sola head.', 'Switch off the MLP of layer 0, then that of a middle layer. Which does more damage? Then try with a single head.'), { tab: 'experiments', xray: 1 }],
];
VIEWS.exercises = v => { v.innerHTML = `${tx(`<h2>Esercizi</h2><p>Ognuno prepara LLM Anatomy e ti porta nella scheda giusta. Non c'è la soluzione: c'è qualcosa da osservare.`, `<h2>Exercises</h2><p>Each one sets up LLM Anatomy and takes you to the right tab. There is no solution: there is something to observe.`)}</p>${EXERCISES.map((e, i) => [...e, i]).filter(e => isVisible(e[2].tab)).map(([t, x, , i], n) => `<div class="ex"><h3>${n + 1}. ${t}</h3><p>${x}</p><button data-ex="${i}">${tx(`Prepara l'esercizio`, `Set up the exercise`)}</button></div>`).join('')}`; };

let SOURCE = null;
const source = k => `<details><summary>${{ layer: tx('Il codice di un layer, quello che sta girando', 'The code of a layer, the one actually running'), dispatch: tx('Il codice del router e degli esperti', 'The code of the router and the experts'), forward: tx('Il codice del ciclo sui layer', 'The code of the loop over the layers'), apply_filters: tx('Il codice del campionamento', 'The code of the sampling') }[k]}</summary><pre><code>${esc(SOURCE?.[k] || '')}</code></pre></details>`;

/* ---------- controls ---------- */
function knobs() {
  if (!$('#knobs')) return;
  $('#knobs').innerHTML = KNOBS.map(([k, t, a, b, s, d]) => `<div class="knob" title="${d}"><label for="m-${k}">${t}</label><input type="number" id="m-${k}" data-m="${k}" min="${a}" max="${b}" step="${k === 'min_p' ? .001 : s}" value="${S.conf[k]}">${k === 'seed' ? '' : `<input type="range" data-m="${k}" min="${a}" max="${b}" step="${s}" value="${S.conf[k]}" aria-label="${t}">`}<span class="note" style="grid-column:1/-1">${d}</span></div>`).join('');
}
let frameId = 0;
document.addEventListener('input', e => {
  const t = e.target;
  if (t.dataset.m) {
    const x = parseFloat(t.value); if (!Number.isFinite(x)) return;
    S.conf[t.dataset.m] = Math.max(+t.min, Math.min(+t.max, x));
    document.querySelectorAll(`[data-m="${t.dataset.m}"]`).forEach(o => { if (o !== t) o.value = S.conf[t.dataset.m]; });
    cancelAnimationFrame(frameId); frameId = requestAnimationFrame(S.tab === 'sampling' ? steps : ranking);
  } else if (t.dataset.so) {
    S.sim[t.dataset.so] = t.value; S.sim.error = null; showSimilarity();
    clearTimeout(S.sim.timer); S.sim.timer = setTimeout(similar, 500);
  } else if (t.dataset.d) {
    (t.dataset.d === 'text' ? S.dec : S.dec[S.dec.kind])[t.dataset.d] = t.value; S.dec.error = null; showDecision();
    clearTimeout(S.dec.timer); S.dec.timer = setTimeout(decide, 500);
  } else if (t.id === 'question') { S.question = t.value; S.cont = []; soon(); }
  else if (t.id === 'answer') { S.answer = t.value; S.ids = null; S.cont = []; soon(); }
  else if (t.id === 'search') { S.search = t.value; if (F) { $('#scroller').scrollTop = 0; search(); } }
  else if (t.id === 'max') S.max = Math.max(1, Math.min(1024, +t.value || 1));
  else if (t.id === 'lay') { S.layer = +t.value; $('label[for=lay] .mono').textContent = t.value; }
  else if (t.dataset.si) editProbe(t.dataset.si, 'start', t.value);
  else if (t.dataset.sa) editProbe(t.dataset.sa, 'expected', t.value);
});
document.addEventListener('change', e => {
  const t = e.target;
  if (t.id === 'model') use(t.value);
  if (t.id === 'lay') redraw(); // on release: redrawing while dragging would detach the slider
  if (t.id === 'mode') { S.mode = t.value; S.cont = []; refresh(); }
  if (t.id === 'filter') { S.filter = t.value; $('#scroller').scrollTop = 0; search(); }
  if (t.id === 'n-cont') S.n = +t.value;
});
function use(m, resume) {
  stop?.abort();
  const x = S.models.find(y => y.name === m); if (!x) return;
  if (S.model && S.model !== m) S.leaving = { model: S.model, xray: S.xray };
  S.model = m; S.xray = x.xray; S.ids = null; S.disabled.clear(); S.data = null; S.cont = []; S.pos = null; S.prefill = null; S.block = 0; $('#r-speed').textContent = '–';
  S.probes.forEach(y => { y.result = y.error = y.forKey = null; });
  if (!S.xray && S.mode === 'think') S.mode = 'direct';
  if (resume) { Object.assign(S, resume); $('#question').value = S.question; $('#answer').value = S.answer; }
  $('#mode').value = S.mode; $('#model').value = m;
  if (S.xray && x.embedding) S.mode = $('#mode').value = 'free';
  const opening = S.opening = { from: Date.now() };
  $('#r-ram').textContent = '–'; $('#r-ram2').textContent = !x.xray && (x.decision || x.embedding) ? tx('non caricato', 'not loaded') : tx('in caricamento', 'loading');
  renderTop(); refresh(); render();
  const clock = setInterval(() => {
    if (S.opening !== opening) return clearInterval(clock);
    const t = Math.round((Date.now() - opening.from) / 1000) + ' s', el = $('#seconds');
    if (el) el.textContent = t;
    setStatus(tx(`Carico il modello… ${t}`, `Loading the model… ${t}`));
  }, 500);
}
const redraw = async () => {
  const id = document.activeElement?.id;
  await VIEWS[S.tab]($('#view'));
  if (id) document.getElementById(id)?.focus({ preventScroll: true });
};
function go(s) {
  S.tab = s; render();
  if ($('main').getBoundingClientRect().top < 0) $('main').scrollIntoView();
}
document.addEventListener('click', async e => {
  const b = e.target.closest('button,[data-add],[data-k],[data-node],canvas'); if (!b) return;
  const D = b.dataset;
  if (D.s) go(D.s);
  else if (D.layer) { S.layer = +D.layer; go(D.tab || 'block'); }
  else if (D.lay) { S.layer = +D.lay; redraw(); }
  else if (D.kindD) { S.dec.kind = D.kindD; S.dec.error = null; render(); $(`[data-kind-d=${D.kindD}]`).focus(); }
  else if (D.block) { S.block = +D.block; renderDiagram(S.structures[S.model]); }
  else if (D.node) { S.node = D.node; renderDiagram(S.structures[S.model]); $(`[data-node="${D.node}"]`)?.focus({ preventScroll: true }); }
  else if (D.go) go(D.go);
  else if (D.add) { if (!stop && !busy) addToken(+D.add); }
  else if (D.head) { S.head = +D.head; redraw(); }
  else if (b.dataset.mini) { S.head = +D.mini; redraw(); }
  else if (D.pos) { S.pos = +D.pos; redraw(); }
  else if (D.k) { A.sel = +D.k; pair(); }
  else if (D.cell) { const [l, p] = D.cell.split(',').map(Number); S.layer = l; S.pos = p; go('block'); }
  else if (D.toggle) { S.disabled.has(D.toggle) ? S.disabled.delete(D.toggle) : S.disabled.add(D.toggle); S.tab = 'experiments'; refresh(); }
  else if (D.use) use(D.use);
  else if (D.download) download(D.download);
  else if (D.alg) { S.conf = { ...S.conf, ...ALGORITHMS[D.alg][3] }; render(); }
  else if (D.ex) setup(EXERCISES[D.ex][2]);
  else if (b.id === 'matrix') {
    const r = b.getBoundingClientRect(), i = Math.floor((e.clientY - r.top) / A.side), j = Math.floor((e.clientX - r.left) / A.side);
    if (i >= 0 && i < A.T) { S.pos = i; await redraw(); if (j <= i && j >= 0) { A.sel = j; pair(); } }
  }
  else switch (b.id) {
    case 'draw-one': case 'draw-loop': if (!stop) draw(); break;
    case 'autorun': generate(1, true); break;
    case 'generate': generate(S.n, false); break;
    case 'clear-r': S.cont = []; setAnswer('', null); refresh(); break;
    case 'undo':
      if (stop) break;
      if (S.xray && S.ids) { const x = S.ids.slice(0, -1); setAnswer(textOf(x), x); } else setAnswer(S.answer.replace(/\s*\S+\s*$/, ''), null);
      refresh(); break;
    case 'reset': S.conf = { ...BASE }; render(); break;
    case 'thousand': thousand(); break;
    case 'enable-all': S.disabled.clear(); refresh(); break;
    case 'l-': S.layer = Math.max(0, S.layer - 1); redraw(); break;
    case 'l+': S.layer = Math.min(S.data.card.L - 1, S.layer + 1); redraw(); break;
    case 'animate': animate(); break;
    case 'lang': switchLang(); break;
    case 'measure': if (!stop && !busy) measure(); break;
    case 'probe-new': S.probes.push({ start: '', expected: '' }); render(); break;
  }
});
document.addEventListener('keydown', e => { // the diagram parts are drawings: they need Enter and Space
  const n = e.target.closest?.('[data-node]'); if (n && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); n.dispatchEvent(new MouseEvent('click', { bubbles: true })); }
});
function setup(c) {
  for (const k of ['mode', 'question', 'answer']) if (k in c) { S[k] = c[k]; $('#' + k).value = c[k]; }
  if ('answer' in c) S.ids = null;
  if (c.conf) { S.conf = { ...c.conf }; knobs(); }
  S.pos = null; S.cont = []; refresh(); go(c.tab); // refresh first: it marks the old data as outdated
}
async function download(m) {
  const p = $('#downloading'); document.querySelectorAll('[data-download]').forEach(b => { b.disabled = true; });
  const progress = t => { const q = $('#downloading'); if (q) q.textContent = t; };
  try {
    await stream('download', { model: m }, e => progress(e.total ? `${m}: ${num((e.completed || 0) / e.total * 100, 0)}%` : `${m}: ${e.status}`));
    await models(); if (S.model !== m) use(m); // watch() may have opened it already
  } catch (e) { progress(e.message); document.querySelectorAll('[data-download]').forEach(b => { b.disabled = false; }); }
}
const show = e => {
  const f = e.target.closest?.('[data-band]'); if (f) return showPop(popBand(+f.dataset.band), f);
  const g = e.target.closest?.('[data-g]'); if (!g) return;
  const [c, k] = g.dataset.g.split(',').map(Number); showPop(popToken(S.cont[c].g[k]), g);
};
document.addEventListener('mouseover', show); document.addEventListener('focusin', show);
document.addEventListener('mouseout', e => { if (e.target.closest?.('[data-g],[data-band],#matrix')) hidePop(); });
document.addEventListener('focusout', hidePop); addEventListener('scroll', hidePop, true);
document.addEventListener('mousemove', e => {
  if (e.target.id !== 'matrix') return;
  const r = e.target.getBoundingClientRect(), i = Math.floor((e.clientY - r.top) / A.side), j = Math.floor((e.clientX - r.left) / A.side);
  if (i < 0 || j < 0 || i >= A.T || j >= A.T) return hidePop();
  const n = k => `<code>${esc(visibleText(tokenName(S.data.ids[k])))}</code>`;
  showPop(j > i ? tx(`${n(i)} non può vedere ${n(j)}: viene dopo`, `${n(i)} cannot see ${n(j)}: it comes later`) : `${tx(`${n(i)} guarda ${n(j)}: `, `${n(i)} looks at ${n(j)}: `)}<b style="display:inline">${pct(A.weights[i * A.T + j])}</b>`, { getBoundingClientRect: () => ({ left: e.clientX, top: e.clientY - 6, bottom: e.clientY + 12, width: 0 }) });
});

/* ---------- status bar: live RAM and disk ---------- */
const GB = b => b == null ? '–' : b < 1e9 ? num(b / 1e6, 0) + ' MB' : num(b / 1e9, 1) + ' GB';
const ramLog = [];
let ramLogOf = null;
async function resources() {
  if (S.model && !document.hidden) {
    try {
      const m = S.model, r = await api('resources', { model: m, xray: S.xray });
      if (m === S.model && !S.opening) {
        if (ramLogOf !== m) { ramLog.length = 0; ramLogOf = m; }
        ramLog.push(r.ram || 0); if (ramLog.length > 80) ramLog.shift();
        $('#r-ram').textContent = r.ram ? GB(r.ram) : tx('non caricato', 'not loaded');
        $('#r-ram2').textContent = S.xray ? tx(`pesi ${GB(r.weights)}, KV cache ${GB(r.kv)}`, `weights ${GB(r.weights)}, KV cache ${GB(r.kv)}`) : r.ram ? (r.gpu ? `${num(r.gpu / r.ram * 100, 0)}${tx(`% su GPU`, `% on GPU`)}` : tx('tutto su CPU', 'all on CPU')) : tx('liberato da Ollama: si ricarica alla prossima richiesta', 'freed by Ollama: it reloads on the next request');
        $('#r-sys').textContent = tx(`${GB(r.sys_used)} di ${GB(r.sys_total)}`, `${GB(r.sys_used)} of ${GB(r.sys_total)}`); $('#r-sysb').style.width = r.sys_used / r.sys_total * 100 + '%';
        $('#r-disk').textContent = GB(r.disk); $('#r-disk2').textContent = tx(`${GB(r.free)} liberi`, `${GB(r.free)} free`);
        const c = $('#r-ram-chart'), g = c.getContext('2d'), mx = Math.max(...ramLog, 1) * 1.15, w = c.width / Math.max(20, ramLog.length - 1);
        g.clearRect(0, 0, c.width, c.height); g.beginPath();
        const x0 = Math.max(0, 21 - ramLog.length);
        ramLog.forEach((x, i) => g.lineTo((x0 + i) * w, c.height - 2 - x / mx * (c.height - 6)));
        g.strokeStyle = '#57c0d1'; g.lineWidth = 3; g.stroke();
        g.lineTo(c.width, c.height); g.lineTo(x0 * w, c.height); g.fillStyle = '#57c0d133'; g.fill();
      }
    } catch { if (!S.opening) $('#r-ram2').textContent = tx('misura non disponibile', 'measurement not available'); }
  }
  setTimeout(resources, 1500);
}

/* ---------- language: the page reloads and picks up where it was ---------- */
const TEXT_KEYS = ['question', 'answer', 'ids', 'pos'], RESUME_KEYS = ['mode', 'conf', 'tab', 'layer', 'head', 'block', 'node', 'n', 'max', 'search', 'filter', 'measures', 'dec', 'sim', 'probes'];
const snapshot = k => JSON.stringify(S[k], (c, v) => ['result', 'error', 'forKey', 'timer'].includes(c) ? undefined : v);
const INITIAL = Object.fromEntries([...TEXT_KEYS, ...RESUME_KEYS].map(k => [k, snapshot(k)])); // the examples still untouched change language too
function switchLang() {
  if (stop) S.ids = null; // interrupted while writing: the ids lag behind the text
  const texts = ['question', 'answer'].some(k => snapshot(k) !== INITIAL[k]) ? TEXT_KEYS : [];
  const saved = Object.fromEntries([...texts, ...RESUME_KEYS.filter(k => snapshot(k) !== INITIAL[k])].map(k => [k, JSON.parse(snapshot(k))]));
  sessionStorage.setItem('resume', JSON.stringify({ model: S.model, disabled: [...S.disabled], saved }));
  localStorage.setItem('lang', tx('en', 'it'));
  location.reload();
}
function restore() { // true if there was a session to restore
  const r = JSON.parse(sessionStorage.getItem('resume')); sessionStorage.removeItem('resume');
  if (!r || !S.models.some(m => m.name === r.model)) return false;
  use(r.model, { ...r.saved, disabled: new Set(r.disabled) });
  return true;
}

async function models() {
  const d = await api('models');
  const signature = JSON.stringify(d.models);
  if (signature === S.modelsSignature) return; // nothing new: leave the menu alone, it might be open
  S.modelsSignature = signature; S.models = d.models; S.suggested = d.suggested;
  const g = (t, l) => l.length ? `<optgroup label="${t}">${l.map(m => `<option value="${esc(m.name)}">${esc(m.name)}</option>`).join('')}</optgroup>` : '';
  $('#model').innerHTML = g(tx('Calcoli interni visibili', 'Internal computations visible'), d.models.filter(m => m.xray)) + g(tx('Solo struttura e previsioni', 'Structure and predictions only'), d.models.filter(m => !m.xray && !m.embedding && !m.decision))
    + g(tx('Embedding e decisionali (non scrivono)', 'Embedding and decision (they do not write)'), d.models.filter(m => !m.xray && (m.embedding || m.decision)));
  $('#model').value = S.model || '';
}
function firstModel() {
  const candidates = S.models.filter(m => !m.embedding && !m.decision).sort((a, b) => a.gb - b.gb), m = candidates.find(m => m.xray) || candidates[0] || S.models[0]; // the smallest: it opens sooner and is simpler
  if (m) use(m.name);
  return m;
}
async function connect() {
  const before = S.offline, had = !!S.modelsSignature;
  try { await models(); S.offline = null; } catch (e) { S.offline = e.message; } // Ollama is off: watch() tries again
  if (S.model) return;
  if (S.offline || !restore() && !firstModel()) { if (S.offline !== before || !had) render(); } // only on change: a download may be showing its progress
}
async function watch() { // a model downloaded or removed while the app is open shows up by itself
  if (!document.hidden) await connect();
  setTimeout(watch, 5000);
}
{ // initial size of the dedicated window (server.py, open_window); in a normal tab resizeTo does nothing
  const m = location.hash.match(/^#window=(\d+)x(\d+)$/);
  if (m) {
    const w = Math.min(+m[1], screen.availWidth), h = Math.min(+m[2], screen.availHeight);
    resizeTo(w, h); moveTo(screen.availLeft + (screen.availWidth - w) / 2, screen.availTop + (screen.availHeight - h) / 2);
    history.replaceState(null, '', '/'); // reloading keeps the size chosen by hand
  }
}
(async () => {
  document.documentElement.lang = LANG;
  if (LANG === 'en') for (const e of document.querySelectorAll('[data-en],[data-en-title],[data-en-label]')) {
    if (e.dataset.en) e.textContent = e.dataset.en;
    if (e.dataset.enTitle) e.title = e.dataset.enTitle;
    if (e.dataset.enLabel) e.setAttribute('aria-label', e.dataset.enLabel);
  }
  $('#question').value = S.question; $('#answer').value = S.answer;
  render(); resources();
  try {
    SOURCE = await api('source'); await connect();
  } catch (e) { warn(esc(e.message)); }
  setTimeout(watch, 5000);
})();
