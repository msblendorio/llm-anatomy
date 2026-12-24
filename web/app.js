'use strict';
// interface language: the one chosen with the button, otherwise the browser's. tx(Italian, English) picks the text
const LINGUA = localStorage.getItem('lingua') || (navigator.language.startsWith('it') ? 'it' : 'en');
const tx = (it, en) => LINGUA === 'it' ? it : en;
const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const vedi = s => String(s).replace(/ /g, '·').replace(/\n/g, '↵').replace(/\t/g, '⇥').replace(/\r/g, '␍') || '∅';
const num = (x, d = 2) => x == null ? '–' : Number(x).toLocaleString(tx('it-IT', 'en-US'), { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = x => x == null ? '–' : x > 0 && x < 1e-4 ? tx('<0,01%', '<0.01%') : num(x * 100) + '%';
const posto = n => tx(num(n, 0) + '°', '#' + num(n, 0));
const vettore = o => { const b = Uint8Array.from(atob(o.b), c => c.charCodeAt(0)); return new Float32Array(b.buffer); };

const BASE = { temp: 1, top_k: 0, top_p: 1, min_p: 0.05, rep: 1, seed: 42 };
const MANOPOLE = [
  ['temp', tx('Temperatura', 'Temperature'), 0, 2, .05, tx('Divide i logit: bassa = distribuzione appuntita, alta = piatta. 0 = sempre il primo.', 'Divides the logits: low = peaked distribution, high = flat. 0 = always the top token.')],
  ['top_k', 'Top-k', 0, 200, 1, tx('Tiene solo i k token più probabili. 0 = spento.', 'Keeps only the k most likely tokens. 0 = off.')],
  ['top_p', 'Top-p', 0, 1, .01, tx('Tiene i primi token finché la loro somma arriva a p. 1 = spento.', 'Keeps the top tokens until their sum reaches p. 1 = off.')],
  ['min_p', 'Min-p', 0, 1, .005, tx('Tiene i token con almeno questa frazione della probabilità del primo. 0 = spento.', 'Keeps tokens with at least this fraction of the top token\'s probability. 0 = off.')],
  ['rep', tx('Penalità di ripetizione', 'Repetition penalty'), 1, 2, .05, tx('Abbassa i logit dei token comparsi negli ultimi 64. 1 = spenta.', 'Lowers the logits of tokens seen in the last 64. 1 = off.')],
  ['seed', tx('Seme', 'Seed'), 0, 9999, 1, tx('Stesso seme e stessi parametri = stesso testo.', 'Same seed and same settings = same text.')],
];
const VIA = [['mappa', tx('Architettura', 'Architecture')], ['attention', 'Attention Q·K·V'], ['blocco', tx('Blocco transformer', 'Transformer block')], ['router', tx('Router degli esperti', 'Expert router')], ['layer', tx('Tutti i layer', 'All layers')], ['prossimo', tx('Prossimo token', 'Next token')], ['sampling', tx('Algoritmi di sampling', 'Sampling algorithms')]];
const PROVE = [['decisione', tx('Decisione', 'Decision')], ['somiglianza', tx('Somiglianza', 'Similarity')], ['esperimenti', tx('Spegni pezzi', 'Switch parts off')], ['conoscenza', tx('Che cosa sa', 'What it knows')], ['efficienza', tx('Efficienza', 'Efficiency')], ['esercizi', tx('Esercizi', 'Exercises')]];
const S = { modelli: [], modello: null, raggi: false, modo: 'diretta', domanda: tx('Scrivi un racconto breve di qualità letteraria', 'Write a short story of literary quality'),
  risposta: tx('La vecchia casa del faro', 'The old lighthouse'), ids: null, conf: { ...BASE }, scheda: 'mappa', layer: 0, head: 0, pos: null,
  spenti: new Set(), dati: null, vocab: [], vocabDi: null, cont: [], cerca: '', filtro: 'tutti', n: 4, max: 64 };
let giro = 0, giroVista = 0, occupato = false, stop = null, // occupato = S.dati does not match the text yet
   timer = null, animazione = null;

async function api(via, corpo) {
  let r;
  try {
    r = await fetch('/api/' + via, corpo === undefined ? { headers: { 'X-Lingua': LINGUA } } : { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Lingua': LINGUA }, body: JSON.stringify(corpo) });
  } catch { throw new Error(tx('Il server di LLM Anatomy non risponde: riavvia avvia.command.', 'The LLM Anatomy server is not responding: restart avvia.command.')); }
  const d = await r.json();
  if (d.errore) throw new Error(d.errore);
  return d;
}
async function flusso(via, corpo, ogni, segnale) {
  const r = await fetch('/api/' + via, { method: 'POST', signal: segnale, headers: { 'Content-Type': 'application/json', 'X-Lingua': LINGUA }, body: JSON.stringify(corpo) });
  const lettore = r.body.getReader(), dec = new TextDecoder();
  let coda = '';
  for (;;) {
    const { done, value } = await lettore.read();
    if (done) break;
    coda += dec.decode(value, { stream: true });
    const righe = coda.split('\n'); coda = righe.pop();
    for (const x of righe) if (x) { const e = JSON.parse(x); if (e.errore || e.error) throw new Error(e.errore || e.error); ogni(e); }
  }
}
const avvisa = t => { const a = $('#avviso'); a.hidden = !t; a.innerHTML = t || ''; };
const richiesta = extra => ({ modello: S.modello, raggi: S.raggi, modo: S.modo, domanda: S.domanda, risposta: S.risposta,
  risposta_ids: S.ids, spenti: [...S.spenti], ...extra });
const nome = i => S.vocab[i] ?? '#' + i;

/* ---------- sampling: same logic as motore/campionamento.py ---------- */
function filtra(logit, c, recenti) {
  const n = logit.length, x = Float64Array.from(logit), r = c.rep || 1;
  if (r !== 1) for (const i of new Set(recenti)) x[i] = x[i] > 0 ? x[i] / r : x[i] * r;
  const memo = filtra.memo ??= new WeakMap(); // without the penalty the ranking never changes: sort only once
  let ord = r === 1 && memo.get(logit);
  if (!ord) { ord = Uint32Array.from(x.keys()).sort((a, b) => x[b] - x[a] || a - b); if (r === 1) memo.set(logit, ord); }
  const p = new Float64Array(n), t = c.temp <= 0 ? 1 : c.temp, m = x[ord[0]];
  let somma = 0;
  for (let j = 0; j < n; j++) somma += p[j] = Math.exp((x[ord[j]] - m) / t); // p is in ranking order
  for (let j = 0; j < n; j++) p[j] /= somma;
  let tieni = c.temp <= 0 ? 1 : c.top_k > 0 ? Math.min(c.top_k, n) : n;
  if (c.temp > 0) {
    if (c.top_p < 1) {
      let tot = 0; for (let j = 0; j < tieni; j++) tot += p[j];
      let cum = 0, j = 0; while (j < tieni && (cum += p[j] / tot) < c.top_p) j++;
      tieni = Math.min(j + 1, tieni);
    }
    let j = 1; while (j < tieni && p[j] >= c.min_p * p[0]) j++;
    tieni = j;
  }
  let massa = 0; for (let j = 0; j < tieni; j++) massa += p[j];
  return { ord, p, tieni, massa, x };
}
if (typeof module !== 'undefined') module.exports = { filtra };

/* ---------- refresh ---------- */
function presto(ms = 350) { ++giro; occupato = true; clearTimeout(timer); timer = setTimeout(aggiorna, ms); }
async function aggiorna() {
  clearTimeout(timer);
  if (!S.modello) return;
  const io = ++giro, conIds = !!S.ids;
  occupato = true; stato(tx('Calcolo…', 'Computing…'));
  try {
    if (S.lascia) { // free the memory first, then load the new model
      const x = S.lascia; S.lascia = null;
      await api('rilascia', x).catch(() => {});
      if (io !== giro) return;
    }
    let d;
    if (S.raggi) {
      const r = await api('passo', richiesta());
      if (io !== giro) return;
      if (S.vocabDi !== S.modello) { const v = await api('vocabolario'); if (io !== giro) return; S.vocab = v.token; S.vocabDi = v.nome; }
      d = { ...r, logit: vettore(r.logit), base: r.base && vettore(r.base) };
      S.ids = r.ids.slice(r.n_pre);
      if (conIds && !stop) scriviRisposta(r.testo, S.ids); // one emoji can span several tokens: the server puts it back together
      if (S.pos != null && S.pos >= r.ids.length) S.pos = null;
      S.layer = Math.min(S.layer, r.scheda.L - 1); S.head = Math.min(S.head, r.scheda.H - 1);
      avvisa(embedding() ? tx(`<b>${esc(S.modello)}</b> trasforma un testo in un vettore, non scrive. <button class="link" data-vai="somiglianza">Provalo nella scheda Somiglianza</button>. Le schede sulle previsioni sono nascoste.`, `<b>${esc(S.modello)}</b> turns a text into a vector, it does not write. <button class="link" data-vai="somiglianza">Try it in the Similarity tab</button>. The prediction tabs are hidden.`) : r.scheda.avviso && esc(r.scheda.avviso));
    } else if (decisione() || embedding()) {
      d = { ids: null, logit: new Float32Array(0) };
      avvisa(embedding() ? tx(`<b>${esc(S.modello)}</b> trasforma un testo in un vettore, non scrive. <button class="link" data-vai="somiglianza">Provalo nella scheda Somiglianza</button>. Le schede sulle previsioni sono nascoste.`, `<b>${esc(S.modello)}</b> turns a text into a vector, it does not write. <button class="link" data-vai="somiglianza">Try it in the Similarity tab</button>. The prediction tabs are hidden.`) : tx(`<b>${esc(S.modello)}</b> non scrive: gli dai un testo e delle opzioni, e dà la probabilità di ciascuna. <button class="link" data-vai="decisione">Provalo nella scheda Decisione</button>. Le schede sulle previsioni sono nascoste.`, `<b>${esc(S.modello)}</b> does not write: you give it a text and some options, and it gives the probability of each. <button class="link" data-vai="decisione">Try it in the Decision tab</button>. The prediction tabs are hidden.`));
    } else {
      const r = await api('primi20', richiesta());
      if (io !== giro) return;
      d = { ids: null, ms: r.ms, logit: Float32Array.from(r.primi, x => x[1]), nomi: r.primi.map(x => x[0]) };
      avvisa('');
    }
    S.dati = d;
  } catch (e) {
    if (io !== giro) return;
    S.dati = null; avvisa(esc(e.message));
  }
  occupato = false; S.apro = null;
  stato(S.dati?.ms ? tx(`ultimo calcolo ${num(S.dati.ms, 0)} ms`, `last run ${num(S.dati.ms, 0)} ms`) : ''); sinistra(); disegna();
}
const stato = t => { $('#stato').textContent = t; };

function sinistra() {
  const d = S.dati, c = d?.scheda;
  $('#scheda').textContent = c ? `${c.arch} · ${tx(`${c.L} layer · ${c.H} head · d=`, `${c.L} layers · ${c.H} heads · d=`)}${c.d} · ${c.quant}` : S.modello && !S.raggi ? embedding() ? tx('modello di embedding, via Ollama', 'embedding model, via Ollama') : decisione() ? tx('modello decisionale, via Ollama', 'decision model, via Ollama') : tx('struttura e previsioni, via Ollama', 'structure and predictions, via Ollama') : '';
  const libero = S.modo === 'libero';
  $('#et-domanda').textContent = libero ? tx('Testo da continuare', 'Text to continue') : tx('Domanda', 'Question');
  $('#et-risposta').textContent = libero ? tx('Continuazione fin qui', 'Continuation so far') : tx('Risposta fin qui', 'Answer so far');
  $('#modo option[value=ragiona]').disabled = !(S.raggi && (!c || c.ragiona));
  $('#nota-modo').textContent = libero ? tx('Il testo entra così com\'è, senza marcatori di chat.', 'The text goes in as it is, without chat markers.')
    : S.modo === 'ragiona' ? tx('Il modello ragiona prima di rispondere: i primi token sono il suo ragionamento.', 'The model reasons before answering: the first tokens are its reasoning.')
      : c?.ragiona ? tx('Il ragionamento viene chiuso subito, con un blocco <think></think> vuoto prima del tuo testo.', 'Reasoning is closed at once, with an empty <think></think> block before your text.') : tx('La domanda viene avvolta nei marcatori di chat del modello.', 'The question is wrapped in the model\'s chat markers.');
  $('#annulla').disabled = !(S.ids ? S.ids.length : S.risposta);
  $('#uno').parentElement.hidden = embedding() || decisione();
  $('#uno').disabled = !!stop || !d?.logit.length; $('#corri').disabled = !stop && !d?.logit.length;
  $('#ingresso').hidden = !d?.ids;
  if (d?.ids) {
    $('#n-token').textContent = num(d.ids.length, 0);
    $('#token').innerHTML = d.ids.map((i, k) => `${tx(`<span title="posizione ${k} · #${i}">`, `<span title="position ${k} · #${i}">`)}${esc(vedi(nome(i)))}</span>`).join('');
  }
}
function scriviRisposta(testo, ids) { S.risposta = testo; S.ids = ids; $('#risposta').value = testo; }
function aggiungi(j) { // j = index in the current distribution
  const d = S.dati;
  if (S.raggi) S.ids = [...S.ids, j]; else S.risposta += d.nomi[j];
  if (S.raggi) S.risposta = testoDa(S.ids);
  $('#risposta').value = S.risposta;
  aggiorna();
}
const testoDa = ids => ids.map(nome).join('');
function estrai() {
  const d = S.dati; if (!d || occupato) return;
  const f = filtra(d.logit, S.conf, (d.ids || []).slice(-64));
  let u = Math.random() * f.massa, j = 0;
  while (j < f.tieni - 1 && (u -= f.p[j]) > 0) j++;
  aggiungi(f.ord[j]);
}

/* ---------- token popup ---------- */
function apriPop(html, el) {
  const p = $('#pop'), r = el.getBoundingClientRect();
  p.innerHTML = html; p.hidden = false;
  const h = p.offsetHeight, w = p.offsetWidth;
  p.style.left = Math.max(8, Math.min(r.left + r.width / 2 - w / 2, innerWidth - w - 8)) + 'px';
  p.style.top = (r.top - h - 8 > 8 ? r.top - h - 8 : r.bottom + 8) + 'px';
}
const chiudiPop = () => { $('#pop').hidden = true; };
function popToken(g) {
  const v = (r, t, p, sc) => `<div class="v${sc ? ' sc' : ''}"><span>${r ?? '>20'}</span><span>${esc(vedi(t))}</span><span>${pct(p)}</span></div>`;
  let h = `<b>${g.rango === 1 ? tx('Il più probabile', 'Most likely') : g.rango ? tx(g.rango + '° più probabile', '#' + g.rango + ' most likely') : tx('Oltre il 20° posto', 'Outside the top 20')}</b>`;
  h += g.primi.map(([t, p], i) => v(i + 1, t, p, i + 1 === g.rango)).join('');
  if (!g.rango || g.rango > g.primi.length) h += v(g.rango, g.t, g.p, true);
  return h + `<div class="nota">${tx(`Prima dei filtri · temperatura `, `Before the filters · temperature `)}${num(g.temp, 2)}${g.ms ? ` · ${num(g.ms, 0)} ms` : ''}</div>`;
}

/* ---------- views ---------- */
// embedding models do not predict tokens: the prediction tabs make no sense
const PREVISIONI = ['layer', 'prossimo', 'sampling', 'esperimenti', 'conoscenza', 'efficienza'];
const embedding = () => !!S.modelli?.find(x => x.nome === S.modello)?.embedding;
const decisione = () => !!S.modelli?.find(x => x.nome === S.modello)?.decisione; // chooses among given options, with an API of its own
const esperti = () => S.raggi && !!S.modelli?.find(x => x.nome === S.modello)?.esperti; // MoE with visible internals
const visibile = k => k === 'router' ? esperti() : k === 'decisione' ? decisione() : k === 'somiglianza' ? embedding() : !(embedding() || decisione()) || !PREVISIONI.includes(k);
const VISTE = {};
function disegna() {
  clearInterval(animazione); animazione = null; chiudiPop();
  if (!visibile(S.scheda)) S.scheda = 'mappa';
  $('#domanda').closest('section').hidden = embedding() && !S.raggi || decisione() || S.scheda === 'somiglianza'; // boxes not needed here
  const voci = l => l.filter(x => visibile(x[0])).map(([k, t]) => `<button role="tab" data-s="${k}" aria-selected="${S.scheda === k}">${t}</button>`).join('');
  const aFuoco = document.activeElement?.dataset.s;
  $('#schede').innerHTML = `<div class="via"><p class="gr">${tx(`Il percorso di un token`, `A token's journey`)}</p>${voci(VIA)}</div><div><p class="gr">${tx(`Mettilo alla prova`, `Put it to the test`)}</p>${voci(PROVE)}</div>`;
  if (aFuoco) $(`[data-s="${aFuoco}"]`).focus({ preventScroll: true });
  const sb = $('#spenti-barra');
  sb.hidden = !S.spenti.size;
  sb.innerHTML = `${tx(`Pezzi spenti: `, `Parts switched off: `)}<b>${[...S.spenti].map(etichettaSpento).join(', ')}</b>${tx(`. Tutte le schede mostrano il modello modificato. `, `. Every tab shows the modified model. `)}<button class="link" id="riaccendi">${tx(`Riaccendi tutto`, `Switch all back on`)}</button>`;
  const v = $('#vista'); v.dataset.sch = S.scheda;
  if (S.apro && S.scheda !== 'esercizi') {
    const x = S.modelli.find(m => m.nome === S.modello);
    v.innerHTML = `<h2>${tx(`Carico ${esc(S.modello)}…</h2>`, `Loading ${esc(S.modello)}…</h2>`)}<p>${tx(`${S.raggi ? 'LLM Anatomy apre' : 'Ollama carica in memoria'} ${num(x.gb, 1)} GB di pesi: `, `${S.raggi ? 'LLM Anatomy is opening' : 'Ollama is loading into memory'} ${num(x.gb, 1)} GB of weights: `)}<b id="secondi">0 s</b>.${x.gb > 15 ? tx(' Con un modello così grande possono volerci decine di secondi.', ' With a model this large it can take tens of seconds.') : ''}</p>`;
    return;
  }
  if (['layer', 'attention', 'blocco', 'router', 'esperimenti'].includes(S.scheda) && S.modello && !S.raggi) return serveRaggi(v);
  if (!S.dati && !['esercizi', 'conoscenza', 'efficienza', 'decisione', 'somiglianza'].includes(S.scheda)) { v.innerHTML = tx('<p class="nota">In attesa del modello…</p>', '<p class="nota">Waiting for the model…</p>'); return; }
  VISTE[S.scheda](v);
}
const etichettaSpento = k => { const [l, p] = k.split('.'); return `layer ${l} ${p === 'mlp' ? esperti() ? tx('esperti', 'experts') : 'MLP' : p === 'attn' ? 'attention' : 'head ' + p.slice(1)}`; };

function serveRaggi(v) {
  const m = S.modelli.find(x => x.nome === S.modello), pronti = S.modelli.filter(x => x.raggi);
  v.innerHTML = `${S.dati ? `<h2>${esc(S.modello)}${decisione() || embedding() ? '' : tx(' è caricato in Ollama e pronto', ' is loaded in Ollama and ready')}</h2>
    <p>${tx(`Con questo modello puoi usare:`, `With this model you can use:`)}</p><div class="riga">${[['mappa', tx('Architettura', 'Architecture')], ['prossimo', tx('Prossimo token', 'Next token')], ['sampling', tx('Algoritmi di sampling', 'Sampling algorithms')], ['conoscenza', tx('Che cosa sa', 'What it knows')], ['decisione', tx('Decisione', 'Decision')], ['somiglianza', tx('Somiglianza', 'Similarity')]].filter(x => visibile(x[0])).map(([k, t]) => `<button class="primo" data-vai="${k}">${t}</button>`).join('')}</div>
    <div id="com-e"></div><h3>${tx(`Perché qui non ci sono i valori calcolati`, `Why there are no computed values here`)}</h3>` : tx('<h2>Questa scheda ha bisogno dei pesi del modello</h2>', '<h2>This tab needs the model\'s weights</h2>')}
    <p>${tx(`Ollama restituisce solo i token più probabili, non quello che succede dentro. Per vedere Q, K, V LLM Anatomy apre il file dei pesi con un motore suo, che conosce i transformer classici: Llama, Mistral, SmolLM, Qwen 2 e 3, Gemma 3, Granite a esperti.`, `Ollama returns only the most likely tokens, not what happens inside. To show Q, K, V, LLM Anatomy opens the weights file with an engine of its own, which knows the classic transformers: Llama, Mistral, SmolLM, Qwen 2 and 3, Gemma 3, Granite MoE.`)}</p>
    ${m ? `<p><b>${esc(m.nome)}</b>: ${esc(m.motivo || '')}.</p>` : ''}
    ${pronti.length ? `<h3>${tx(`Pronti sul tuo computer`, `Ready on your computer`)}</h3><div class="riga">${pronti.map(x => `<button data-usa="${esc(x.nome)}">${esc(x.nome)}${x.embedding ? ' (embedding)' : ''}</button>`).join('')}</div>` : ''}
    <h3>${tx(`Da scaricare con Ollama`, `To download with Ollama`)}</h3><p class="nota">${tx(`Bastano modelli piccoli: il meccanismo è lo stesso dei grandi.`, `Small models are enough: the mechanism is the same as in large ones.`)}</p>
    <div class="riga">${S.consigliati.filter(c => !S.modelli.some(x => x.nome === c[0])).map(c => `<button data-scarica="${c[0]}">${c[0]} · ${tx(c[1], c[1].replace(',', '.'))}</button>`).join('')}</div><p id="scarico" class="nota"></p>`;
  const nm = S.modello, sc = S.scheda; // the real structure can be shown anyway
  if (S.dati) strutturaDi(nm).then(s => {
    const el = $('#com-e'); if (!el || S.modello !== nm || S.scheda !== sc) return;
    const quali = [...tipiDi(s, 'mix'), ...(sc === 'attention' ? [] : tipiDi(s, 'ffn'))];
    el.innerHTML = `<h3>${sc === 'attention' ? tx('Che attention usa', 'Which attention it uses') : tx('Com\'è fatto dentro', 'What is inside')}</h3>${filaBlocchi(s, false)}<div style="margin:12px 0 0 -46px">${quali.map(k => cartaTipo(s, k) + (sc === 'attention' ? `<div class="scx" style="margin:8px 0 18px 46px">${dentroMix(s, s.blocchi.find(b => b.mix === k))}</div>` : '')).join('')}</div>${sc === 'attention' ? '' : `<ul>${noteBlocco(s).map(x => `<li>${x}</li>`).join('')}</ul>`}`;
  }).catch(() => {});
}

/* ---------- architecture: read from the model files (motore/struttura.py), same code for every model ---------- */
S.strutture = {};
const mil = x => x >= 1e9 ? num(x / 1e9, 1) + tx(' miliardi', ' billion') : x >= 1e6 ? num(x / 1e6, 0) + tx(' milioni', ' million') : num(x, 0), forma = (...x) => x.map(y => num(y, 0)).join(' × ');
const TIPI = { piena: ['A', tx('Attention completa', 'Full attention'), 'att'], finestra: ['F', tx('Attention a finestra', 'Sliding-window attention'), 'fin'], lineare: ['L', tx('Attention lineare', 'Linear attention'), 'lin'], ssm: ['S', 'State space (Mamba)', 'lin'], mlp: ['M', 'MLP', 'mlp'], esperti: ['E', tx('Esperti (MoE)', 'Experts (MoE)'), 'esp'] };
const IGNOTO = ['?', tx('Tipo non riconosciuto', 'Unrecognized type'), 'norm'];
async function strutturaDi(m) { return S.strutture[m] ??= await api('struttura', { modello: m }); }
const tipiDi = (s, k) => [...new Set(s.blocchi.map(b => b[k]))].filter(Boolean);
const elencoLayer = b => { // 0, 1, 2, 4 -> "0-2, 4"
  const n = b.map(x => x.strati[0]), g = []; for (const x of n) g.length && g.at(-1)[1] === x - 1 ? g.at(-1)[1] = x : g.push([x, x]);
  return g.length > 9 ? '' : g.map(([a, z]) => a === z ? a : `${a}-${z}`).join(', ');
};
function filaBlocchi(s, clic) {
  const cella = b => { const ib = s.blocchi.indexOf(b); const [l, t, c] = TIPI[b.mix] || IGNOTO, [l2, t2, c2] = TIPI[b.ffn] || ['', '', '']; const nome = tx(`layer ${b.strati.join(' e ')}: ${t}${t2 ? ' + ' + t2 : ''} · ${mil(b.par)} parametri${b.memoria ? ' · memoria di n-grammi' : ''}`, `layer ${b.strati.join(' and ')}: ${t}${t2 ? ' + ' + t2 : ''} · ${mil(b.par)} parameters${b.memoria ? ' · n-gram memory' : ''}`);
    return `<${clic ? `button data-blocco="${ib}"` : 'span'} class="cella" title="${nome}" aria-label="${nome}"><i class="p-${c}">${l}</i>${t2 ? `<i class="p-${c2}">${l2}</i>` : '<i class="vuota"></i>'}<small>${b.strati[0]}</small></${clic ? 'button' : 'span'}>`; };
  const g = s.giro, dentro = b => g && b.strati[0] >= g.da && b.strati[0] <= g.a, pezzo = f => s.blocchi.filter(f).map(cella).join('');
  const usati = [...tipiDi(s, 'mix'), ...tipiDi(s, 'ffn')];
  return `<div class="legenda">${usati.map(k => `<span><i class="p-${TIPI[k][2]}">${TIPI[k][0]}</i>${TIPI[k][1]}: ${s.blocchi.filter(b => b.mix === k || b.ffn === k).length}</span>`).join('')}${s.blocchi.some(b => !b.mix) ? `<span><i class="p-norm">?</i>${IGNOTO[1]}</span>` : ''}</div>
    <div class="scx"><div class="fila">${g ? pezzo(b => b.strati[0] < g.da) + `<div class="giro"><b>${tx(`× ${g.volte} volte`, `× ${g.volte} times`)}</b><div class="fila">${pezzo(dentro)}</div></div>` + pezzo(b => b.strati[0] > g.a) : pezzo(() => true)}</div></div>`;
}
const stadio = (p, t, destra, testo) => `<div class="stadio p-${p} ${p === 'res' ? 'res' : ''}"><div class="testa"><b>${t}</b><span class="mono tenue">${destra}</span></div>${testo}</div>`;
function cartaTipo(s, k) {
  const b = s.blocchi.filter(x => x.mix === k || x.ffn === k), quali = elencoLayer(b), dove = b.length === s.blocchi.length ? tx('in tutti i blocchi', 'in every block') : tx(`in ${b.length} blocchi su ${s.blocchi.length}${quali ? ` (layer ${quali})` : ''}`, `in ${b.length} of ${s.blocchi.length} blocks${quali ? ` (layers ${quali})` : ''}`);
  const c = (...p) => p.filter(Boolean).join(' ');
  const comune = c(s.Hkv && s.Hkv < s.H && tx(`Le ${s.H} head di Q condividono ${s.Hkv === 1 ? 'una sola head' : s.Hkv + ' head'} di K e V, per occupare meno memoria.`, `The ${s.H} Q heads share ${s.Hkv === 1 ? 'a single K and V head' : s.Hkv + ' K and V heads'}, to use less memory.`),
    s.qk_norm && tx('Q e K vengono normalizzati prima del confronto.', 'Q and K are normalized before being compared.'), s.cancello && tx('Un cancello (gate) decide quanta parte del risultato far passare.', 'A gate decides how much of the result to let through.'));
  const x = {
    piena: [tx('Attention completa', 'Full attention'), s.H ? tx(`${s.H} head${s.hd ? ' da ' + s.hd : ''}`, `${s.H} heads${s.hd ? ' of size ' + s.hd : ''}`) : '', c(tx(`<b>I token si parlano.</b> ${s.causale ? 'Ognuno guarda sé stesso e quelli prima, mai quelli dopo' : 'Ognuno guarda tutti gli altri, prima e dopo di sé'}, e raccoglie le informazioni che gli servono.`, `<b>Tokens talk to each other.</b> ${s.causale ? 'Each one looks at itself and at those before it, never at those after' : 'Each one looks at all the others, before and after it'}, and gathers the information it needs.`), comune,
      s.scelti && b.some(y => y.indice) && tx(`Non li guarda tutti: un piccolo indice, con pesi suoi, sceglie prima i ${num(s.scelti, 0)} token più promettenti, poi l'attention lavora solo su quelli.`, `It does not look at all of them: a small index, with weights of its own, first picks the ${num(s.scelti, 0)} most promising tokens, then attention works only on those.`), s.blocchi.some(y => y.limite_qk) && tx('La lunghezza di Q e K ha un limite massimo.', 'The length of Q and K is capped.'))],
    finestra: [tx('Attention a finestra', 'Sliding-window attention'), s.finestra ? tx(`ultimi ${num(s.finestra, 0)} token`, `last ${num(s.finestra, 0)} tokens`) : '', c(tx('Come quella completa, ma ogni token guarda solo i più vicini. Costa meno; ai ricordi lontani pensano i layer con attention completa.', 'Like full attention, but each token looks only at the nearest ones. It costs less; distant memories are left to the full-attention layers.'), !tipiDi(s, 'mix').includes('piena') && comune)],
    lineare: [tx('Attention lineare', 'Linear attention'), s.lineare?.H ? s.lineare.H + tx(' head', ' heads') + (s.lineare.Hv && s.lineare.Hv !== s.lineare.H ? tx(` per Q e K, ${s.lineare.Hv} per V`, ` for Q and K, ${s.lineare.Hv} for V`) : '') : '', tx('Non confronta ogni token con tutti quelli prima. Tiene un <b>riassunto di dimensione fissa</b> del testo: a ogni token ne dimentica una parte e scrive qualcosa di nuovo. Il costo per token non cresce con la lunghezza del testo, ma i dettagli lontani si ritrovano peggio.', 'It does not compare each token with all the earlier ones. It keeps a <b>fixed-size summary</b> of the text: at each token it forgets part of it and writes something new. The cost per token does not grow with the length of the text, but distant details are harder to recover.')],
    ssm: ['State space (Mamba)', '', tx('Al posto dell\'attention tiene uno <b>stato di dimensione fissa</b> che si aggiorna a ogni token. Non confronta i token tra loro: il costo non cresce con la lunghezza del testo.', 'Instead of attention it keeps a <b>fixed-size state</b> that is updated at each token. It does not compare tokens with each other: the cost does not grow with the length of the text.')],
    mlp: ['MLP', s.d_ff ? `${forma(s.d)} → ${forma(s.d_ff)} → ${forma(s.d)}` : '', tx(`<b>Ogni token elabora da solo</b> quello che ha raccolto${s.d_ff ? `, passando per ${num(s.d_ff, 0)} neuroni` : ''}.`, `<b>Each token processes on its own</b> what it has gathered${s.d_ff ? `, passing through ${num(s.d_ff, 0)} neurons` : ''}.`)],
    esperti: [tx('Esperti (MoE)', 'Experts (MoE)'), s.esperti ? tx(`${s.esperti.attivi ?? '?'} attivi su ${s.esperti.n}`, `${s.esperti.attivi ?? '?'} of ${s.esperti.n} active`) : '', s.esperti ? c(tx(`Al posto di una sola MLP ce ne sono <b>${s.esperti.n} più piccole</b>. Per ogni token un selettore (router) ne accende ${s.esperti.attivi ?? 'alcune'}${s.esperti.comune ? ', più una comune sempre accesa' : ''}.`, `Instead of a single MLP there are <b>${s.esperti.n} smaller ones</b>. For each token a router turns on ${s.esperti.attivi ?? 'some'} of them${s.esperti.comune ? ', plus a shared one that is always on' : ''}.`),
      s.esperti.attivi && tx(`Dei ${mil(s.esperti.par)} di parametri degli esperti, ogni token ne usa circa ${mil(s.esperti.par * s.esperti.attivi / s.esperti.n)}: per questo un modello così grande può essere veloce.`, `Of the experts' ${mil(s.esperti.par)} parameters, each token uses about ${mil(s.esperti.par * s.esperti.attivi / s.esperti.n)}: that is why such a large model can be fast.`)) : tx('Più MLP piccole: per ogni token se ne accendono solo alcune.', 'Several small MLPs: only a few are turned on for each token.')],
  }[k];
  return stadio(TIPI[k][2], x[0], x[1], `<p>${x[2]} <span class="nota">${tx(`Presente ${dove}.`, `Present ${dove}.`)}</span></p>`);
}
function noteBlocco(s) { // features that apply to the whole model
  const L = s.blocchi.length, dopo = s.giro && L + (s.giro.volte - 1) * s.blocchi.filter(b => b.strati[0] >= s.giro.da && b.strati[0] <= s.giro.a).length, mem = s.blocchi.find(b => b.memoria);
  return [s.giro && tx(`<b>Layer ripetuti.</b> I layer da ${s.giro.da} a ${s.giro.a} vengono attraversati ${s.giro.volte} volte con gli stessi pesi: ${L} blocchi nel file, ${dopo} passaggi per ogni token.`, `<b>Repeated layers.</b> Layers ${s.giro.da} to ${s.giro.a} are traversed ${s.giro.volte} times with the same weights: ${L} blocks in the file, ${dopo} passes for each token.`),
    s.flussi && tx(`<b>Residuo a ${s.flussi} flussi.</b> Invece di un solo vettore per token ne scendono ${s.flussi} in parallelo; ogni pezzo impara da quali leggere e in quali scrivere.`, `<b>Residual with ${s.flussi} streams.</b> Instead of a single vector per token, ${s.flussi} flow in parallel; each part learns which to read from and which to write to.`),
    s.residuo_attention && tx('<b>Attention sul residuo.</b> Un pezzo non riceve soltanto la somma di quello che c\'è prima: sceglie con un\'attention quali uscite dei blocchi precedenti riprendere.', '<b>Attention over the residual.</b> A part does not just receive the sum of what came before: it uses attention to choose which outputs of the previous blocks to reuse.'),
    mem && tx(`<b>Memoria di n-grammi.</b> Nel layer ${mem.strati[0]} una grande tabella riconosce sequenze di token vicini e aggiunge un vettore già pronto: ${mil(s.parti.memoria)} di parametri, consultati e non calcolati.`, `<b>N-gram memory.</b> In layer ${mem.strati[0]} a large table recognizes sequences of neighboring tokens and adds a ready-made vector: ${mil(s.parti.memoria)} parameters, looked up rather than computed.`),
    s.norm_dopo && tx('<b>Normalizzazione doppia.</b> Attention e MLP vengono normalizzate anche in uscita, prima di sommarsi al residuo.', '<b>Double normalization.</b> Attention and MLP are also normalized on the way out, before being added to the residual.'),
    s.conv && tx(`<b>Piccole convoluzioni.</b> Mescolano ogni token con quelli subito accanto: ${s.blocchi.some(b => b.conv_su.includes('q')) ? 'su Q, K e V' : 'su K e V, non su Q'}${s.blocchi.every(b => b.conv_su.length) ? '' : ', solo in alcuni layer'}.${s.blocchi.some(b => b.conv_vettore) ? ' Altre due lavorano sul vettore intero, una per l\'attention e una per gli esperti: non sono disegnate, perché il file non dice in che punto.' : ''}`, `<b>Small convolutions.</b> They mix each token with those right next to it: ${s.blocchi.some(b => b.conv_su.includes('q')) ? 'on Q, K and V' : 'on K and V, not on Q'}${s.blocchi.every(b => b.conv_su.length) ? '' : ', only in some layers'}.${s.blocchi.some(b => b.conv_vettore) ? ' Two more work on the whole vector, one for attention and one for the experts: they are not drawn, because the file does not say where they sit.' : ''}`),
    s.scala_emb && tx(`<b>Fattori di scala fissi.</b> Gli embedding vengono moltiplicati per ${num(s.scala_emb, 0)}; ciò che attention ed esperti sommano al residuo viene moltiplicato per ${num(s.scala_res)}.`, `<b>Fixed scaling factors.</b> Embeddings are multiplied by ${num(s.scala_emb, 0)}; what attention and experts add to the residual is multiplied by ${num(s.scala_res)}.`),
    /^gemma/.test(s.arch) && tx(`<b>Embedding ingranditi.</b> Prima del primo blocco ogni embedding viene moltiplicato per √${num(s.d, 0)}.`, `<b>Scaled-up embeddings.</b> Before the first block every embedding is multiplied by √${num(s.d, 0)}.`),
    { rope: tx('<b>Posizione.</b> Entra nell\'attention ruotando Q e K (RoPE).', '<b>Position.</b> It enters the attention by rotating Q and K (RoPE).'), relativa: tx('<b>Posizione.</b> Un punteggio imparato per ogni distanza fra due token, al posto di RoPE.', '<b>Position.</b> A learned score for each distance between two tokens, instead of RoPE.'), sommata: tx('<b>Posizione.</b> Un vettore imparato per ogni posizione, sommato all\'embedding.', '<b>Position.</b> A learned vector for each position, added to the embedding.'), nessuna: tx('<b>Posizione.</b> L\'attention completa non riceve la posizione dei token (NoPE).', '<b>Position.</b> Full attention does not receive token positions (NoPE).') }[s.posizione],
    s.finestra && !tipiDi(s, 'mix').includes('finestra') && tx(`<b>Finestra.</b> La configurazione cita una finestra di ${num(s.finestra, 0)} token, senza dire in quali layer.`, `<b>Window.</b> The configuration mentions a window of ${num(s.finestra, 0)} tokens, without saying in which layers.`),
    s.ignoti.length && tx(`<b>Pezzi non riconosciuti.</b> Il file contiene parti che LLM Anatomy non sa descrivere: ${s.ignoti.slice(0, 6).map(x => `<code>${esc(x)}</code>`).join(' ')}${s.ignoti.length > 6 ? ` e altre ${s.ignoti.length - 6}` : ''}.`, `<b>Unrecognized parts.</b> The file contains parts that LLM Anatomy cannot describe: ${s.ignoti.slice(0, 6).map(x => `<code>${esc(x)}</code>`).join(' ')}${s.ignoti.length > 6 ? ` and ${s.ignoti.length - 6} more` : ''}.`)].filter(Boolean);
}
const fonte = () => `<details><summary>${tx(`Da dove vengono queste informazioni</summary><p>Dai file che Ollama ha scaricato in <code>~/.ollama/models</code>. Dai <b>nomi e dalle forme dei tensori</b> si ricavano tipo di ogni layer, dimensioni e parametri; dalla <b>configurazione del modello</b> (config.json, o i metadati del GGUF) il numero di head, gli esperti attivi, la finestra, le ripetizioni. Fa eccezione Gemma 3: il file non dice quali layer usano la finestra, quindi si applica la regola nota della famiglia (uno completo ogni sei).</p><p>Le spiegazioni a parole descrivono la tecnica che quei nomi indicano: i dettagli possono variare da un modello all'altro. Quello che LLM Anatomy non riconosce viene segnalato.</p>`, `Where this information comes from</summary><p>From the files Ollama downloaded into <code>~/.ollama/models</code>. The <b>names and shapes of the tensors</b> give the type of each layer, the sizes and the parameters; the <b>model configuration</b> (config.json, or the GGUF metadata) gives the number of heads, the active experts, the window, the repetitions. Gemma 3 is an exception: the file does not say which layers use the window, so the family's known rule is applied (one full layer every six).</p><p>The explanations in words describe the technique those names point to: details can vary from one model to another. Whatever LLM Anatomy does not recognize is flagged.</p>`)}</details>`;

/* ---------- block diagram, bottom to top: each part is there only if the model has it ---------- */
S.blocco = 0; S.nodo = 'mix';
const fr = 'marker-end="url(#pu)"';
const punta = '<defs><marker id="pu" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L8 4L0 8z"/></marker></defs>';
const lin = (d, c = '') => `<path class="fl ${c}" d="${d}" ${c.includes('np') ? '' : fr}/>`;
const scat = (x, y, w, h, t, sub, c, extra = '') => `<g class="nodo p-${c}" ${extra}><rect x="${x - w / 2}" y="${y - h}" width="${w}" height="${h}" rx="5"/><text x="${x}" y="${y - h / 2 + (sub ? -2 : 4)}" class="t">${t}</text>${sub ? `<text x="${x}" y="${y - h / 2 + 12}" class="s">${sub}</text>` : ''}</g>`;
const tela = (w, h, corpo, nome) => `<svg class="schema" viewBox="0 ${-h} ${w} ${h}" style="width:${w}px" role="group" aria-label="${nome}">${punta}${corpo}</svg>`;

// embedding models do not choose a token: they give one vector for the whole text
const vettoriale = s => s.pooling > 0 || embedding();
const POOL = { 1: [tx('Media dei token', 'Mean of the tokens'), tx('fa la media dei vettori di tutti i token', 'averages the vectors of all the tokens')], 2: [tx('Primo token', 'First token'), tx('tiene solo il vettore del primo token', 'keeps only the vector of the first token')], 3: [tx('Ultimo token', 'Last token'), tx('tiene solo il vettore dell\'ultimo token, l\'unico che ha potuto guardare tutto il testo', 'keeps only the vector of the last token, the only one that could look at the whole text')] };
const pool = s => POOL[s.pooling] || [tx('Riduzione a un vettore', 'Reduction to one vector'), tx('riduce i vettori dei token a uno solo; il file non dice come', 'reduces the token vectors to a single one; the file does not say how')];
function torre(s, b) { // the whole model, with the chosen block in the middle
  const W = 440, cx = 240, xr = 92, o = []; let y = -8;
  const su = (h = 18) => { o.push(lin(`M${cx} ${y}V${y - h}`)); y -= h; };
  const box = (id, t, sub, c, h = sub ? 40 : 28, w = 200) => { o.push(scat(cx, y, w, h, t, sub, c, `data-nodo="${id}" tabindex="0" role="button" aria-label="${t}" ${S.nodo === id ? 'data-sel' : ''}`)); y -= h; };
  const f = s.flussi || 1, N = s.norma;
  const sotto = (id, t, sub, c, prima, dopo, somma) => { // a branch: copy from the residual, work, add
    const y0 = y - 6; o.push(lin(`M${cx} ${y}V${y0}`, 'np')); y = y0;
    su(14);
    if (s.residuo_attention && !(id === 'mix' && b === s.blocchi[0])) { box('resat', tx('Attention sui residui', 'Attention over residuals'), tx('sceglie fra le uscite precedenti', 'chooses among earlier outputs'), 'res'); su(14); }
    if (prima) { const tre = id === 'mix' && b.norme_qkv; box('norm', N, tre ? tx('una per Q, una per K, una per V', 'one each for Q, K and V') : '', 'norm', tre ? 40 : 24); su(14); }
    box(id, t, sub, c, 46); su(14); if (dopo) { box('norm', N, '', 'norm', 24); su(14); }
    const yp = y - 11;
    for (let k = 0; k < f; k++) o.push(lin(`M${cx} ${y0 - k * 3}H${xr - k * 5}V${yp + (k - (f - 1) / 2) * 3}H${cx - 12}`, `res ${k ? 'np' : ''}`));
    o.push(`<g class="nodo piu" data-nodo="res" tabindex="0" role="button" ${tx(`aria-label="Somma al residuo"`, `aria-label="Add to the residual"`)} ${S.nodo === 'res' ? 'data-sel' : ''}><circle cx="${cx}" cy="${yp}" r="11"/><path d="M${cx - 6} ${yp}h12M${cx} ${yp - 6}v12"/></g>`);
    y = yp - 11;
    if (somma) { su(14); box('norm', N, '', 'norm', 24); }
  };
  o.push(`<text x="${cx}" y="${y}" class="s">${tx(`il tuo testo</text>`, `your text</text>`)}`); y -= 16; su(14);
  box('token', tx('Tokenizzatore', 'Tokenizer'), tx(`vocabolario di ${num(s.V, 0)} voci`, `vocabulary of ${num(s.V, 0)} entries`), 'tok'); const yRit = y + 20; su();
  box('emb', 'Embedding', tx(`un vettore di ${num(s.d, 0)} numeri per token`, `a vector of ${num(s.d, 0)} numbers per token`), 'tok'); if (s.norma_emb) { su(14); box('normi', tx(`${N} iniziale`, `Initial ${N}`), '', 'norm', 24); } su(30);
  const fondo = y + 12; let mix = TIPI[b.mix] || IGNOTO, ffn = TIPI[b.ffn];
  if (b.memoria) sotto('mem', tx('Memoria di n-grammi', 'N-gram memory'), tx('posizione nel blocco dedotta', 'position in the block inferred'), 'q', false, false);
  sotto('mix', mix[1], { piena: s.H && tx(`${s.H} head`, `${s.H} heads`), finestra: s.finestra && tx(`ultimi ${num(s.finestra, 0)} token`, `last ${num(s.finestra, 0)} tokens`), lineare: tx('riassunto di dimensione fissa', 'fixed-size summary'), ssm: tx('stato di dimensione fissa', 'fixed-size state') }[b.mix] || '', mix[2], b.norme.prima_mix, b.norme.dopo_mix, b.norme.somma_mix);
  if (ffn) sotto('ffn', ffn[1], b.ffn === 'esperti' ? s.esperti && tx(`${s.esperti.attivi ?? '?'} attivi su ${s.esperti.n}`, `${s.esperti.attivi ?? '?'} of ${s.esperti.n} active`) : s.d_ff ? tx(`${num(s.d_ff, 0)} neuroni`, `${num(s.d_ff, 0)} neurons`) : '', ffn[2], b.norme.prima_ffn, b.norme.dopo_ffn, b.norme.somma_ffn);
  const cima = y - 8, uguali = s.blocchi.filter(x => x.mix === b.mix && x.ffn === b.ffn && x.memoria === b.memoria).length;
  o.unshift(`<rect class="cornice" x="62" y="${cima}" width="${W - 62 - 62}" height="${fondo - cima}" rx="12"/>`);
  o.push(`<text x="30" y="${(cima + fondo) / 2}" class="nx">×${uguali}</text><text x="30" y="${(cima + fondo) / 2 + 16}" ${tx(`class="s">su ${s.blocchi.length}<`, `class="s">of ${s.blocchi.length}<`)}/text>`);
  const g = s.giro; if (g && b.strati[0] >= g.da && b.strati[0] <= g.a) o.push(lin(`M${cx + 60} ${cima - 6}H${W - 48}V${fondo + 8}H${cx + 8}`, 'giri'), [tx('layer', 'layers'), `${g.da}-${g.a}:`, tx(`${g.volte} giri`, `${g.volte} loops`)].map((t, i) => `<text x="${W - 66}" y="${(cima + fondo) / 2 + i * 13 - 13}" class="s" style="text-anchor:end">${t}</text>`).join(''));
  su(28);
  const unione = () => { if (f > 1) { box('unione', tx(`Unisce i ${f} flussi`, `Merges the ${f} streams`), '', 'res', 24); su(); } };
  if (!s.norma_su_flussi) unione();
  if (s.norma_finale) { box('normf', tx(`${N} finale`, `Final ${N}`), '', 'norm', 24); su(); }
  if (s.norma_su_flussi) unione();
  if (vettoriale(s)) {
    box('pool', pool(s)[0], tx('da un vettore per token a uno solo', 'from one vector per token to just one'), 'usc'); su(); box('unita', tx('Lunghezza 1', 'Length 1'), tx('fuori dalla rete', 'outside the network'), 'norm'); su(); box('vett', tx('Vettore del testo', 'Text vector'), tx(`${num(s.d, 0)} numeri`, `${num(s.d, 0)} numbers`), 'usc');
    return tela(W, -y + 8, o.join(''), tx(`Schema di ${esc(S.modello)}, layer ${b.strati[0]}`, `Diagram of ${esc(S.modello)}, layer ${b.strati[0]}`));
  }
  if (decisione()) {
    box('uscita', tx('Lineare', 'Linear'), tx(`${num(s.d, 0)} → ${num(s.V, 0)} logit`, `${num(s.d, 0)} → ${num(s.V, 0)} logits`), 'usc'); su(); box('opz', tx('Solo le opzioni', 'Only the options'), tx('passaggio dedotto', 'inferred step'), 'norm'); su(); box('softo', 'Softmax', tx('una probabilità per opzione', 'one probability per option'), 'usc'); su(); box('risp', tx('Risposta', 'Answer'), tx('fuori dalla rete', 'outside the network'), 'tok');
    return tela(W, -y + 8, o.join(''), tx(`Schema di ${esc(S.modello)}, layer ${b.strati[0]}`, `Diagram of ${esc(S.modello)}, layer ${b.strati[0]}`));
  }
  box('uscita', tx('Lineare', 'Linear'), tx(`${num(s.d, 0)} → ${num(s.V, 0)} logit`, `${num(s.d, 0)} → ${num(s.V, 0)} logits`), 'usc'); su(); box('soft', 'Softmax', tx('una probabilità per token', 'one probability per token'), 'usc'); su(); box('scelta', tx('Campionamento', 'Sampling'), tx('fuori dalla rete', 'outside the network'), 'tok');
  o.push(lin(`M${cx + 100} ${y + 20}H${W - 14}V${yRit}H${cx + 104}`, 'rit'), `<text x="${W - 22}" y="${cima - 60}" class="s" style="text-anchor:end">${tx(`il token nuovo</text>`, `the new token</text>`)}<text x="${W - 22}" y="${cima - 47}" class="s" style="text-anchor:end">${tx(`rientra</text>`, `goes back in</text>`)}`);
  return tela(W, -y + 8, o.join(''), tx(`Schema di ${esc(S.modello)}, layer ${b.strati[0]}`, `Diagram of ${esc(S.modello)}, layer ${b.strati[0]}`));
}

function dentroMix(s, b) { // Q, K, V and how they meet
  const W = 480, q = 90, k = 230, v = 385, o = []; let y = -8;
  const colonna = (x, y0, l) => l.filter(Boolean).reduce((yy, [t, sub, c]) => { o.push(lin(`M${x} ${yy}V${yy - 14}`)); o.push(scat(x, yy - 14, 118, sub ? 38 : 26, t, sub, c)); return yy - 14 - (sub ? 38 : 26); }, y0);
  const sopra = (x, l) => { y = colonna(x, y, l); };
  if (!['piena', 'finestra', 'lineare', 'ssm'].includes(b.mix)) return '';
  const pre = b.norme.prima_mix ? tx('dal residuo, normalizzato', 'from the residual, normalized') : tx('dal residuo', 'from the residual');
  if (b.mix === 'ssm') {
    o.push(`<text x="${k}" y="${y}" class="s">${pre}</text>`); y -= 16;
    sopra(k, [[tx('Proiezione', 'Projection'), '', 'norm'], b.conv && [tx('Convoluzione', 'Convolution'), tx('mescola i token vicini', 'mixes neighboring tokens'), 'norm'], [tx('Stato', 'State'), tx('dimentica e aggiorna', 'forgets and updates'), 'lin'], [tx('Proiezione d\'uscita', 'Output projection'), '', 'att']]);
    return tela(W, -y + 14, o.join(''), tx('Interno del layer state space', 'Inside the state space layer')) + tx('<p class="nota">Ordine dei passaggi dedotto: dal file si sa quali pezzi ci sono, non in che punto lavorano.</p>', '<p class="nota">Order of the steps inferred: the file tells which parts there are, not where they act.</p>');
  }
  const completa = b.mix !== 'lineare', scelta = b.indice && s.scelti;
  o.push(`<text x="${k}" y="${y}" class="s">${b.norme_qkv ? tx('dal residuo', 'from the residual') : pre}</text>`); y -= 16; o.push(lin(`M${k} ${y}V${y - 10}`, 'np')); y -= 10; o.push(lin(`M${q} ${y}H${v}`, 'np'));
  const y0 = y; let ykv = y0;
  if (scelta) { // the index has its own weights and works first: K and V are needed only for the chosen tokens
    ykv = y0 - 54; o.push(lin(`M${(k + v) / 2} ${y0}V${y0 - 14}`), scat((k + v) / 2, y0 - 14, 273, 40, tx('Indice', 'Index'), tx(`sceglie i ${num(s.scelti, 0)} token più promettenti`, `picks the ${num(s.scelti, 0)} most promising tokens`), 'norm'));
  }
  const cv = c => b.conv_su.includes(c) && [tx('Convoluzione', 'Convolution'), tx('token vicini', 'neighboring tokens'), 'norm'], ni = b.norme_qkv && ['Norm', tx('una per ciascuno', 'one for each'), 'norm'];
  const poi = [b.qk_norm && ['Norm', '', 'norm'], b.limite_qk && [tx('Limite', 'Limit'), tx('lunghezza massima', 'maximum length'), 'norm'], completa && s.posizione === 'rope' && ['RoPE', tx('posizione', 'position'), 'norm']];
  const yq = colonna(q, y0, [ni, ['W_Q', tx('che cosa cerco', 'what I look for'), 'q'], cv('q'), ...poi]);
  const yk = colonna(k, ykv, [ni, ['W_K', tx('che cosa offro', 'what I offer'), 'k'], cv('k'), ...poi]);
  const yv = colonna(v, ykv, [ni, ['W_V', tx('che cosa consegno', 'what I deliver'), 'v'], cv('v')]);
  y = Math.min(yq, yk);
  const largo = (x, w, t, sub, c) => { const h = sub ? 40 : 28; o.push(scat(x, y, w, h, t, sub, c)); y -= h; }, su = x => { o.push(lin(`M${x} ${y}V${y - 14}`)); y -= 14; };
  const xm = (q + k) / 2;
  if (completa) {
    o.push(lin(`M${q} ${yq}V${y - 14}`), lin(`M${k} ${yk}V${y - 14}`)); y -= 14;
    largo(xm, 258, 'Q · K', scelta ? tx('solo con i token scelti', 'only with the chosen tokens') : tx('ogni token confrontato con gli altri', 'each token compared with the others'), 'att'); su(xm);
    if (s.posizione === 'relativa') { largo(xm, 258, tx('+ punteggio della distanza', '+ distance score'), '', 'norm'); su(xm); }
    largo(xm, 258, tx('Scala', 'Scale'), s.scala ? tx(`diviso ${num(1 / s.scala, 0)}`, `divided by ${num(1 / s.scala, 0)}`) : S.raggi && s.hd ? tx(`diviso √${s.hd}`, `divided by √${s.hd}`) : '', 'norm'); su(xm);
    if (s.causale) { largo(xm, 258, tx('Maschera', 'Mask'), b.mix === 'finestra' ? tx(`niente futuro, solo gli ultimi ${num(s.finestra, 0)}`, `no future, only the last ${num(s.finestra, 0)}`) : tx('niente futuro', 'no future'), 'norm'); su(xm); }
    largo(xm, 258, 'Softmax', tx('i punteggi diventano pesi: somma 100%', 'scores become weights: they sum to 100%'), 'att');
    o.push(lin(`M${xm} ${y}V${y - 14}`), lin(`M${v} ${yv}V${y - 14}`)); y -= 14;
    largo((q + v) / 2, 414, tx('Pesi · V', 'Weights · V'), tx('media dei V, secondo i pesi', 'average of the Vs, by weight'), 'att');
  } else {
    o.push(lin(`M${q} ${yq}V${y - 26}`), lin(`M${k} ${yk}V${y - 26}`), lin(`M${v} ${yv}V${y - 26}`)); y -= 26;
    const ys = y; largo((q + v) / 2, 414, tx('Riassunto', 'Summary'), tx('K e V lo aggiornano, Q lo legge', 'K and V update it, Q reads it'), 'lin');
    o.push(lin(`M${v + 40} ${ys - 40}V${ys - 56}H${v + 78}V${ys - 20}H${v + 62}`, 'giri'), `<text x="${v + 34}" y="${ys - 48}" class="s" style="text-anchor:end">${tx(`passa al token dopo`, `goes to the next token`)}</text>`); y -= 8; o.push(lin(`M${k} ${y + 8}V${y}`, 'np'));
  }
  const xc = k; su(xc);
  const head = completa ? s.H : s.lineare?.Hv || s.lineare?.H;
  if (b.norma_uscita) { largo(xc, 230, 'Norm', '', 'norm'); su(xc); }
  if (head) { largo(xc, 230, tx(`Unisce le ${head} head`, `Merges the ${head} heads`), '', 'norm'); su(xc); }
  if (b.cancello) { largo(xc, 230, tx('Cancello', 'Gate'), tx('quanta parte far passare', 'how much to let through'), 'norm'); su(xc); }
  largo(xc, 230, 'W_O', tx(`torna a ${num(s.d, 0)} numeri`, `back to ${num(s.d, 0)} numbers`), 'att'); su(xc); o.push(`<text x="${xc}" y="${y - 5}" ${tx(`class="s">al residuo</text>`, `class="s">to the residual</text>`)}`);
  const dedotti = [b.cancello && tx('il cancello', 'the gate'), b.conv_su.length && tx('le convoluzioni', 'the convolutions'), b.limite_qk && tx('il limite di lunghezza', 'the length limit'), b.norma_uscita && tx('la norm d\'uscita', 'the output norm')].filter(Boolean).join(', ');
  return tela(W, -y + 18, o.join(''), tx(`Interno: ${TIPI[b.mix][1]}`, `Inside: ${TIPI[b.mix][1]}`)) + (dedotti ? `<p class="nota">${tx(`Posizione dedotta per ${dedotti}: il file dice quali pezzi ci sono, non in che punto lavorano.`, `Position inferred for ${dedotti}: the file tells which parts there are, not where they act.`)}</p>` : '');
}
function dentroFfn(s, b) {
  const W = 480, cx = 230, o = []; let y = -8;
  const largo = (x, w, t, sub, c) => { const h = sub ? 40 : 28; o.push(scat(x, y, w, h, t, sub, c)); y -= h; }, su = (x = cx) => { o.push(lin(`M${x} ${y}V${y - 14}`)); y -= 14; };
  const E = b.ffn === 'esperti' && s.esperti, dff = E ? E.d_ff : s.d_ff, dentro = E && E.latente || s.d;
  const att = { silu: 'SiLU', gelu: 'GELU', gelu_pytorch_tanh: 'GELU', relu: 'ReLU', squared_relu: tx('ReLU al quadrato', 'squared ReLU') }[s.attivazione] || (S.raggi && S.dati?.scheda?.attivazione) || tx('Attivazione', 'Activation');
  o.push(`<text x="${cx}" y="${y}" class="s">${b.norme.prima_ffn ? tx('dal residuo, normalizzato', 'from the residual, normalized') : tx('dal residuo', 'from the residual')}</text>`); y -= 16;
  if (E) {
    su(); largo(cx, 290, 'Router', tx(`sceglie ${E.attivi ?? 'alcuni'} esperti su ${E.n}`, `picks ${E.attivi ?? 'some'} of ${E.n} experts`), 'esp'); su();
    if (E.latente) { largo(cx, 290, tx('Riduzione', 'Reduction'), tx(`${num(s.d, 0)} → ${num(E.latente, 0)} numeri`, `${num(s.d, 0)} → ${num(E.latente, 0)} numbers`), 'norm'); su(); }
    const y1 = y, nomi = ['1', '2', '3', '4', '…', E.n]; o.push(lin(`M50 ${y}H410`, 'np'));
    nomi.forEach((n, i) => { const x = 50 + i * 72, acceso = i === 1 || i === 3; o.push(lin(`M${x} ${y1}V${y1 - 14}`, acceso ? '' : 'spento np'), `<g class="${acceso ? '' : tx('spento', 'off')}">${scat(x, y1 - 14, 58, 30, n, '', 'esp')}</g>`, lin(`M${x} ${y1 - 44}V${y1 - 58}`, acceso ? 'np' : 'spento np')); });
    y = y1 - 58; o.push(lin(`M50 ${y}H410`, 'np')); su(); largo(cx, 290, tx('Somma pesata', 'Weighted sum'), tx('dei soli esperti accesi', 'of the active experts only'), 'esp');
    if (b.norma_esperti) { su(); largo(cx, 290, 'Norm', '', 'norm'); }
    if (E.latente) { su(); largo(cx, 290, tx('Espansione', 'Expansion'), tx(`${num(E.latente, 0)} → ${num(s.d, 0)} numeri`, `${num(E.latente, 0)} → ${num(s.d, 0)} numbers`), 'norm'); }
    if (E.comune) { su(); largo(cx, 290, tx('+ esperto comune', '+ shared expert'), tx('acceso per ogni token', 'on for every token'), 'esp'); }
    su(); o.push(`<text x="${cx}" y="${y - 5}" ${tx(`class="s">al residuo</text>`, `class="s">to the residual</text>`)}`);
    const alto = tela(W, -y + 16, o.join(''), tx('Interno degli esperti', 'Inside the experts')); o.length = 0; y = -8;
    return alto + `<p class="nota">${tx(`Gli esperti accesi nel disegno sono un esempio. ${esperti() ? '<button class="link" data-vai="router">Guarda quelli scelti davvero per la tua frase</button>' : 'Per vedere le scelte vere servono i calcoli interni: prova <code>granite3.1-moe:1b</code>, scheda Router.'}`, `The active experts in the drawing are an example. ${esperti() ? '<button class="link" data-vai="router">See the ones really chosen for your sentence</button>' : 'Seeing the real choices requires the internal computations: try <code>granite3.1-moe:1b</code>, Router tab.'}`)}</p>` + (b.scorciatoia ? tx('<p class="nota">Gli esperti hanno anche un secondo ingresso (nel file: shortcut_moe). Non è disegnato: il file non dice da dove legge.</p>', '<p class="nota">The experts also have a second input (in the file: shortcut_moe). It is not drawn: the file does not say where it reads from.</p>') : '') + tx('<p><b>Dentro ogni esperto: una piccola MLP</b></p>', '<p><b>Inside each expert: a small MLP</b></p>') + rete(false);
  }
  return rete(true);
  function rete(intera) {
    if (!intera) { o.push(`<text x="${cx}" y="${y}" ${tx(`class="s">all'esperto</text>`, `class="s">to the expert</text>`)}`); y -= 16; }
    const piu = `${num(dentro, 0)}${dff ? ` → ${num(dff, 0)}` : ''}`, c = intera ? 'mlp' : 'esp';
    if (b.rete_gate) {
      o.push(lin(`M${cx} ${y}V${y - 10}`, 'np'), lin(`M130 ${y - 10}H330`, 'np')); y -= 10; const y0 = y;
      o.push(lin(`M130 ${y0}V${y0 - 14}`), scat(130, y0 - 14, 150, 40, 'W_gate', piu, c), lin(`M130 ${y0 - 54}V${y0 - 68}`), scat(130, y0 - 68, 150, 28, att, '', 'norm'), lin(`M130 ${y0 - 96}V${y0 - 110}`), lin(`M330 ${y0}V${y0 - 14}`), scat(330, y0 - 14, 150, 40, 'W_up', piu, c), lin(`M330 ${y0 - 54}V${y0 - 110}`));
      y = y0 - 110; largo(cx, 350, '×', tx('un ramo decide quanto dell\'altro far passare', 'one branch decides how much of the other to let through'), 'norm');
    } else { su(); largo(cx, 230, 'W_up', piu, c); su(); largo(cx, 230, att, '', 'norm'); }
    su(); largo(cx, 230, 'W_down', `${dff ? num(dff, 0) + ' → ' : ''}${num(dentro, 0)}`, c); su(); o.push(`<text x="${cx}" y="${y - 5}" class="s">${intera ? tx('al residuo', 'to the residual') : tx('alla somma pesata', 'to the weighted sum')}</text>`);
    return tela(W, -y + 18, o.join(''), tx('Interno della MLP', 'Inside the MLP'));
  }
}
function tensoriDi(b, parti) { // the proof: the weights that are really in the file
  const t = b.tensori.filter(x => parti.includes(x[0])); if (!t.length) return '';
  return `<details><summary>${tx(`I pesi veri di questo pezzo, nel layer ${b.strati[0]}`, `The real weights of this part, in layer ${b.strati[0]}`)}</summary><div class="scx"><table><thead><tr><th>${tx(`Nome nel file`, `Name in the file`)}</th>${tx(`<th>Forma</th>`, `<th>Shape</th>`)}</tr></thead><tbody>${t.map(([, n, f, c]) => `<tr><td class="mono">${esc(n)}${c > 1 ? ` (${c})` : ''}</td><td class="n">${f.map(x => num(x, 0)).join(' × ') || '1'}</td></tr>`).join('')}</tbody></table></div></details>`;
}
function pannello(s, b) { // the part chosen in the diagram
  const d = S.dati, T = d.ids?.length, apri = (k, t) => `<button class="link" data-vai="${k}">${t}</button>`, f = d.logit.length ? filtra(d.logit, SPENTO, []) : null, l = b.strati[0];
  const conta = k => { const c = document.createElement('div'); c.innerHTML = cartaTipo(s, k); return c.querySelector('p').innerHTML; };
  const n = { token: [tx('Tokenizzatore', 'Tokenizer'), `${tx(`<p>Spezza il testo in pezzi presi da un vocabolario fisso di ${num(s.V, 0)} voci. Il modello non vede lettere, solo i numeri dei pezzi.</p>`, `<p>Splits the text into pieces taken from a fixed vocabulary of ${num(s.V, 0)} entries. The model does not see letters, only the numbers of the pieces.</p>`)}${T ? `<p>${tx(`Gli ultimi della tua frase: `, `The last ones in your sentence: `)}${d.ids.slice(-5).map(i => `<code>${esc(vedi(nome(i)))}</code> <span class="mono tenue">#${i}</span>`).join(' ')}</p>` : ''}`],
    emb: ['Embedding', `<p>${tx(`Ogni numero sceglie una riga di una tabella da ${forma(s.V, s.d)}. Quella riga è il vettore del token: dice quale token è, ma non sa nulla di quelli vicini.`, `Each number selects a row of a ${forma(s.V, s.d)} table. That row is the token's vector: it says which token it is, but knows nothing about its neighbors.`)}</p>${T ? `<p>${tx(`La tua frase diventa una matrice ${forma(T, s.d)}.`, `Your sentence becomes a ${forma(T, s.d)} matrix.`)}</p>` : ''}`],
    norm: [s.norma, `<p>${tx(`Riporta ogni vettore a una scala standard, così i conti restano stabili anche dopo decine di blocchi.`, `Brings every vector back to a standard scale, so the computation stays stable even after dozens of blocks.`)}</p><p>${tx(`In questo blocco si trova: `, `In this block it is found: `)}${[['prima_mix', tx('prima dell\'attention', 'before the attention')], ['dopo_mix', tx('dopo l\'attention', 'after the attention')], ['prima_ffn', tx('prima della parte che elabora', 'before the part that processes')], ['dopo_ffn', tx('dopo la parte che elabora', 'after the part that processes')], ['somma_mix', tx('dopo la prima somma al residuo', 'after the first addition to the residual')], ['somma_ffn', tx('dopo la seconda somma al residuo', 'after the second addition to the residual')]].filter(x => b.norme[x[0]]).map(x => x[1]).join(', ')}.</p>${tensoriDi(b, ['norm'])}`],
    res: [tx('Somma al residuo', 'Add to the residual'), `<p>${tx(`La linea a sinistra è il <b>residuo</b>: aggira ogni pezzo e porta avanti il vettore com'era. Il pezzo aggiunge la sua parte, senza sostituire niente. Senza questa scorciatoia sarebbe molto difficile addestrare reti così profonde.`, `The line on the left is the <b>residual</b>: it goes around each part and carries the vector forward as it was. The part adds its contribution without replacing anything. Without this shortcut, networks this deep would be very hard to train.`)}</p>${s.flussi ? `<p>${tx(`In questo modello le linee sono ${s.flussi}: i flussi scendono in parallelo e ogni pezzo impara da quali leggere e in quali scrivere.`, `This model has ${s.flussi} lines: the streams flow in parallel and each part learns which to read from and which to write to.`)}</p>` : ''}${s.residuo_attention ? tx('<p>Qui la somma non è l\'unica via: un\'attention sceglie quali uscite dei blocchi precedenti riprendere.</p>', '<p>Here the sum is not the only path: attention chooses which outputs of the previous blocks to reuse.</p>') : ''}${tensoriDi(b, ['collegamenti'])}`],
    mem: [tx('Memoria di n-grammi', 'N-gram memory'), `<p>${tx(`Una grande tabella riconosce sequenze di token vicini e aggiunge un vettore già pronto: ${mil(s.parti.memoria || 0)} di parametri, consultati e non calcolati.`, `A large table recognizes sequences of neighboring tokens and adds a ready-made vector: ${mil(s.parti.memoria || 0)} parameters, looked up rather than computed.`)}</p>${tensoriDi(b, ['memoria'])}`],
    mix: [(TIPI[b.mix] || IGNOTO)[1], TIPI[b.mix] ? `<p>${conta(b.mix)}</p>${dentroMix(s, b)}${S.raggi ? `<p><button class="link" data-strato="${l}" data-scheda="attention">${tx(`Vedi Q, K e V calcolati sulla tua frase, layer ${l}`, `See Q, K and V computed on your sentence, layer ${l}`)}</button></p>` : ''}${tensoriDi(b, ['attention', 'lineare', 'ssm'])}` : `<p>${tx(`Questo tipo di layer non è fra quelli che LLM Anatomy riconosce.`, `This type of layer is not among those LLM Anatomy recognizes.`)}</p>${tensoriDi(b, ['altro'])}`],
    ffn: [(TIPI[b.ffn] || IGNOTO)[1], b.ffn ? `<p>${conta(b.ffn)}</p>${dentroFfn(s, b)}${S.raggi ? `<p><button class="link" data-strato="${l}">${tx(`Vedi i valori calcolati sulla tua frase, layer ${l}`, `See the values computed on your sentence, layer ${l}`)}</button></p>` : ''}${tensoriDi(b, ['mlp', 'esperti'])}` : ''],
    unione: [tx(`Unisce i ${s.flussi} flussi`, `Merges the ${s.flussi} streams`), `<p>${tx(`Dopo l'ultimo blocco i ${s.flussi} flussi paralleli del residuo diventano di nuovo un solo vettore per token, con proporzioni imparate in addestramento.`, `After the last block the ${s.flussi} parallel residual streams become a single vector per token again, in proportions learned during training.`)}</p>`],
    resat: [tx('Attention sui residui', 'Attention over residuals'), tx('<p>Di solito un pezzo riceve la somma di tutto quello che è stato scritto prima. Qui invece un\'attention sceglie quali uscite dei blocchi precedenti riprendere, e in che misura.</p>', '<p>Usually a part receives the sum of everything written before. Here instead attention chooses which outputs of the previous blocks to reuse, and how much of each.</p>') + (b.norme_qkv ? tx('<p>In questo layer la scelta è fatta tre volte: Q, K e V leggono ognuno una miscela propria.</p>', '<p>In this layer the choice is made three times: Q, K and V each read a mixture of their own.</p>') : '') + tx('<p class="nota">Dedotto dai nomi e dalle forme dei pesi: la posizione esatta non è scritta nel file.</p>', '<p class="nota">Inferred from the names and shapes of the weights: the exact position is not written in the file.</p>')],
    normi: [tx(`${s.norma} iniziale`, `Initial ${s.norma}`), tx('<p>Riporta gli embedding a una scala standard prima del primo blocco.</p>', '<p>Brings the embeddings to a standard scale before the first block.</p>')],
    normf: [tx(`${s.norma} finale`, `Final ${s.norma}`), tx('<p>L\'ultima normalizzazione, dopo tutti i blocchi. ', '<p>The last normalization, after all the blocks. ') + (vettoriale(s) ? '' : tx('Da qui in poi conta solo il vettore dell\'ultimo token.', 'From here on only the vector of the last token matters.')) + '</p>'],
    opz: [tx('Solo le opzioni', 'Only the options'), `<p>${tx(`Invece di considerare tutte le ${num(s.V, 0)} voci del vocabolario, tiene soltanto i punteggi delle opzioni che hai dato.</p><p class="nota">Dedotto: nel file non ci sono pesi dedicati alla decisione, quindi la risposta passa per la normale uscita sul vocabolario. Come Ollama ne ricavi le probabilità non è scritto nel file.`, `Instead of considering all ${num(s.V, 0)} vocabulary entries, it keeps only the scores of the options you gave.</p><p class="nota">Inferred: the file has no weights dedicated to the decision, so the answer goes through the normal vocabulary output. How Ollama derives the probabilities from it is not written in the file.`)}</p>`],
    softo: ['Softmax', tx('<p>Trasforma i punteggi delle opzioni in probabilità che sommano a 100%.</p>', '<p>Turns the option scores into probabilities that sum to 100%.</p>')],
    risp: [tx('Risposta', 'Answer'), tx('<p>La probabilità di ogni opzione. Non c\'è un token che rientra dal basso: basta una lettura del testo, per questo è veloce.</p>', '<p>The probability of each option. No token goes back in from the bottom: one reading of the text is enough, which is why it is fast.</p>')],
    pool: [pool(s)[0], `<p>${tx(`Dopo l'ultimo blocco c'è un vettore per ogni token. Questo passo ${pool(s)[1]}.</p><p>Qui un modello che scrive confronterebbe il vettore con tutto il vocabolario per scegliere il prossimo token. Questo modello si ferma prima.`, `After the last block there is one vector per token. This step ${pool(s)[1]}.</p><p>Here a model that writes would compare the vector with the whole vocabulary to choose the next token. This model stops earlier.`)}</p>`],
    unita: [tx('Lunghezza 1', 'Length 1'), tx('<p>Ollama divide il vettore per la sua lunghezza. Così, per confrontare due testi, conta solo la direzione dei loro vettori.</p>', '<p>Ollama divides the vector by its length. This way, when comparing two texts, only the direction of their vectors counts.</p>')],
    vett: [tx('Vettore del testo', 'Text vector'), `<p>${tx(`${num(s.d, 0)} numeri che riassumono il significato del testo. Testi simili danno vettori vicini: serve per cercare documenti, raggrupparli o trovare quelli che si somigliano.`, `${num(s.d, 0)} numbers that summarize the meaning of the text. Similar texts give nearby vectors: useful to search documents, group them or find the ones that resemble each other.`)}</p>`],
    uscita: [tx('Lineare', 'Linear'), `<p>${tx(`Confronta il vettore finale con una riga per ogni token del vocabolario: ne escono ${num(s.V, 0)} punteggi, i <b>logit</b>. ${s.legato ? 'Usa la stessa tabella degli embedding.' : 'Usa una tabella sua, diversa da quella degli embedding.'}`, `Compares the final vector with one row for each vocabulary token: the result is ${num(s.V, 0)} scores, the <b>logits</b>. ${s.legato ? 'It uses the same table as the embeddings.' : 'It uses a table of its own, different from the embedding one.'}`)}</p>`],
    soft: ['Softmax', `<p>${tx(`Trasforma i punteggi in probabilità che sommano a 100%.`, `Turns the scores into probabilities that sum to 100%.`)}</p>${f ? `<p>${tx(`Sulla tua frase, in testa:`, `On your sentence, at the top:`)}</p>${[0, 1, 2, 3, 4].filter(j => j < f.ord.length).map(j => { const p = S.raggi ? f.p[j] : Math.exp(d.logit[f.ord[j]]); return `<div class="alt p-usc"><code>${esc(vedi(nomeQui(f.ord[j])))}</code><div class="barra"><i style="width:${p * 100}%"></i></div><span class="mono">${pct(p)}</span></div>`; }).join('')}` : ''}<p>${apri('prossimo', tx('Vedi la classifica', 'See the ranking'))}</p>`],
    scelta: [tx('Campionamento', 'Sampling'), `<p>${tx(`Non fa parte della rete: estrae un token secondo le probabilità. Il token si aggiunge al testo e il giro ricomincia dal basso. Una risposta lunga è questo ciclo ripetuto centinaia di volte.`, `It is not part of the network: it draws a token according to the probabilities. The token is added to the text and the loop starts again from the bottom. A long answer is this loop repeated hundreds of times.`)}</p><p><button class="link" id="uno-mappa">${tx(`Estrai un token e rifai il giro`, `Draw a token and go around again`)}</button> · ${apri('sampling', tx('Come si sceglie', 'How the choice is made'))}</p>`] };
  const [t, x] = n[S.nodo] || n.mix; return `<h3>${t}</h3>${x}`;
}
function disegnaSchema(s) {
  S.blocco = Math.min(S.blocco, s.blocchi.length - 1); const b = s.blocchi[S.blocco];
  $('#titolo-b').textContent = `${tx(`Layer ${b.strati.join(' e ')}: `, `Layer ${b.strati.join(' and ')}: `)}${(TIPI[b.mix] || IGNOTO)[1]}${b.ffn ? ' + ' + TIPI[b.ffn][1] : ''}`;
  $('#torre').innerHTML = torre(s, b);
  if (!$(`#torre [data-nodo="${S.nodo}"]`)) { S.nodo = 'mix'; $('#torre').innerHTML = torre(s, b); } // part missing in this block or model
  $('#pannello').innerHTML = pannello(s, b);
  document.querySelectorAll('[data-blocco]').forEach(e => e.setAttribute('aria-pressed', +e.dataset.blocco === S.blocco));
}
function confronto2017(s) { // what has changed since the figure in "Attention Is All You Need"
  const mix = tipiDi(s, 'mix'), n = s.blocchi, prima = n.every(b => b.norme.prima_mix), dopo = n.some(b => b.norme.dopo_mix);
  const r = [[tx('Struttura', 'Structure'), tx('Encoder e decoder, per tradurre', 'Encoder and decoder, for translation'), decisione() ? tx('Solo decoder: sceglie fra opzioni date', 'Decoder only: chooses among given options') : !s.causale ? tx('Solo encoder: legge in entrambe le direzioni e dà un vettore', 'Encoder only: reads in both directions and gives a vector') : vettoriale(s) ? tx('Solo decoder, senza l\'uscita: dà un vettore, non un testo', 'Decoder only, without the output: gives a vector, not a text') : tx('Solo decoder: continua un testo', 'Decoder only: continues a text')], [tx('Blocchi', 'Blocks'), tx('6 + 6, tutti uguali fra loro', '6 + 6, all alike'), `${n.length}${new Set(n.map(b => b.mix + b.ffn)).size > 1 ? tx(`, di ${new Set(n.map(b => b.mix + b.ffn)).size} tipi diversi`, `, of ${new Set(n.map(b => b.mix + b.ffn)).size} different types`) : tx(', tutti uguali', ', all alike')}${s.giro ? tx(`, in parte ripetuti ${s.giro.volte} volte`, `, some repeated ${s.giro.volte} times`) : ''}`],
    ['Attention', tx('Completa, 8 head', 'Full, 8 heads'), mix.map(k => TIPI[k][1].toLowerCase()).join(tx(' e ', ' and ')) + (s.Hkv < s.H ? tx(`; ${s.H} head di Q su ${s.Hkv} di K e V`, `; ${s.H} Q heads on ${s.Hkv} K and V heads`) : '')], [tx('Posizione', 'Position'), tx('Sommata agli embedding', 'Added to the embeddings'), { rope: tx('Rotazione di Q e K (RoPE)', 'Rotation of Q and K (RoPE)'), relativa: tx('Punteggio per ogni distanza', 'A score for each distance'), sommata: tx('Sommata agli embedding, come nel 2017', 'Added to the embeddings, as in 2017'), nessuna: tx('Non indicata all\'attention completa (NoPE)', 'Not given to full attention (NoPE)') }[s.posizione] || tx('Non indicata nel file', 'Not stated in the file')],
    [tx('Normalizzazione', 'Normalization'), tx('LayerNorm, dopo la somma', 'LayerNorm, after the sum'), `${s.norma}, ${n.every(b => b.norme.somma_mix) ? tx('dopo la somma, come nel 2017', 'after the sum, as in 2017') : prima && dopo ? tx('prima e dopo ogni pezzo', 'before and after each part') : prima ? tx('prima di ogni pezzo', 'before each part') : tx('dopo ogni pezzo', 'after each part')}`], [tx('Elaborazione', 'Processing'), tx('MLP a due strati con ReLU', 'Two-layer MLP with ReLU'), tipiDi(s, 'ffn').map(k => k === 'mlp' ? (n.some(b => b.ffn === 'mlp' && b.rete_gate) ? tx('MLP con cancello', 'Gated MLP') : 'MLP') : tx(`${s.esperti?.n ?? ''} esperti`, `${s.esperti?.n ?? ''} experts`)).join(tx(' e ', ' and '))]];
  return `<h3>${tx(`Che cosa è cambiato dalla figura del 2017</h3><p>Lo schema segue la stessa logica della celebre figura di "Attention Is All You Need". Queste sono le differenze di ${esc(S.modello)}.</p>`, `What has changed since the 2017 figure</h3><p>The diagram follows the same logic as the famous figure in "Attention Is All You Need". These are the differences in ${esc(S.modello)}.</p>`)}<div class="scx"><table><thead><tr><th></th><th>${tx(`Transformer originale`, `Original transformer`)}</th><th>${esc(S.modello)}</th></tr></thead><tbody>${r.map(x => `<tr><td><b>${x[0]}</b></td><td>${x[1]}</td><td>${x[2]}</td></tr>`).join('')}</tbody></table></div>`;
}

VISTE.mappa = async v => {
  const m = S.modello, d = S.dati;
  if (!S.strutture[m]) v.innerHTML = tx('<p class="nota">Leggo la struttura del modello…</p>', '<p class="nota">Reading the model structure…</p>');
  let s; try { s = await strutturaDi(m); } catch (e) { if (S.modello === m && S.scheda === 'mappa') v.innerHTML = `${tx(`<h2>Architettura</h2><p>Non riesco a leggere la struttura di ${esc(m)}: `, `<h2>Architecture</h2><p>Cannot read the structure of ${esc(m)}: `)}${esc(e.message)}</p>`; return; }
  if (S.modello !== m || S.scheda !== 'mappa' || S.dati !== d) return;
  const L = s.blocchi.length, mx = d.misure && Math.max(...d.misure.flatMap(x => [x[1], x[2]])), P = s.parti, note = noteBlocco(s);
  const voci = [['embedding', 'Embedding', 'tok', tx('una riga per ogni token del vocabolario', 'one row for each vocabulary token')], ['attention', 'Attention', 'att', tx('le matrici di Q, K, V e dell\'uscita', 'the Q, K, V and output matrices')], ['lineare', tx('Attention lineare', 'Linear attention'), 'lin', tx('le matrici che aggiornano il riassunto', 'the matrices that update the summary')], ['ssm', 'State space', 'lin', tx('le matrici che aggiornano lo stato', 'the matrices that update the state')], ['mlp', 'MLP', 'mlp', tx('i neuroni che elaborano ogni token', 'the neurons that process each token')],
    ['esperti', tx('Esperti', 'Experts'), 'esp', tx('le MLP piccole e chi le sceglie', 'the small MLPs and what chooses them')], ['memoria', tx('Memoria di n-grammi', 'N-gram memory'), 'q', tx('tabella di sequenze di token', 'table of token sequences')], ['collegamenti', tx('Collegamenti', 'Connections'), 'res', tx('gestiscono i flussi del residuo', 'manage the residual streams')], ['norm', tx('Normalizzazioni', 'Normalizations'), 'norm', tx('fattori di scala', 'scaling factors')], ['altro', tx('Non riconosciuti', 'Unrecognized'), 'norm', tx('pezzi che LLM Anatomy non sa descrivere', 'parts LLM Anatomy cannot describe')], ['uscita', tx('Uscita', 'Output'), 'usc', tx('una riga per ogni token del vocabolario', 'one row for each vocabulary token')]].filter(x => P[x[0]]);
  v.innerHTML = `${tx(`<h2>L'architettura di ${esc(m)}</h2>`, `<h2>The architecture of ${esc(m)}</h2>`)}
    <p>${tx(`Lo schema si legge <b>dal basso verso l'alto</b>: il testo entra sotto, ${vettoriale(s) ? 'un vettore che ne riassume il significato' : decisione() ? 'la probabilità di ogni opzione' : 'la probabilità del prossimo token'} esce sopra. È disegnato con i dati del file di ${esc(m)}: ogni pezzo c'è solo se c'è nel modello.${S.raggi || !d.logit.length ? '' : ' Ollama non mostra i calcoli interni, quindi i valori sulla tua frase si vedono solo all\'uscita.'}`, `Read the diagram <b>from bottom to top</b>: the text goes in at the bottom, ${vettoriale(s) ? 'a vector that summarizes its meaning' : decisione() ? 'the probability of each option' : 'the probability of the next token'} comes out at the top. It is drawn with the data in the file of ${esc(m)}: a part is there only if the model has it.${S.raggi || !d.logit.length ? '' : ' Ollama does not expose the internal computations, so values for your sentence appear only at the output.'}`)}</p>
    <h3>${tx(`1. Scegli un layer`, `1. Choose a layer`)}</h3><p class="nota">${tx(`I ${L} blocchi, nell'ordine reale${s.numerati && s.numerati !== L ? `. Il file numera attention e MLP separatamente e ne conta ${s.numerati}` : ''}.`, `The ${L} blocks, in their real order${s.numerati && s.numerati !== L ? `. The file numbers attention and MLP separately and counts ${s.numerati}` : ''}.`)}</p>${filaBlocchi(s, true)}
    <h3>${tx(`2. Guarda com'è collegato, e clicca un pezzo per aprirlo`, `2. See how it is connected, and click a part to open it`)}</h3><p class="nota" id="titolo-b"></p>
    <div class="mappa"><div class="scx" id="torre"></div><div id="pannello" aria-live="polite"></div></div>
    ${note.length ? `<h3>${tx(`Particolarità di questo modello`, `What is special about this model`)}</h3><ul>${note.map(x => `<li>${x}</li>`).join('')}</ul>` : ''}
    ${confronto2017(s)}
    ${S.raggi ? `<h3>${tx(`Chi scrive di più sulla tua frase`, `Who writes the most on your sentence`)}</h3><p class="nota">${tx(`Quanto aggiungono al residuo dell'ultimo token <span class="lg a"></span> attention e <span class="lg m"></span> MLP in ogni layer. Clic per aprire i valori.`, `How much <span class="lg a"></span> attention and <span class="lg m"></span> MLP add to the residual of the last token in each layer. Click to open the values.`)}</p>
    <div class="pila" style="margin-left:0">${d.misure.map((x, l) => `<button data-strato="${l}" ${tx(`aria-label="Apri il layer ${l}"`, `aria-label="Open layer ${l}"`)} title="layer ${l} · attention ${num(x[1], 1)} · MLP ${num(x[2], 1)}"><span><i style="height:${x[1] / mx * 100}%"></i><i class="m" style="height:${x[2] / mx * 100}%"></i></span>${l}</button>`).join('')}</div>` : ''}
    <h3>${tx(`Dove stanno i ${mil(s.par)} di parametri</h3><p class="nota">I parametri sono i numeri imparati in addestramento: restano fissi mentre il modello scrive.`, `Where the ${mil(s.par)} parameters are</h3><p class="nota">Parameters are the numbers learned during training: they stay fixed while the model writes.`)}</p>
    <div class="scx"><table><thead><tr>${tx(`<th>Parte</th><th>Parametri</th><th>Quota</th><th style="width:30%"></th><th>Che cosa sono</th>`, `<th>Part</th><th>Parameters</th><th>Share</th><th style="width:30%"></th><th>What they are</th>`)}</tr></thead><tbody>${voci.map(([k, t, c, x]) => `<tr class="p-${c}"><td><b class="eti">${t}</b></td><td class="n">${mil(P[k])}</td><td class="n">${pct(P[k] / s.par)}</td><td><div class="barra"><i style="width:${P[k] / s.par * 100}%"></i></div></td><td>${x}</td></tr>`).join('')}</tbody></table></div>
    ${Object.keys(s.extra).length ? `<p class="nota">${tx(`Il file contiene anche parti fuori da questo percorso: ${[s.extra.sensi && `${mil(s.extra.sensi)} di parametri per immagini o audio`, s.extra.futuro && `${mil(s.extra.futuro)} per provare a prevedere più token alla volta e andare più veloce`].filter(Boolean).join('; ')}.`, `The file also contains parts outside this path: ${[s.extra.sensi && `${mil(s.extra.sensi)} parameters for images or audio`, s.extra.futuro && `${mil(s.extra.futuro)} to try predicting several tokens at once and go faster`].filter(Boolean).join('; ')}.`)}</p>` : ''}
    ${fonte()}${S.raggi ? codice('avanti') : ''}`;
  disegnaSchema(s);
};

VISTE.prossimo = v => {
  const d = S.dati;
  v.innerHTML = `${tx(`<h2>Prossimo token</h2>`, `<h2>Next token</h2>`)}<div class="con-lato"><div>
    <div class="sommario" id="somma"></div>
    <div class="riga"><label for="n-cont">${tx(`Continuazioni</label>`, `Continuations</label>`)}<select id="n-cont">${[1, 2, 4, 6, 8].map(n => `<option ${n === S.n ? 'selected' : ''}>${n}</option>`).join('')}</select>
      <label for="max">${tx(`Token massimi`, `Max tokens`)}</label><input type="number" id="max" min="1" max="1024" value="${S.max}" style="width:90px">
      <button class="primo" id="genera">${stop ? tx('Ferma', 'Stop') : tx('Genera', 'Generate')}</button></div>
    <div id="cont"></div>
    <div class="riga" style="margin:16px 0 8px"><input type="text" id="cerca" ${tx(`placeholder="Cerca un token o #ID"`, `placeholder="Search a token or #ID"`)} value="${esc(S.cerca)}" style="flex:1" ${tx(`aria-label="Cerca un token"`, `aria-label="Search a token"`)}>
      <select id="filtro" ${tx(`aria-label="Quali token"><option value="tutti">Tutti i token</option><option value="tenuti">Solo i tenuti</option><option value="tagliati">Solo i tagliati</option>`, `aria-label="Which tokens"><option value="tutti">All tokens</option><option value="tenuti">Kept only</option><option value="tagliati">Cut only</option>`)}</select></div>
    <p class="nota"><span id="quanti"></span>${tx(`. Fai clic su una riga per aggiungere quel token alla risposta.`, `. Click a row to add that token to the answer.`)}</p>
    <div class="scx"><div style="min-width:620px"><div class="griglia-t intesta"><span>#</span><span>Token</span><span>Logit</span>${tx(`<span>Probabilità</span><span>Relativa</span><span>Dopo i filtri</span>`, `<span>Probability</span><span>Relative</span><span>After filters</span>`)}</div>
    <div class="scorri" id="scorri" tabindex="0"><div id="corpo"></div></div></div></div></div>
    <aside class="lato"><div class="testa">${tx(`<h3>Campionamento</h3>`, `<h3>Sampling</h3>`)}<button class="link" ${tx(`id="reset">Ripristina<`, `id="reset">Reset<`)}/button></div>
    <p class="nota">${tx(`Dai logit al token, in quest'ordine: penalità, top-k, temperatura, top-p, min-p. Poi si estrae a sorte fra i rimasti.`, `From logits to token, in this order: penalty, top-k, temperature, top-p, min-p. Then one of the remaining tokens is drawn at random.`)}</p><div id="manopole"></div></aside></div>`;
  manopole();
  $('#filtro').value = S.filtro;
  $('#scorri').onscroll = righe;
  classifica(); continuazioni();
};
let F = null, elenco = [];
function classifica() {
  const d = S.dati; if (!d || S.scheda !== 'prossimo' || !$('#somma')) return;
  F = filtra(d.logit, S.conf, (d.ids || []).slice(-64));
  if (!d.logit.length) { $('#somma').innerHTML = tx('<p>Il modello considera conclusa la risposta: non c\'è un prossimo token.</p>', '<p>The model considers the answer finished: there is no next token.</p>'); return; }
  let H = 0; for (const p of F.p) if (p > 0) H -= p * Math.log(p);
  const soglia = S.conf.min_p * F.p[0];
  $('#somma').innerHTML = `<div class="grosso">${tx(`${num(F.tieni, 0)} token in gioco`, `${num(F.tieni, 0)} tokens in play`)}</div><span class="nota">${S.raggi ? tx(`su ${num(F.ord.length, 0)} del vocabolario`, `out of ${num(F.ord.length, 0)} in the vocabulary`) : tx('sui primi 20 dati da Ollama: percentuali ricalcolate fra questi, quindi più alte del vero', 'among the top 20 given by Ollama: percentages are recomputed over these, so they are higher than the real ones')}</span>
    <div class="barra"><i style="width:${F.massa * 100}%"></i></div>
    <p class="nota">${tx(`${pct(1 - F.massa)} di probabilità scartata${S.conf.min_p ? ` · soglia min-p ${pct(soglia)}` : ''} · incertezza: come scegliere fra ${num(Math.exp(H), 1)} token equiprobabili`, `${pct(1 - F.massa)} of probability discarded${S.conf.min_p ? ` · min-p threshold ${pct(soglia)}` : ''} · uncertainty: like choosing among ${num(Math.exp(H), 1)} equally likely tokens`)}</p>`;
  cerca();
}
const nomeQui = i => S.raggi ? nome(i) : S.dati.nomi[i];
function cerca() {
  const q = S.cerca, n = F.ord.length; elenco = [];
  const id = /^#\d+$/.test(q) ? +q.slice(1) : null, t = q.toLowerCase().replace(/·/g, ' ');
  for (let j = 0; j < n; j++) {
    if (S.filtro === 'tenuti' && j >= F.tieni) break;
    if (S.filtro === 'tagliati' && j < F.tieni) continue;
    if (id != null ? F.ord[j] !== id : t && !nomeQui(F.ord[j]).toLowerCase().includes(t)) continue;
    elenco.push(j);
  }
  $('#quanti').textContent = tx(`${num(elenco.length, 0)} di ${num(n, 0)} token`, `${num(elenco.length, 0)} of ${num(n, 0)} tokens`);
  $('#corpo').style.height = elenco.length * 34 + 'px';
  righe();
}
function righe() {
  const s = $('#scorri'), da = Math.max(0, Math.floor(s.scrollTop / 34) - 5), a = Math.min(elenco.length, da + 25);
  let h = '';
  for (let r = da; r < a; r++) {
    const j = elenco[r], i = F.ord[j], ok = j < F.tieni;
    h += `<div class="griglia-t ${ok ? '' : 'fuori'} ${j === F.tieni - 1 && F.tieni < F.ord.length ? 'taglio' : ''}" style="top:${r * 34}px" data-agg="${i}" title="${S.raggi ? '#' + i : ''}${j === F.tieni - 1 ? tx(' · ultimo prima del taglio', ' · last before the cut') : ''}"><span>${j + 1}</span><span class="tok">${esc(vedi(nomeQui(i)))}</span><span>${num(F.x[i])}</span><span class="pbar" style="--w:${F.p[j] / F.p[0] * 100}%">${pct(F.p[j])}</span><span>${pct(F.p[j] / F.p[0])}</span><span>${ok ? pct(F.p[j] / F.massa) : '–'}</span></div>`;
  }
  $('#corpo').innerHTML = h;
}
const tinta = r => r === 1 ? '' : `--s:${r == null || r > 20 ? 48 : r > 5 ? 30 : 14}%`;
const spanTok = (g, c, k) => `<span class="g" tabindex="0" data-g="${c},${k}" style="${tinta(g.rango)}">${esc(g.t)}</span>`;
function continuazioni() {
  const el = $('#cont'); if (!el) return;
  if (!S.cont.length) { el.innerHTML = ''; return; }
  el.innerHTML = `<p class="nota">${tx(`Passa il mouse su un token per vedere le alternative. Più è colorato, più era in basso in classifica.${S.prefill ? ` Lettura iniziale: ${S.prefill.n_ctx} token in ${num(S.prefill.prefill, 0)} ms, KV cache ${num(S.prefill.kv_mb, 1)} MB; poi un token alla volta.` : ''}`, `Hover over a token to see the alternatives. The stronger the color, the lower it was in the ranking.${S.prefill ? ` Initial reading: ${S.prefill.n_ctx} tokens in ${num(S.prefill.prefill, 0)} ms, KV cache ${num(S.prefill.kv_mb, 1)} MB; then one token at a time.` : ''}`)}</p>
    <div class="cont">${S.cont.map((c, i) => `<div data-c="${i}"><small>#${i + 1} · <span class="fine">${tx(`${c.g.length} token${c.fine ? ' · ' + c.fine : ''}</span>`, `${c.g.length} tokens${c.fine ? ' · ' + c.fine : ''}</span>`)}</small><span class="pre">${esc(c.pre)}</span>${c.g.map((g, k) => spanTok(g, i, k)).join('')}</div>`).join('')}</div>`;
}
let tempi = [];
async function genera(n, corri) {
  if (stop) { stop.abort(); return; }
  const mio = stop = new AbortController(), temp = S.conf.temp || 1, pre = S.risposta, idsPre = S.ids;
  const cont = S.cont = Array.from({ length: corri ? 1 : n }, () => ({ pre, g: [], fine: '' })); S.prefill = null; tempi = [];
  $('#corri').textContent = tx('Ferma', 'Stop'); $('#uno').disabled = true;
  if (S.scheda !== 'prossimo') { S.scheda = 'prossimo'; }
  disegna();
  try {
    await flusso('genera', richiesta({ conf: S.conf, n: corri ? 1 : n, max: S.max }), e => {
      if (S.cont !== cont) return mio.abort(); // text or model changed in the meantime
      if (e.prefill != null) { S.prefill = e; continuazioni(); return; }
      const c = S.cont[e.c]; if (!c) return;
      const box = $(`#cont [data-c="${e.c}"]`);
      if (e.ms) { tempi.push(e.ms); if (tempi.length > 12) tempi.shift(); $('#r-vel').textContent = num(1000 * tempi.length / tempi.reduce((a, b) => a + b, 0), 1) + ' tok/s'; }
      if (e.fine) c.fine = e.fine;
      else { c.g.push({ ...e, temp }); box?.insertAdjacentHTML('beforeend', spanTok(c.g.at(-1), e.c, c.g.length - 1)); }
      if (box) $('.fine', box).textContent = tx(`${c.g.length} token${c.fine ? ' · ' + c.fine : ''}`, `${c.g.length} tokens${c.fine ? ' · ' + c.fine : ''}`);
      if (corri && !e.fine) { S.risposta = pre + c.g.map(g => g.t).join(''); $('#risposta').value = S.risposta; }
    }, mio.signal);
  } catch (e) { if (e.name !== 'AbortError') avvisa(esc(e.message)); }
  for (const c of cont) if (!c.fine) c.fine = tx('interrotta', 'stopped');
  stop = null; $('#corri').textContent = tx('Continua', 'Continue');
  if (S.cont !== cont) { if (!occupato) { sinistra(); disegna(); } return; }
  if (corri) { if (S.raggi && idsPre) S.ids = [...idsPre, ...S.cont[0].g.map(g => g.id)]; aggiorna(); }
  else { $('#uno').disabled = false; disegna(); }
}

/* ---------- sampling algorithms ---------- */
const SPENTO = { temp: 1, top_k: 0, top_p: 1, min_p: 0, rep: 1 };
const ALGORITMI = [
  ['Greedy', tx('Prende sempre il primo. Ripetibile, ma tende a girare in tondo.', 'Always takes the top token. Repeatable, but tends to go around in circles.'), 'argmax(logit)', { ...SPENTO, temp: 0 }],
  [tx('Campionamento puro', 'Pure sampling'), tx('Estrae da tutta la distribuzione. La coda è enorme: ogni token è raro, ma insieme pesano.', 'Draws from the whole distribution. The tail is huge: each token is rare, but together they weigh a lot.'), 'softmax(logit)', { ...SPENTO }],
  [tx('Temperatura 0,7', 'Temperature 0.7'), tx('Appuntisce la distribuzione senza scartare nessuno.', 'Sharpens the distribution without discarding anything.'), tx('softmax(logit / 0,7)', 'softmax(logit / 0.7)'), { ...SPENTO, temp: .7 }],
  ['Top-k 40', tx('Tiene un numero fisso di token, che il modello sia sicuro o no.', 'Keeps a fixed number of tokens, whether the model is confident or not.'), tx('i primi 40', 'the top 40'), { ...SPENTO, top_k: 40 }],
  [tx('Top-p 0,9 (nucleus)', 'Top-p 0.9 (nucleus)'), tx('Tiene il gruppo più piccolo che copre il 90%. Si adatta all\'incertezza.', 'Keeps the smallest group that covers 90%. It adapts to uncertainty.'), tx('Σ p ≥ 0,9', 'Σ p ≥ 0.9'), { ...SPENTO, top_p: .9 }],
  [tx('Min-p 0,05', 'Min-p 0.05'), tx('La soglia dipende dal primo: se il modello è sicuro taglia molto, se è incerto poco.', 'The threshold depends on the top token: if the model is confident it cuts a lot, if it is uncertain only a little.'), tx('p ≥ 0,05 · p_max', 'p ≥ 0.05 · p_max'), { ...SPENTO, min_p: .05 }],
];
const recenti = () => (S.dati.ids || []).slice(-64);
VISTE.sampling = v => {
  const d = S.dati;
  if (!d.logit.length) { v.innerHTML = tx('<h2>Algoritmi di sampling</h2><p>Il modello considera conclusa la risposta: non c\'è un token da scegliere.</p>', '<h2>Sampling algorithms</h2><p>The model considers the answer finished: there is no token to choose.</p>'); return; }
  const righeAlg = ALGORITMI.map(([t, x, form, c], i) => {
    const f = filtra(d.logit, c, []); let H = 0;
    for (let j = 0; j < f.tieni; j++) { const p = f.p[j] / f.massa; if (p > 0) H -= p * Math.log(p); }
    return `<tr><td><b>${t}</b><br><span class="nota">${x}</span></td><td><code>${form}</code></td><td class="n">${num(f.tieni, 0)}</td><td class="n">${pct(1 / f.massa * f.p[0])}</td><td class="n">${num(Math.exp(H), 1)}</td><td><button data-alg="${i}"${tx(`>Usa</button>`, `>Use</button>`)}</td></tr>`;
  }).join('');
  v.innerHTML = `${tx(`<h2>Dai logit al token scelto</h2><p>Il modello finisce il suo lavoro quando ha dato un punteggio (logit) a ogni token. Scegliere è un passo separato, fuori dalla rete: gli stessi logit, con un altro algoritmo, danno un altro testo.${S.raggi ? '' : ' Con questo modello si vedono solo i primi 20 token, quindi i numeri sono indicativi.'}</p>`, `<h2>From logits to the chosen token</h2><p>The model's work ends when it has given a score (logit) to every token. Choosing is a separate step, outside the network: the same logits, with another algorithm, give another text.${S.raggi ? '' : ' With this model only the top 20 tokens are visible, so the numbers are indicative.'}</p>`)}
    <div class="con-lato"><div><h3 style="margin-top:0">${tx(`Che cosa fa ogni passaggio, sui primi 15 token</h3><p class="nota">Ogni colonna applica un filtro in più, da sinistra a destra. Le probabilità vengono ricalcolate fra i rimasti.`, `What each step does, on the top 15 tokens</h3><p class="nota">Each column applies one more filter, from left to right. Probabilities are recomputed over the remaining tokens.`)}</p>
    <div class="scx" id="passi"></div>
    ${tx(`<h3>L'estrazione</h3><p>Una probabilità del 20% vuol dire una volta su cinque, non "poco probabile". Provalo.</p><button id="mille" class="primo">Estrai 1.000 volte`, `<h3>The draw</h3><p>A 20% probability means one time out of five, not "unlikely". Try it.</p><button id="mille" class="primo">Draw 1,000 times`)}</button><div id="esito" class="scx"></div></div>
    <aside class="lato"><div class="testa">${tx(`<h3>Parametri</h3>`, `<h3>Settings</h3>`)}<button class="link" ${tx(`id="reset">Ripristina<`, `id="reset">Reset<`)}/button></div><div id="manopole"></div></aside></div>
    <h3>${tx(`Gli algoritmi a confronto, su questa frase</h3><p class="nota">"Scelte equivalenti" misura l'incertezza rimasta: fra quanti token ugualmente probabili è come scegliere. Cambia frase e guarda chi si adatta: top-k 40 tiene sempre 40 token, top-p e min-p no.`, `The algorithms compared, on this sentence</h3><p class="nota">"Equivalent choices" measures the remaining uncertainty: how many equally likely tokens it is like choosing among. Change the sentence and see which ones adapt: top-k 40 always keeps 40 tokens, top-p and min-p do not.`)}</p>
    <div class="scx"><table><thead><tr>${tx(`<th>Algoritmo</th><th>Regola</th><th>Token in gioco</th><th>Prob. del primo</th><th>Scelte equivalenti</th>`, `<th>Algorithm</th><th>Rule</th><th>Tokens in play</th><th>Prob. of the top one</th><th>Equivalent choices</th>`)}<th></th></tr></thead><tbody>${righeAlg}</tbody></table></div>${codice('filtra')}`;
  manopole(); passi();
};
function passi() {
  const c = S.conf, d = S.dati, r = recenti(); if (!$('#passi')) return;
  const fasi = [[tx('Partenza', 'Start'), {}], [tx('Penalità ', 'Penalty ') + num(c.rep), { rep: c.rep }], ['Top-k ' + (c.top_k || tx('spento', 'off')), { top_k: c.top_k }], [tx('Temperatura ', 'Temperature ') + num(c.temp), { temp: c.temp }],
    ['Top-p ' + (c.top_p < 1 ? num(c.top_p) : tx('spento', 'off')), { top_p: c.top_p }], ['Min-p ' + (c.min_p ? num(c.min_p, 3) : tx('spento', 'off')), { min_p: c.min_p }]];
  let acc = { ...SPENTO };
  const col = fasi.map(([t, x]) => {
    acc = { ...acc, ...x }; const f = filtra(d.logit, acc, r), p = new Map();
    for (let j = 0; j < f.tieni; j++) p.set(f.ord[j], f.p[j] / f.massa);
    return { t, f, p };
  });
  const primi = [...col[0].f.ord].slice(0, 15), mx = Math.max(...col.map(k => k.f.p[0] / k.f.massa));
  $('#passi').innerHTML = `<table><thead><tr><th>Token</th><th>Logit</th>${col.map(k => `<th>${k.t}</th>`).join('')}</tr></thead><tbody>
    ${primi.map(i => `<tr><td class="tok">${esc(vedi(nomeQui(i)))}</td><td class="n">${num(d.logit[i])}</td>${col.map(k => k.p.has(i) ? `<td class="n pbar" style="--w:${k.p.get(i) / mx * 100}%">${pct(k.p.get(i))}</td>` : tx('<td class="n" style="color:var(--caldo)">fuori</td>', '<td class="n" style="color:var(--caldo)">out</td>')).join('')}</tr>`).join('')}
    <tr><td colspan="2" ${tx(`class="nota">Token in gioco</td>`, `class="nota">Tokens in play</td>`)}${col.map(k => `<td class="n"><b>${num(k.f.tieni, 0)}</b></td>`).join('')}</tr></tbody></table>`;
  $('#esito').innerHTML = '';
}
function mille() {
  const f = filtra(S.dati.logit, S.conf, recenti()), conta = new Map(), cum = new Float64Array(f.tieni); let a = 0;
  for (let j = 0; j < f.tieni; j++) cum[j] = a += f.p[j];
  for (let k = 0; k < 1000; k++) { const u = Math.random() * a; let lo = 0, hi = f.tieni - 1; while (lo < hi) { const m = lo + hi >> 1; if (cum[m] > u) hi = m; else lo = m + 1; } conta.set(lo, (conta.get(lo) || 0) + 1); }
  const v = [...conta].sort((x, y) => y[1] - x[1]);
  $('#esito').innerHTML = `<p class="nota">${tx(`Sono usciti ${num(v.length, 0)} token diversi. I dieci più estratti:`, `${num(v.length, 0)} different tokens came up. The ten drawn most often:`)}</p><table><thead><tr><th>Token</th>${tx(`<th>Usciti</th><th>Attesi</th>`, `<th>Drawn</th><th>Expected</th>`)}</tr></thead><tbody>${v.slice(0, 10).map(([j, n]) => `<tr><td class="tok">${esc(vedi(nomeQui(f.ord[j])))}</td><td class="n">${n}</td><td class="n">${num(f.p[j] / f.massa * 1000, 0)}</td></tr>`).join('')}</tbody></table>`;
}

/* drawing vectors and matrices */
const buio = matchMedia('(prefers-color-scheme: dark)');
const TINTE = { chiaro: { zero: [255, 255, 255], piu: [10, 108, 125], meno: [185, 80, 28], att: [194, 52, 124], futuro: '#dde4e7' }, scuro: { zero: [22, 33, 38], piu: [110, 212, 228], meno: [245, 150, 96], att: [224, 96, 156], futuro: '#0a1013' } };
const tema = () => TINTE[buio.matches ? 'scuro' : 'chiaro'];
const colore = (x, t = tema()) => (x >= 0 ? t.piu : t.meno).map((c, i) => t.zero[i] + (c - t.zero[i]) * Math.abs(x));
buio.addEventListener('change', () => disegna());
function striscia(c, v, max) {
  max ??= Math.max(1e-9, [...v].map(Math.abs).sort((a, b) => a - b)[Math.floor(v.length * .98)]);
  c.width = v.length; c.height = 1;
  const g = c.getContext('2d'), im = g.createImageData(v.length, 1);
  const t = tema();
  v.forEach((x, i) => { const [r, gg, b] = colore(Math.max(-1, Math.min(1, x / max)), t); im.data.set([r, gg, b, 255], i * 4); });
  g.putImageData(im, 0, 0);
}
function mappa(c, a, n, lato = 1) {
  c.width = c.height = n * lato;
  const g = c.getContext('2d'), t = { ...tema(), piu: tema().att };
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const x = j > i ? null : Math.sqrt(a[i * n + j]);
    g.fillStyle = x == null ? t.futuro : `rgb(${colore(x, t).map(Math.round)})`;
    g.fillRect(j * lato, i * lato, lato, lato);
  }
}
const vet = (id, t, nota, p) => `<div class="vet ${p ? 'p-' + p : ''}"><span>${t}</span><canvas class="str" id="${id}"></canvas><span class="mono">${nota}</span></div>`;
const norma = v => Math.sqrt(v.reduce((s, x) => s + x * x, 0));
const gett = ids => ids.map(i => `<code>${esc(vedi(nome(i)))}</code>`).join(' ');
const scegliToken = pos => `<div class="gettoni" id="posizioni">${S.dati.ids.map((i, k) => `<button data-pos="${k}" ${tx(`class="${k === pos ? 'sel' : ''}" title="posizione ${k}"`, `class="${k === pos ? 'sel' : ''}" title="position ${k}"`)}>${esc(vedi(nome(i)))}</button>`).join('')}</div>`;
const manLayer = () => `<div class="riga"><button id="l-" ${tx(`aria-label="Layer precedente"`, `aria-label="Previous layer"`)}>‹</button><label for="lay">Layer <span class="mono">${S.layer}${tx(`</span> di ${S.dati.scheda.L - 1}</label>`, `</span> of ${S.dati.scheda.L - 1}</label>`)}<input type="range" id="lay" min="0" max="${S.dati.scheda.L - 1}" value="${S.layer}"><button id="l+" ${tx(`aria-label="Layer successivo"`, `aria-label="Next layer"`)}>›</button></div>`;
const posiz = () => S.pos ?? S.dati.ids.length - 1;
async function carica(v, via, extra) { // requests data for a view and discards outdated answers
  const io = ++giroVista;
  if (!v.childElementCount || v.dataset.di !== S.scheda) v.innerHTML = tx('<p class="nota">Calcolo…</p>', '<p class="nota">Computing…</p>');
  v.dataset.di = S.scheda;
  if (occupato) return null; // aggiorna() takes care of redrawing
  try { const d = await api(via, richiesta(extra)); return io === giroVista && !occupato ? d : null; }
  catch (e) { if (io === giroVista) avvisa(esc(e.message)); return null; }
}

VISTE.layer = async v => {
  const d = await carica(v, 'lente'); if (!d) return;
  const ids = S.dati.ids, L = S.dati.scheda.L;
  const primo = d.strada.findIndex((x, i) => d.strada.slice(i).every(y => y[1] === 1));
  const mx = Math.max(...S.dati.misure.map(m => Math.max(m[1], m[2])));
  v.innerHTML = `${tx(`<h2>Il viaggio in tutti i layer</h2>
    <p>Ogni riga è un layer, ogni colonna un token del testo. La casella dice: <b>se il modello si fermasse qui, che token verrebbe dopo?</b> Più è colorata, più ne è sicuro. Questa tecnica si chiama <i>logit lens</i>; nei primi layer è poco leggibile, perché quei vettori non sono ancora pensati per l'uscita.</p>`, `<h2>The journey through all the layers</h2>
    <p>Each row is a layer, each column a token of the text. The cell says: <b>if the model stopped here, which token would come next?</b> The stronger the color, the more confident it is. This technique is called <i>logit lens</i>; in the first layers it is hard to read, because those vectors are not yet meant for the output.</p>`)}
    <p>${tx(`Previsione finale: <code>${esc(vedi(nome(d.finale)))}</code>. ${primo < 0 ? '' : primo === L ? 'Diventa la prima scelta solo dopo l\'ultimo layer.' : `È stabilmente la prima scelta ${primo ? `dopo il layer ${primo - 1}` : 'fin dall\'inizio'}.`}`, `Final prediction: <code>${esc(vedi(nome(d.finale)))}</code>. ${primo < 0 ? '' : primo === L ? 'It becomes the first choice only after the last layer.' : `It is steadily the first choice ${primo ? `after layer ${primo - 1}` : 'from the very start'}.`}`)}</p>
    <div class="scx"><table class="lente"><thead><tr>${tx(`<th>dopo</th>`, `<th>after</th>`)}${d.pos.map(p => `${tx(`<th title="posizione ${p}">`, `<th title="position ${p}">`)}${esc(vedi(nome(ids[p])))}</th>`).join('')}</tr></thead>
    <tbody>${d.griglia.map((r, l) => `<tr><th>${l ? 'layer ' + (l - 1) : tx('ingresso', 'input')}</th>${r.map(([i, p], k) => `<td><button data-cella="${Math.max(0, l - 1)},${d.pos[k]}" style="background:color-mix(in srgb,var(--acc) ${Math.round(4 + p * 96)}%,var(--piano));color:${p > .55 ? 'var(--su-acc)' : 'inherit'}" title="${esc(vedi(nome(i)))} ${pct(p)}">${esc(vedi(nome(i)))}</button></td>`).join('')}</tr>`).join('')}</tbody></table></div>
    <p class="nota">${ids.length > d.pos.length ? tx(`Ultime ${d.pos.length} posizioni. `, `Last ${d.pos.length} positions. `) : ''}${tx(`Clic su una casella per aprire quel layer e quel token.`, `Click a cell to open that layer and that token.`)}</p>
    <h3>${tx(`Chi scrive di più, layer per layer</h3><p>Lunghezza di ciò che attention e MLP sommano al vettore dell'ultimo token, e posto in classifica della previsione finale in quel punto.`, `Who writes the most, layer by layer</h3><p>Length of what attention and MLP add to the vector of the last token, and rank of the final prediction at that point.`)}</p>
    <div class="scx"><table><thead><tr><th>Layer</th><th style="width:28%">Attention</th><th style="width:28%">${esperti() ? tx('Esperti', 'Experts') : 'MLP'}</th>${tx(`<th>Lunghezza del residuo</th><th>Prob. di <code>`, `<th>Length of the residual</th><th>Prob. of <code>`)}${esc(vedi(nome(d.finale)))}</code></th>${tx(`<th>Posto</th></tr></thead><tbody>`, `<th>Rank</th></tr></thead><tbody>`)}
    ${S.dati.misure.map((m, l) => `<tr><td>${l}</td>${[m[1], m[2]].map((x, k) => `<td><div class="barra p-${k ? 'mlp' : 'att'}" title="${num(x)}"><i style="width:${x / mx * 100}%"></i></div></td>`).join('')}<td class="n">${num(m[3], 1)}</td><td class="n">${pct(d.strada[l + 1][0])}</td><td class="n">${posto(d.strada[l + 1][1])}</td></tr>`).join('')}</tbody></table></div>`;
};

/* ---------- router of mixture-of-experts models ---------- */
const RIGHE_R = 40; // last tokens shown in the map
VISTE.router = async v => {
  const pos = posiz(), d = await carica(v, 'router'); if (!d) return;
  const c = S.dati.scheda, ids = S.dati.ids, [L, T, n] = d.quote.f, q = vettore(d.quote), l = Math.min(S.layer, L - 1), pari = c.attivi / n;
  const riga = (la, t) => q.subarray((la * T + t) * n, (la * T + t + 1) * n), mio = riga(l, pos);
  const scelti = [...mio.keys()].filter(e => mio[e] > 0).sort((a, b) => mio[b] - mio[a]);
  const usi = Array.from({ length: n }, (_, e) => { let k = 0; for (let t = 0; t < T; t++) k += q[(l * T + t) * n + e] > 0; return k / T; });
  const ordine = [...usi.keys()].sort((a, b) => usi[b] - usi[a]), fermi = usi.filter(x => !x).length;
  const cella = (x, e) => `<td ${tx(`title="esperto ${e}: ${x ? pct(x) : 'non scelto'}"`, `title="expert ${e}: ${x ? pct(x) : 'not chosen'}"`)} style="${x ? `background:color-mix(in srgb,var(--tinta) ${Math.round(18 + Math.min(1, x * 2) * 82)}%,var(--piano))` : ''}"></td>`;
  const mappaR = (nome, righe) => `<div class="scx"><table class="esperti"><caption>${nome}</caption><thead><tr><th></th>${usi.map((_, e) => `<th scope="col">${e}</th>`).join('')}</tr></thead><tbody>${righe.map(([testa, r, sel]) => `<tr class="${sel ? 'sel' : ''}"><th scope="row">${testa}</th>${[...r].map(cella).join('')}</tr>`).join('')}</tbody></table></div>`;
  const barre = (l, x, mx) => l.map(e => `<div class="riga-e">${tx(`<span>esperto ${e}</span>`, `<span>expert ${e}</span>`)}<div class="barra"><i style="width:${x[e] / mx * 100}%"></i></div><b class="mono">${pct(x[e])}</b></div>`).join('');
  const da = Math.max(0, T - RIGHE_R), tok = t => esc(vedi(nome(ids[t])));
  v.innerHTML = `${tx(`<h2>Il router: chi lavora su ogni token</h2>
    <p>In questo modello ogni layer ha <b>${n} esperti</b>, cioè ${n} piccole MLP. Il router dà un punteggio a tutti, <b>accende i ${c.attivi} più alti</b> e trasforma i loro punteggi in pesi che sommano a 100%. Gli altri non fanno nessun conto: per questo un modello a esperti è più veloce di quanto direbbe la sua dimensione.</p>`, `<h2>The router: who works on each token</h2>
    <p>In this model every layer has <b>${n} experts</b>, that is ${n} small MLPs. The router scores them all, <b>turns on the top ${c.attivi}</b> and turns their scores into weights that sum to 100%. The others compute nothing: that is why a mixture-of-experts model is faster than its size suggests.</p>`)}
    ${manLayer()}${S.spenti.has(l + '.mlp') ? tx('<p class="nota">Gli esperti di questo layer sono spenti: il router sceglie, ma la loro uscita viene azzerata.</p>', '<p class="nota">The experts of this layer are switched off: the router still chooses, but their output is set to zero.</p>') : ''}
    <h3>${tx(`1. Gli esperti scelti per ogni token</h3><p class="nota">Ogni riga è un token${da ? ` (gli ultimi ${RIGHE_R} di ${T})` : ''}, ogni colonna un esperto. Casella vuota = spento; più è scura, più conta. Clic su un token per seguirlo.`, `1. The experts chosen for each token</h3><p class="nota">Each row is a token${da ? ` (the last ${RIGHE_R} of ${T})` : ''}, each column an expert. Empty cell = off; the darker, the more it counts. Click a token to follow it.`)}</p>
    ${mappaR(`Layer ${l}`, Array.from({ length: T - da }, (_, i) => da + i).map(t => [`${tx(`<button data-pos="${t}" title="posizione ${t}">`, `<button data-pos="${t}" title="position ${t}">`)}${tok(t)}</button>`, riga(l, t), t === pos]))}
    <div class="due"><div><h3>${tx(`2. Il token <code>${tok(pos)}</code></h3><p class="nota">I ${scelti.length} esperti accesi nel layer ${l} e quanto pesa ognuno.`, `2. The token <code>${tok(pos)}</code></h3><p class="nota">The ${scelti.length} experts turned on in layer ${l} and how much each one weighs.`)}</p>${barre(scelti, mio, mio[scelti[0]])}</div>
    <div><h3>${tx(`3. Chi lavora di più</h3><p class="nota">Su quanti dei ${T} token viene acceso ogni esperto, nel layer ${l}. Se si dividessero il lavoro in parti uguali sarebbe ${pct(pari)} per tutti.`, `3. Who works the most</h3><p class="nota">For how many of the ${T} tokens each expert is turned on, in layer ${l}. If they shared the work equally it would be ${pct(pari)} for everyone.`)}</p>${barre(ordine.slice(0, 8), usi, 1)}
      <p class="nota">${tx(`${fermi === 1 ? 'Un esperto non è mai stato acceso.' : fermi ? `${fermi} esperti su ${n} non sono mai stati accesi.` : 'Tutti gli esperti sono stati accesi almeno una volta.'} Con testi corti è normale che il lavoro sia diviso in modo irregolare.`, `${fermi === 1 ? 'One expert was never turned on.' : fermi ? `${fermi} of ${n} experts were never turned on.` : 'Every expert was turned on at least once.'} With short texts it is normal for the work to be split unevenly.`)}</p></div></div>
    <h3>${tx(`4. Lo stesso token, layer per layer</h3><p class="nota">Il percorso di <code>${tok(pos)}</code> attraverso il modello. Lo stesso numero in due layer diversi indica due esperti diversi: ogni layer ha i suoi. Clic su un layer per aprirlo.`, `4. The same token, layer by layer</h3><p class="nota">The path of <code>${tok(pos)}</code> through the model. The same number in two different layers means two different experts: each layer has its own. Click a layer to open it.`)}</p>
    ${mappaR(tx(`Token in posizione ${pos}`, `Token at position ${pos}`), Array.from({ length: L }, (_, la) => [`<button data-lay="${la}">layer ${la}</button>`, riga(la, pos), la === l]))}
    <p>${tx(`Gli esperti non hanno un mestiere assegnato: si dividono il lavoro da soli durante l'addestramento, spesso in base a tipi di parole o di segni più che ad argomenti. Prova a scrivere numeri, codice o un'altra lingua e guarda quali colonne si accendono.`, `Experts have no assigned job: they split the work by themselves during training, often by type of word or symbol rather than by topic. Try writing numbers, code or another language and see which columns light up.`)}</p>
    ${codice('smista')}`;
};

let A = null;
VISTE.attention = async v => {
  await strutturaDi(S.modello).catch(() => {});
  const pos = posiz(), d = await carica(v, 'attention', { layer: S.layer, head: S.head, pos }); if (!d) return;
  const c = S.dati.scheda, ids = S.dati.ids, T = ids.length, y = v.scrollTop;
  A = { d, T, pesi: vettore(d.pesi), punti: vettore(d.punteggi), q: vettore(d.q), q_r: vettore(d.q_r), k: vettore(d.k_r), v: vettore(d.v), z: vettore(d.z), x: vettore(d.x), hd: c.hd };
  const riga = A.pesi.subarray(pos * T, pos * T + T), mini = vettore(d.mini), n = d.mini.f[1], mn = Math.max(...d.norme);
  A.sel = riga.indexOf(Math.max(...riga));
  A.lato = Math.max(2, Math.min(22, Math.floor(560 / T)));
  const nv = j => norma(A.v.subarray(j * A.hd, (j + 1) * A.hd));
  v.innerHTML = `${tx(`<h2>Attention: chi guarda chi</h2>
    <p>L'attention è l'unico punto in cui i token si parlano. Ogni token crea tre vettori: <b class="eti p-q">Q</b> (query, che cosa cerco), <b class="eti p-k">K</b> (key, che etichetta espongo) e <b class="eti p-v">V</b> (value, che cosa consegno). Q di un token si confronta con le K di quelli prima; il risultato decide quanto prendere dei loro V.</p>`, `<h2>Attention: who looks at whom</h2>
    <p>Attention is the only place where tokens talk to each other. Each token creates three vectors: <b class="eti p-q">Q</b> (query, what I look for), <b class="eti p-k">K</b> (key, the label I show) and <b class="eti p-v">V</b> (value, what I deliver). A token's Q is compared with the Ks of those before it; the result decides how much of their Vs to take.</p>`)}
    ${manLayer()}
    <h3>${tx(`1. Scegli una head</h3><p class="nota">${c.H} head lavorano in parallelo, ognuna con le sue Q, K, V${c.Hkv < c.H ? ` (qui K e V sono condivise a gruppi di ${c.H / c.Hkv})` : ''}. La barra dice quanto ognuna scrive sul token scelto.${d.globale ? '' : ` In questo layer si vedono solo gli ultimi ${c.finestra} token.`}`, `1. Choose a head</h3><p class="nota">${c.H} heads work in parallel, each with its own Q, K, V${c.Hkv < c.H ? ` (here K and V are shared by groups of ${c.H / c.Hkv})` : ''}. The bar shows how much each one writes on the chosen token.${d.globale ? '' : ` In this layer only the last ${c.finestra} tokens are visible.`}`)}</p>
    <div class="teste">${d.norme.map((x, h) => `<button data-head="${h}" class="${h === d.head ? 'sel' : ''}" ${tx(`title="scrive ${num(x)}"`, `title="writes ${num(x)}"`)}><canvas data-mini="${h}"></canvas><span>head ${h}</span><span class="barra" style="width:58px;margin:0"><i style="width:${x / mn * 100}%"></i></span></button>`).join('')}</div>
    <h3>${tx(`2. Scegli il token che guarda`, `2. Choose the token that looks`)}</h3>${scegliToken(pos)}
    <div class="due"><div><h3>${tx(`Matrice dei pesi · head ${d.head}</h3><p class="nota">Riga = token che guarda, colonna = token guardato. Il triangolo vuoto è il futuro, vietato dalla maschera causale. Clic per scegliere.`, `Weight matrix · head ${d.head}</h3><p class="nota">Row = token that looks, column = token looked at. The empty triangle is the future, forbidden by the causal mask. Click to choose.`)}</p>
      <div class="scx"><canvas id="matrice" style="cursor:crosshair"></canvas></div></div>
    <div>${tx(`<h3>Dove guarda <code>`, `<h3>Where it looks: <code>`)}${esc(vedi(nome(ids[pos])))}</code></h3><div class="chiavi"><table><thead><tr><th>Token</th>${tx(`<th title="prodotto fra Q e K, già moltiplicato per la scala">Q·K scalato</th><th>Peso</th><th></th><th title="lunghezza del vettore V">`, `<th title="product of Q and K, already multiplied by the scale">Scaled Q·K</th><th>Weight</th><th></th><th title="length of the V vector">`)}|V|</th></tr></thead><tbody>
      ${[...riga].slice(0, pos + 1).map((w, j) => `<tr data-k="${j}"><td class="tok">${esc(vedi(nome(ids[j])))}</td><td class="n">${num(A.punti[j])}</td><td class="n">${pct(w)}</td><td style="width:35%"><div class="barra"><i style="width:${w * 100}%"></i></div></td><td class="n">${num(nv(j), 1)}</td></tr>`).join('')}</tbody></table></div></div></div>
    <h3>${tx(`3. Il conto, con i numeri veri</h3><p class="nota">Ogni strisciolina è un vettore: petrolio positivo, ruggine negativo.`, `3. The computation, with the real numbers</h3><p class="nota">Each strip is a vector: teal is positive, rust is negative.`)}</p>
    ${vet('s-x', tx(`x · ingresso normalizzato`, `x · normalized input`), 'd=' + c.d)}
    ${vet('s-q', `Q = x · W<sub>Q</sub>${S.strutture[S.modello]?.qk_norm ? tx(', normalizzato', ', normalized') : ''}`, 'hd=' + c.hd, 'q')}${vet('s-qr', tx('Q dopo RoPE', 'Q after RoPE'), tx('posizione ', 'position ') + pos, 'q')}
    <p>${tx(`RoPE ruota Q e K secondo la posizione: così il loro prodotto dipende anche da quanto sono distanti i due token. V non viene ruotato.`, `RoPE rotates Q and K according to position: this way their product also depends on how far apart the two tokens are. V is not rotated.`)}</p>
    <div id="coppia"></div>
    <h3>${tx(`4. Somma e uscita</h3><p>Softmax trasforma i punteggi in pesi che sommano a 100%. L'uscita Z è la media dei V secondo quei pesi; W<sub>O</sub> la riporta a d=${c.d} e la somma al residuo.`, `4. Sum and output</h3><p>Softmax turns the scores into weights that sum to 100%. The output Z is the average of the Vs by those weights; W<sub>O</sub> brings it back to d=${c.d} and adds it to the residual.`)}</p>
    ${vet('s-z', tx('Z = Σ peso · V', 'Z = Σ weight · V'), '|Z|=' + num(norma(A.z), 1), 'att')}
    ${embedding() ? '' : `<p>${tx(`Presa da sola, questa head spinge verso: `, `Taken alone, this head pushes towards: `)}${gett(d.promossi)}. <button class="link" data-spegni="${d.layer}.h${d.head}">${S.spenti.has(`${d.layer}.h${d.head}`) ? tx('Riaccendila', 'Switch it back on') : tx('Spegnila e guarda cosa cambia', 'Switch it off and see what changes')}</button></p>`}
    ${codice('layer')}`;
  v.querySelectorAll('[data-mini]').forEach(e => mappa(e, mini.subarray(e.dataset.mini * n * n, (+e.dataset.mini + 1) * n * n), n));
  striscia($('#s-x'), A.x); striscia($('#s-q'), A.q); striscia($('#s-qr'), A.q_r); striscia($('#s-z'), A.z);
  const m = $('#matrice'); mappa(m, A.pesi, T, A.lato);
  const g = m.getContext('2d'); g.strokeStyle = buio.matches ? '#fff' : '#15242c'; g.lineWidth = 1.5; g.strokeRect(0, pos * A.lato, (pos + 1) * A.lato, A.lato);
  coppia();
};
function coppia() {
  const { d, sel: j, hd } = A, k = A.k.subarray(j * hd, (j + 1) * hd), val = A.v.subarray(j * hd, (j + 1) * hd), ids = S.dati.ids;
  document.querySelectorAll('[data-k]').forEach(r => r.classList.toggle('sel', +r.dataset.k === j));
  const prod = A.q_r.map((x, i) => x * k[i]), som = prod.reduce((a, b) => a + b, 0);
  $('#coppia').innerHTML = `${tx(`<p>Confronto fra <code>${esc(vedi(nome(ids[d.pos])))}</code> e <code>${esc(vedi(nome(ids[j])))}</code> <span class="nota">(scegli un'altra riga nella tabella sopra)`, `<p>Comparison between <code>${esc(vedi(nome(ids[d.pos])))}</code> and <code>${esc(vedi(nome(ids[j])))}</code> <span class="nota">(choose another row in the table above)`)}</span></p>
    ${vet('s-k', `K = x · W<sub>K</sub>, ${tx(`${S.strutture[S.modello]?.qk_norm ? 'normalizzato, ' : ''}dopo RoPE`, `${S.strutture[S.modello]?.qk_norm ? 'normalized, ' : ''}after RoPE`)}`, tx('posizione ', 'position ') + j, 'k')}${vet('s-p', tx('Q × K, dimensione per dimensione', 'Q × K, dimension by dimension'), tx('somma ', 'sum ') + num(som))}
    <p class="mono">${num(som)} × ${num(d.scala, 4)} ${tx(`(cioè 1/`, `(that is 1/`)}${S.strutture[S.modello]?.scala ? num(1 / d.scala, 0) : '√' + num(1 / d.scala ** 2, 0)}) = ${num(som * d.scala)} → softmax → ${pct(A.pesi[d.pos * A.T + j])}</p>${vet('s-v', `V = x · W<sub>V</sub>`, tx('pesato ', 'weighted ') + pct(A.pesi[d.pos * A.T + j]), 'v')}`;
  striscia($('#s-k'), k); striscia($('#s-p'), prod); striscia($('#s-v'), val);
}

VISTE.blocco = async v => {
  const pos = posiz(), d = await carica(v, 'blocco', { layer: S.layer, pos }); if (!d) return;
  const c = S.dati.scheda, s = d.stadi, T = S.dati.ids.length;
  const st = (k, t, testo, res) => `<div class="stadio p-${{ attn: 'att', mlp: 'mlp', h: 'norm', h2: 'norm' }[k] || 'res'} ${res ? 'res' : ''}"><div class="testa"><b>${t}</b><span class="mono tenue">d=${c.d} · ${tx(`lunghezza ${num(s[k].norma, 1)}`, `length ${num(s[k].norma, 1)}`)}</span></div><canvas class="str" id="b-${k}"></canvas><p>${testo}</p>
    ${s[k].primi && !embedding() ? `<p class="nota">${tx(`Se il modello finisse qui: `, `If the model ended here: `)}${s[k].primi.map(([i, p]) => `<code>${esc(vedi(nome(i)))}</code> ${pct(p)}`).join(' · ')}</p>` : ''}${s[k].promossi && !embedding() ? `<p class="nota">${tx(`Spinge verso: `, `Pushes towards: `)}${gett(s[k].promossi)}</p>` : ''}</div>`;
  const gem = c.arch === 'gemma3' ? tx(', poi un\'altra RMSNorm', ', then another RMSNorm') : '';
  v.innerHTML = `<div class="testa">${tx(`<h2>Il loop del transformer</h2>`, `<h2>The transformer loop</h2>`)}${tx(`<button id="anima">Attraversa i layer`, `<button id="anima">Go through the layers`)}</button></div>
    <p>${embedding() ? tx(`Il vettore di ogni token passa attraverso ${c.L} blocchi uguali nella forma ma con pesi diversi. Il testo si legge una volta sola: non c'è un token nuovo da aggiungere.`, `The vector of each token goes through ${c.L} blocks with the same shape but different weights. The text is read only once: there is no new token to add.`) : tx(`Due cicli, uno dentro l'altro. Quello <b>interno</b> passa il vettore di ogni token attraverso ${c.L} blocchi uguali nella forma ma con pesi diversi. Quello <b>esterno</b> prende il token estratto, lo aggiunge al testo e ricomincia.`, `Two loops, one inside the other. The <b>inner</b> one takes the vector of each token through ${c.L} blocks with the same shape but different weights. The <b>outer</b> one takes the drawn token, adds it to the text and starts again.`)}</p>
    ${manLayer()}${tx(`<h3>Token seguito</h3>`, `<h3>Token followed</h3>`)}${scegliToken(pos)}<h3>${tx(`Dentro il layer ${d.layer}</h3><p class="nota">La colonna colorata è il residuo, che attraversa tutto il modello. Attention e MLP sono deviazioni: leggono il residuo e ci sommano qualcosa.`, `Inside layer ${d.layer}</h3><p class="nota">The colored column is the residual, which runs through the whole model. Attention and MLP are detours: they read the residual and add something to it.`)}</p><div class="flusso">
    ${st('x', tx('Residuo in ingresso', 'Incoming residual'), d.layer ? tx(`Quello che i ${d.layer} layer precedenti hanno scritto finora.`, `What the ${d.layer} previous layers have written so far.`) : tx('È l\'embedding: la riga del vocabolario che corrisponde a questo token. Non sa ancora nulla degli altri.', 'It is the embedding: the vocabulary row that matches this token. It knows nothing about the others yet.'), 1)}
    <div class="freccia">${tx(`↓ una copia va all'attention`, `↓ a copy goes to the attention`)}</div>
    ${st('h', 'RMSNorm', tx('Riporta il vettore a una scala standard, così i conti restano stabili.', 'Brings the vector back to a standard scale, so the computation stays stable.'))}
    ${st('attn', tx('Uscita dell\'attention', 'Attention output'), tx(`${c.H} head raccolgono informazioni dai token precedenti; W<sub>O</sub> le ricombina${gem}. <button class="link" data-vai="attention">Apri Q·K·V</button>`, `${c.H} heads gather information from the previous tokens; W<sub>O</sub> recombines it${gem}. <button class="link" data-vai="attention">Open Q·K·V</button>`))}
    <div class="freccia">${tx(`↓ + si somma al residuo, non lo sostituisce`, `↓ + is added to the residual, does not replace it`)}</div>
    ${st('meta', tx('Residuo dopo l\'attention', 'Residual after the attention'), tx('Il token ora contiene anche il contesto che ha raccolto.', 'The token now also contains the context it has gathered.'), 1)}
    <div class="freccia">${tx(`↓ una copia va ${c.esperti ? 'al router e agli esperti' : 'alla MLP'}`, `↓ a copy goes ${c.esperti ? 'to the router and the experts' : 'to the MLP'}`)}</div>
    ${st('h2', 'RMSNorm', tx('Di nuovo normalizzato.', 'Normalized again.'))}
    ${c.esperti ? st('mlp', tx('Uscita degli esperti', 'Experts output'), tx(`Il router sceglie ${c.attivi} esperti su ${c.esperti}, ognuno una piccola MLP da ${num(c.d, 0)} a ${num(c.d_ff, 0)} neuroni e ritorno; le uscite si sommano secondo i pesi del router. Lavora su ogni token da solo. <button class="link" data-vai="router">Apri il router</button>`, `The router picks ${c.attivi} of ${c.esperti} experts, each a small MLP from ${num(c.d, 0)} to ${num(c.d_ff, 0)} neurons and back; the outputs are summed by the router's weights. It works on each token separately. <button class="link" data-vai="router">Open the router</button>`)) : st('mlp', tx('Uscita della MLP', 'MLP output'), tx(`Da ${num(c.d, 0)} a ${num(c.d_ff, 0)} neuroni e ritorno${gem}: <code>W_down · (${c.attivazione}(W_gate·x) × W_up·x)</code>. Lavora su ogni token da solo. Il ${pct(d.accesi)} dei neuroni supera un decimo del più acceso.`, `From ${num(c.d, 0)} to ${num(c.d_ff, 0)} neurons and back${gem}: <code>W_down · (${c.attivazione}(W_gate·x) × W_up·x)</code>. It works on each token separately. ${pct(d.accesi)} of the neurons exceed a tenth of the most active one.`))}
    <details><summary>${tx(`I neuroni che pesano di più su questo token`, `The neurons that weigh the most on this token`)}</summary><table><thead><tr><th>${c.esperti ? tx('Esperto · neurone', 'Expert · neuron') : tx('Neurone', 'Neuron')}</th>${tx(`<th>Attivazione</th><th>Peso</th>`, `<th>Activation</th><th>Weight</th>`)}${embedding() ? '' : tx('<th>Spinge verso</th>', '<th>Pushes towards</th>')}</tr></thead><tbody>${d.neuroni.map(x => `<tr><td class="n">${x.i}</td><td class="n">${num(x.a)}</td><td class="n">${num(x.p)}</td>${embedding() ? '' : `<td>${gett(x.tok)}</td>`}</tr>`).join('')}</tbody></table></details>
    <div class="freccia">${tx(`↓ + si somma al residuo</div>`, `↓ + is added to the residual</div>`)}
    ${st('fuori', tx('Residuo in uscita', 'Outgoing residual'), d.layer < c.L - 1 ? tx(`Entra nel layer ${d.layer + 1}.`, `Enters layer ${d.layer + 1}.`) : embedding() ? tx('Era l\'ultimo layer: ora RMSNorm, poi un solo vettore per tutto il testo.', 'That was the last layer: now RMSNorm, then a single vector for the whole text.') : tx(`Era l'ultimo layer: ora RMSNorm e confronto con le ${num(c.V, 0)} righe del vocabolario danno i logit${c.legato ? ' (è la stessa matrice degli embedding)' : ''}.`, `That was the last layer: now RMSNorm and a comparison with the ${num(c.V, 0)} vocabulary rows give the logits${c.legato ? ' (it is the same matrix as the embeddings)' : ''}.`), 1)}</div>
    ${embedding() ? '' : `<h3>${tx(`Il ciclo esterno e la KV cache</h3>
    <p>Le K e le V dei token già letti non cambiano più, perché nessun token vede il futuro. Quindi si conservano: al primo giro il modello legge ${T} token insieme, poi solo quello nuovo. Qui la cache pesa 2 × ${c.L} layer × ${c.Hkv} head × ${c.hd} × ${T} token × 4 byte = <b>${num(2 * c.L * c.Hkv * c.hd * T * 4 / 1e6, 1)} MB</b>, e cresce a ogni token.</p>`, `The outer loop and the KV cache</h3>
    <p>The Ks and Vs of tokens already read never change again, because no token sees the future. So they are kept: on the first pass the model reads ${T} tokens together, then only the new one. Here the cache takes 2 × ${c.L} layers × ${c.Hkv} heads × ${c.hd} × ${T} tokens × 4 bytes = <b>${num(2 * c.L * c.Hkv * c.hd * T * 4 / 1e6, 1)} MB</b>, and it grows with every token.</p>`)}`}
    ${codice('avanti')}${codice('layer')}`;
  for (const k in s) striscia($('#b-' + k), vettore(s[k].v));
};
function anima() {
  if (animazione) { clearInterval(animazione); animazione = null; $('#anima').textContent = tx('Attraversa i layer', 'Go through the layers'); return; }
  S.layer = 0;
  const passo = async () => {
    await VISTE.blocco($('#vista')); if (!animazione) return;
    $('#anima').textContent = tx('Ferma', 'Stop');
    if (++S.layer >= S.dati.scheda.L) { S.layer = S.dati.scheda.L - 1; clearInterval(animazione); animazione = null; $('#anima').textContent = tx('Attraversa i layer', 'Go through the layers'); }
  };
  animazione = setInterval(passo, 1100); passo();
}

VISTE.esperimenti = v => {
  const d = S.dati, c = d.scheda, on = k => S.spenti.has(k) ? 'off' : '';
  let conf = tx('<p class="nota">Spegni qualcosa per vedere il confronto.</p>', '<p class="nota">Switch something off to see the comparison.</p>');
  if (d.base) {
    const a = filtra(d.base, { ...BASE, min_p: 0 }, []), b = filtra(d.logit, { ...BASE, min_p: 0 }, []), dopo = new Map([...b.ord].map((i, j) => [i, j]));
    let kl = 0; a.ord.forEach((i, j) => { if (a.p[j] > 1e-12) kl += a.p[j] * Math.log(a.p[j] / Math.max(b.p[dopo.get(i)], 1e-12)); });
    conf = `<table><thead><tr><th>Token</th>${tx(`<th>Intero</th><th>Modificato</th><th>Posto dopo</th>`, `<th>Intact</th><th>Modified</th><th>Rank after</th>`)}</tr></thead><tbody>${[...a.ord].slice(0, 10).map((i, j) => `<tr><td class="tok">${esc(vedi(nome(i)))}</td><td class="n">${pct(a.p[j])}</td><td class="n">${pct(b.p[dopo.get(i)])}</td><td class="n">${posto(dopo.get(i) + 1)}</td></tr>`).join('')}</tbody></table>
      <p>${tx(`Ora il primo è <code>${esc(vedi(nome(b.ord[0])))}</code> (${pct(b.p[0])}). Distanza fra le due distribuzioni (KL): <b>${num(kl, 3)}</b>; zero vuol dire nessun effetto.`, `The top token is now <code>${esc(vedi(nome(b.ord[0])))}</code> (${pct(b.p[0])}). Distance between the two distributions (KL): <b>${num(kl, 3)}</b>; zero means no effect.`)}</p>`;
  }
  v.innerHTML = `${tx(`<h2>Spegni pezzi del modello</h2><p>Azzera l'uscita di una head, di tutta l'attention o della MLP di un layer e guarda come cambia la previsione. È così che si scopre a che cosa serve un componente. Una head può contare molto in una frase e niente in un'altra.`, `<h2>Switch off parts of the model</h2><p>Zero out the output of a head, of the whole attention or of a layer's MLP and see how the prediction changes. This is how you find out what a component is for. A head can matter a lot in one sentence and not at all in another.`)}</p>
    <div class="due"><div class="scx"><table class="abl"><thead><tr><th></th><th></th><th></th><th colspan="${c.H}">Head</th></tr></thead><tbody>${Array.from({ length: c.L }, (_, l) => `<tr><th>${l}</th><td class="l"><button class="p-att ${on(l + '.attn')}" data-spegni="${l}.attn" aria-label="attention layer ${l}">Attn</button></td><td class="l"><button class="p-mlp ${on(l + '.mlp')}" data-spegni="${l}.mlp" aria-label="${c.esperti ? tx('esperti', 'experts') : 'MLP'} layer ${l}">${c.esperti ? tx('Esp', 'Exp') : 'MLP'}</button></td>${Array.from({ length: c.H }, (_, h) => `<td><button class="${on(`${l}.h${h}`)}" data-spegni="${l}.h${h}" aria-label="head ${h} layer ${l}">${h}</button></td>`).join('')}</tr>`).join('')}</tbody></table></div>
    <div><h3 style="margin-top:0">${tx(`Effetto sul prossimo token</h3><p class="nota">Temperatura 1, nessun filtro.`, `Effect on the next token</h3><p class="nota">Temperature 1, no filters.`)}</p>${conf}</div></div>`;
};

/* ---------- decision models: a text, a question, some options ---------- */
const TIPI_D = { choice: [tx('Scegli fra opzioni', 'Choose among options'), tx('Una per riga. Dopo i due punti puoi spiegare che cosa significa.', 'One per line. After the colon you can explain what it means.')], noul: [tx('Vero o falso', 'True or false'), ''], score: [tx('Dai un voto', 'Give a score'), tx('Un livello per riga, dal più basso al più alto.', 'One level per line, from lowest to highest.')] };
S.dec = { tipo: 'choice', testo: tx('Ho controllato l\'estratto conto: a ottobre mi avete addebitato due volte l\'abbonamento. Non ho cambiato piano.', 'I checked my bank statement: in October you charged me twice for the subscription. I did not change plan.'),
  choice: { domanda: tx('Qual è il motivo del messaggio?', 'What is the reason for the message?'), opzioni: tx('Doppio addebito: il cliente ha pagato più di una volta\nDisdetta: vuole chiudere l\'abbonamento\nCarta rifiutata: il pagamento non è riuscito\nAltro', 'Double charge: the customer paid more than once\nCancellation: wants to close the subscription\nCard declined: the payment did not go through\nOther') },
  noul: { domanda: tx('Il cliente chiede in modo esplicito un rimborso?', 'Does the customer explicitly ask for a refund?'), opzioni: '' }, score: { domanda: tx('Quanto è urgente la richiesta?', 'How urgent is the request?'), opzioni: tx('Per niente\nUn po\'\nMolto', 'Not at all\nSomewhat\nVery') } };
const chiaveDec = () => JSON.stringify([S.modello, S.dec.tipo, S.dec.testo, S.dec[S.dec.tipo]]);
VISTE.decisione = v => {
  const x = S.dec, q = x[x.tipo], [, aiuto] = TIPI_D[x.tipo];
  v.innerHTML = `${tx(`<h2>Fai decidere il modello</h2><p>Questo modello non scrive: legge una volta sola il testo, la domanda e le opzioni, e dà una probabilità a ciascuna. Cambia qualcosa e guarda come si spostano.`, `<h2>Let the model decide</h2><p>This model does not write: it reads the text, the question and the options just once, and gives a probability to each option. Change something and see how they shift.`)}</p>
    <div class="due"><div><label for="d-testo">${tx(`<b>Testo da giudicare</b>`, `<b>Text to judge</b>`)}</label><textarea id="d-testo" data-d="testo" rows="4">${esc(x.testo)}</textarea>
      <div class="riga" role="group" ${tx(`aria-label="Tipo di domanda"`, `aria-label="Question type"`)} style="margin:12px 0">${Object.entries(TIPI_D).map(([k, [t]]) => `<button data-tipo-d="${k}" aria-pressed="${k === x.tipo}" class="${k === x.tipo ? 'primo' : ''}">${t}</button>`).join('')}</div>
      <label for="d-domanda">${tx(`<b>Domanda</b>`, `<b>Question</b>`)}</label><textarea id="d-domanda" data-d="domanda" rows="2">${esc(q.domanda)}</textarea>
      ${aiuto ? `<label for="d-opzioni"><b>${x.tipo === 'score' ? tx('Livelli', 'Levels') : tx('Opzioni', 'Options')}</b> <span class="nota">${aiuto}</span></label><textarea id="d-opzioni" data-d="opzioni" rows="5">${esc(q.opzioni)}</textarea>` : ''}</div>
    <div id="esito-d" aria-live="polite"></div></div>`;
  mostraDec(); if (x.di !== chiaveDec()) decidi();
};
function mostraDec() { // touches only the result: the boxes stay still while typing
  const el = $('#esito-d'), x = S.dec, e = x.esito; if (!el) return;
  if (x.errore) { el.innerHTML = `<p class="avviso">${esc(x.errore)}</p>`; return; }
  if (!e || x.di !== chiaveDec()) { el.innerHTML = tx('<p class="nota">Calcolo…</p>', '<p class="nota">Computing…</p>'); return; }
  const [primo, p] = e.opzioni.reduce((a, b) => b[1] > a[1] ? b : a), voto = x.tipo === 'score';
  el.innerHTML = `<div class="p-usc"><span class="nota">${voto ? tx('Il voto del modello', 'The model\'s score') : tx('Il modello sceglie', 'The model chooses')}</span><div class="grosso">${voto ? `${num(e.punteggio, 2)} <span ${tx(`class="tenue">su ${e.opzioni.length - 1}`, `class="tenue">out of ${e.opzioni.length - 1}`)}</span>` : `${esc(primo)} <span class="tenue">${pct(p)}</span>`}</div>
    ${e.opzioni.map(([n, q], i) => `<div class="scelta-d"><div class="testa"><span>${voto ? `<span class="mono tenue">${i}</span> ` : ''}${esc(n)}</span><span class="mono">${pct(q)}</span></div><div class="barra"><i style="width:${q * 100}%"></i></div></div>`).join('')}
    ${voto ? tx('<p class="nota">Il voto è la media dei livelli (il primo vale 0), pesata con le probabilità.</p>', '<p class="nota">The score is the average of the levels (the first counts as 0), weighted by their probabilities.</p>') : ''}
    ${e.confidenza == null ? '' : `<p>${tx(`Concentrazione: <b>${pct(e.confidenza)}</b> <span class="nota">Alta se la probabilità sta quasi tutta su un'opzione. Non dice se la risposta è giusta.`, `Concentration: <b>${pct(e.confidenza)}</b> <span class="nota">High when almost all the probability is on one option. It does not say whether the answer is right.`)}</span></p>`}
    <p class="nota">${tx(`Token letti: ${num(e.letti, 0)} · token scritti: ${num(e.scritti, 0)} · ${num(e.ms, 0)} ms. ${e.letti ? 'I token letti comprendono le istruzioni che Ollama aggiunge al tuo testo.' : ''}`, `Tokens read: ${num(e.letti, 0)} · tokens written: ${num(e.scritti, 0)} · ${num(e.ms, 0)} ms. ${e.letti ? 'Tokens read include the instructions Ollama adds to your text.' : ''}`)}</p></div>`;
}
async function decidi() {
  const x = S.dec, di = x.di = chiaveDec(); x.esito = x.errore = null; mostraDec();
  let esito = null, errore = null;
  try { esito = await api('decidi', { modello: S.modello, tipo: x.tipo, testo: x.testo, ...x[x.tipo] }); } catch (e) { errore = e.message; }
  if (x.di !== di || chiaveDec() !== di) return; // outdated by an edit
  x.esito = esito; x.errore = errore; mostraDec();
}

/* ---------- embedding models: similar texts, nearby vectors ---------- */
S.som = { testo: tx('Come faccio a riavere i miei soldi?', 'How do I get my money back?'), altri: tx('Per ottenere un rimborso compila il modulo entro 30 giorni\nIl negozio è aperto dalle 9 alle 18\nLa consegna richiede due giorni lavorativi\nI gatti dormono fino a sedici ore al giorno', 'To obtain a refund, fill in the form within 30 days\nThe shop is open from 9 to 18\nDelivery takes two working days\nCats sleep up to sixteen hours a day') };
const chiaveSom = () => JSON.stringify([S.modello, S.som.testo, S.som.altri]);
VISTE.somiglianza = v => {
  const x = S.som;
  v.innerHTML = `${tx(`<h2>Trova i testi che si somigliano</h2><p>Il modello trasforma ogni testo in un vettore. Testi con un significato vicino danno vettori che puntano quasi nella stessa direzione, <b>anche se non hanno parole in comune</b>. È così che funziona la ricerca per significato.`, `<h2>Find texts that are alike</h2><p>The model turns each text into a vector. Texts with a close meaning give vectors that point almost in the same direction, <b>even if they share no words</b>. This is how search by meaning works.`)}</p>
    <div class="due"><div><label for="so-testo">${tx(`<b>Testo di partenza</b>`, `<b>Starting text</b>`)}</label><textarea id="so-testo" data-so="testo" rows="2">${esc(x.testo)}</textarea>
      <label for="so-altri">${tx(`<b>Testi da confrontare</b> <span class="nota">Uno per riga.`, `<b>Texts to compare</b> <span class="nota">One per line.`)}</span></label><textarea id="so-altri" data-so="altri" rows="7">${esc(x.altri)}</textarea></div>
    <div id="esito-so" aria-live="polite"></div></div>`;
  mostraSom(); if (x.di !== chiaveSom()) somiglia();
};
function mostraSom() {
  const el = $('#esito-so'), x = S.som, e = x.esito; if (!el) return;
  if (x.errore) { el.innerHTML = `<p class="avviso">${esc(x.errore)}</p>`; return; }
  if (!e || x.di !== chiaveSom()) { el.innerHTML = tx('<p class="nota">Calcolo…</p>', '<p class="nota">Computing…</p>'); return; }
  el.innerHTML = `<div class="p-usc"><span class="nota">${tx(`Dal più simile al meno simile`, `From most to least similar`)}</span>
    ${e.testi.map(([t, c]) => `<div class="scelta-d"><div class="testa" style="flex-wrap:nowrap"><span>${esc(t)}</span><span class="mono">${num(c, 3)}</span></div><div class="barra"><i style="width:${Math.max(0, c) * 100}%"></i></div></div>`).join('')}
    <p class="nota">${tx(`Il numero è la somiglianza del coseno: 1 vuol dire stessa direzione, 0 nessuna relazione. Conta l'ordine più del valore, e i valori di modelli diversi non si confrontano.`, `The number is the cosine similarity: 1 means same direction, 0 no relation. The order matters more than the value, and values from different models are not comparable.`)}</p>
    <p class="nota">${tx(`Il testo di partenza è diventato ${num(e.numeri, 0)} numeri: `, `The starting text became ${num(e.numeri, 0)} numbers: `)}<span class="mono">${e.inizio.map(n => num(n, 3)).join(' · ')} …</span></p>
    <p class="nota">${tx(`Token letti: ${num(e.letti, 0)} · ${num(e.ms, 0)} ms, con Ollama. I testi entrano così come sono. Se l'ordine ti sembra sbagliato, può essere la lingua: alcuni modelli, come nomic-embed-text v1.5, conoscono bene solo l'inglese. Altri rendono meglio con un prefisso, indicato nella loro pagina.`, `Tokens read: ${num(e.letti, 0)} · ${num(e.ms, 0)} ms, with Ollama. Texts go in as they are. If the order looks wrong, it may be the language: some models, such as nomic-embed-text v1.5, know only English well. Others work better with a prefix, given on their page.`)}</p></div>`;
}
async function somiglia() {
  const x = S.som, di = x.di = chiaveSom(); x.esito = x.errore = null; mostraSom();
  let esito = null, errore = null;
  try { esito = await api('somiglia', { modello: S.modello, testo: x.testo, altri: x.altri }); } catch (e) { errore = e.message; }
  if (x.di !== di || chiaveSom() !== di) return; // outdated by an edit
  x.esito = esito; x.errore = errore; mostraSom();
}

const FATTI = [[tx('Umberto Eco è nato ad Alessandria nel ', 'Umberto Eco was born in Alessandria, Italy, in '), '1932'], [tx('La capitale dell\'Australia è', 'The capital of Australia is'), ' Canberra'], [tx('Ermenegildo Brustolazzi è nato a Frascati nel ', 'Ermenegildo Brustolazzi was born in Frascati, Italy, in '), '1932']];
S.sonde = FATTI.map(([inizio, atteso]) => ({ inizio, atteso }));
VISTE.conoscenza = v => {
  v.innerHTML = `${tx(`<h2>Che cosa sa il modello</h2>
    <p>Un modello non consulta un archivio: i fatti sono sparsi nei pesi. Scrivi l'inizio di una frase e <b>il modello la completa con quello che ha imparato in addestramento</b>. Se un fatto è stato imparato bene, la probabilità si concentra su una sola risposta.</p>`, `<h2>What the model knows</h2>
    <p>A model does not look things up in an archive: facts are spread across its weights. Write the beginning of a sentence and <b>the model completes it with what it learned during training</b>. If a fact was learned well, the probability concentrates on a single answer.</p>`)}
    <p class="nota">${tx(`Una data o una parola può essere fatta di più token (1, 9, 3, 2): qui vengono uniti, e la percentuale vale per la risposta intera.`, `A date or a word can be made of several tokens (1, 9, 3, 2): here they are joined, and the percentage refers to the whole answer.`)}</p>
    ${piuGrandi()}
    <p>${tx(`Se aggiungi il seguito che ti aspetti, vedi anche quanto se lo aspetta il modello, un token alla volta.`, `If you add the continuation you expect, you also see how much the model expects it, one token at a time.`)}</p>
    <p class="nota">${tx(`Probabilità alta vuol dire sicuro, non vero: un modello può essere sicuro di un errore. Per questo il terzo esempio usa una persona inventata: confronta quanto è incerto lì. Il testo entra senza marcatori di chat.`, `High probability means confident, not true: a model can be confident about a mistake. That is why the third example uses an invented person: compare how uncertain it is there. The text goes in without chat markers.`)}</p>
    ${S.sonde.map((x, i) => `<div class="es"><div class="riga"><input type="text" data-si="${i}" value="${esc(x.inizio)}" ${tx(`placeholder="Inizio della frase"`, `placeholder="Beginning of the sentence"`)} style="flex:3;min-width:220px" ${tx(`aria-label="Inizio"`, `aria-label="Beginning"`)}><input type="text" data-sa="${i}" value="${esc(x.atteso)}" ${tx(`placeholder="Seguito atteso (facoltativo)"`, `placeholder="Expected continuation (optional)"`)} style="flex:1;min-width:110px" ${tx(`aria-label="Seguito atteso, facoltativo"`, `aria-label="Expected continuation, optional"`)}></div><div data-esito="${i}" aria-live="polite"></div></div>`).join('')}
    <div class="riga"><button id="sonda-nuova">${tx(`Aggiungi una riga`, `Add a row`)}</button></div>`;
  S.sonde.forEach((x, i) => { mostraSonda(i); if (!occupato && S.modello && x.di !== chiaveSonda(x)) sonda(i); });
};
function piuGrandi() { // small models know few facts: suggests the larger ones already installed
  const gb = S.modelli.find(m => m.nome === S.modello)?.gb, l = S.modelli.filter(m => !m.embedding && m.gb > gb).sort((a, b) => a.gb - b.gb).slice(0, 3);
  return l.length ? `<div class="riga"><span class="nota">${tx(`Un modello più grande ricorda più fatti. Prova le stesse frasi con:`, `A larger model remembers more facts. Try the same sentences with:`)}</span>${l.map(m => `<button data-usa="${esc(m.nome)}">${esc(m.nome)}</button>`).join('')}</div>` : '';
}
const chiaveSonda = x => JSON.stringify([S.modello, [...S.spenti], x.inizio, x.atteso]);
function mostraSonda(i) { // touches only the result: the boxes stay still while typing
  const el = $(`[data-esito="${i}"]`), x = S.sonde[i]; if (!el) return;
  el.innerHTML = esitoSonda(x, i);
  x.esito?.token.forEach((t, k) => { const c = $(`[data-strada="${i},${k}"]`); if (c) striscia(c, t.strada, 1); });
}
function esitoSonda(x, i) {
  if (x.errore) return `<p class="avviso">${esc(x.errore)}</p>`;
  if (!x.inizio) return tx('<p class="nota">Scrivi un inizio per vedere come lo completa il modello.</p>', '<p class="nota">Write a beginning to see how the model completes it.</p>');
  if (!x.esito) return tx('<p class="nota">Calcolo…</p>', '<p class="nota">Computing…</p>');
  const t = x.esito.token, noto = t.every(y => y.p != null), tot = t.reduce((a, y) => a * (y.p ?? 0), 1);
  if (!x.esito.parole.length) return tx('<p class="nota">Il modello considera finito il testo.</p>', '<p class="nota">The model considers the text finished.</p>');
  const [[primo, pp], ...altri] = x.esito.parole, bello = s => esc(vedi(s.trim() || s));
  return `<div class="prox p-usc"><div><span class="nota">${tx(`Il modello risponde`, `The model answers`)}</span><div class="grosso">${bello(primo)} <span class="tenue">${pct(pp)}</span></div>
    <p class="frase">${esc(x.inizio)}<b class="eti">${esc(primo)}</b>${esc(x.esito.frase.trimEnd())}</p>${pp < .5 ? tx('<p class="nota">È incerto: anche la risposta migliore ha meno di una probabilità su due. Può essere sbagliata.</p>', '<p class="nota">It is uncertain: even the best answer has less than a one-in-two chance. It may be wrong.</p>') : ''}</div>
    <div><span class="nota">${tx(`Le altre risposte più probabili`, `The other most likely answers`)}</span>${altri.map(([a, p]) => `<div class="alt"><code>${bello(a)}</code><div class="barra"><i style="width:${p * 100}%"></i></div><span class="mono">${pct(p)}</span></div>`).join('')}</div></div>
    ${t.length ? `<p>${tx(`Probabilità del seguito atteso: `, `Probability of the expected continuation: `)}<b>${noto ? pct(tot) : tx('non misurabile, fuori dai primi 20', 'not measurable, outside the top 20')}</b></p><div class="scx"><table><thead><tr>${tx(`<th>Token atteso</th><th>Prob.</th><th>Posto</th><th>Le prime scelte del modello</th>`, `<th>Expected token</th><th>Prob.</th><th>Rank</th><th>The model's top choices</th>`)}${t[0].strada ? tx('<th style="width:170px">Quando emerge, dal primo all\'ultimo layer</th>', '<th style="width:170px">When it emerges, from first to last layer</th>') : ''}</tr></thead><tbody>
    ${t.map((y, k) => `<tr><td class="tok">${esc(vedi(y.t))}</td><td class="n">${pct(y.p)}</td><td class="n">${y.rango ? posto(y.rango) : '>20'}</td><td>${y.primi.map(([a, p]) => `<code>${esc(vedi(a))}</code> ${pct(p)}`).join(' ')}</td>${y.strada ? `<td><canvas class="str" data-strada="${i},${k}"></canvas></td>` : ''}</tr>`).join('')}</tbody></table></div>` : ''}`;
}
async function sonda(i) {
  const x = S.sonde[i], di = x.di = chiaveSonda(x); // if the key changes, the answer is outdated
  x.errore = null;
  if (!x.inizio) { x.esito = null; return mostraSonda(i); }
  let esito = null, errore = null;
  try { esito = await api('sonda', { modello: S.modello, raggi: S.raggi, spenti: [...S.spenti], inizio: x.inizio, atteso: x.atteso }); }
  catch (e) { errore = e.message; }
  if (x.di !== di || chiaveSonda(x) !== di) return;
  x.esito = esito; x.errore = errore; mostraSonda(i);
}
function scriviSonda(i, campo, testo) {
  const x = S.sonde[i]; x[campo] = testo;
  clearTimeout(x.timer); x.timer = setTimeout(() => sonda(i), 400);
}

/* ---------- engine efficiency ---------- */
S.misure = []; S.misuro = '';
VISTE.efficienza = v => {
  const mx = k => Math.max(...S.misure.map(m => m[k])), barra = (m, k, p) => `<td class="n">${num(m[k], m[k] < 100 ? 1 : 0)}</td><td style="width:16%"><div class="barra p-${p}"><i style="width:${m[k] / mx(k) * 100}%"></i></div></td>`;
  const c = S.misure.find(m => m.nome === S.modello && m.senza_cache), o = S.misure.find(m => m.nome === S.modello && !m.raggi);
  v.innerHTML = `${tx(`<h2>Quanto è efficiente il motore</h2>
    <p>Il motore di inferenza è il programma che fa i conti del modello. Lavora in due fasi molto diverse:</p>`, `<h2>How efficient the engine is</h2>
    <p>The inference engine is the program that does the model's computations. It works in two very different phases:</p>`)}
    <div class="due"><div class="stadio p-tok" style="margin-left:0">${tx(`<b>Lettura (prefill)</b><p>Tutti i token del testo passano insieme nei layer: tanti conti in parallelo, quindi molti token al secondo. Decide quanto aspetti la prima parola.`, `<b>Reading (prefill)</b><p>All the tokens of the text go through the layers together: a lot of computation in parallel, so many tokens per second. It decides how long you wait for the first word.`)}</p></div>
    <div class="stadio p-usc" style="margin-left:0">${tx(`<b>Scrittura (decode)</b><p>Un token alla volta, perché ognuno dipende da quello prima. A ogni giro si usano di nuovo tutti i pesi: per questo è molto più lenta. Decide quanto scorre veloce la risposta.`, `<b>Writing (decode)</b><p>One token at a time, because each depends on the one before. Every pass uses all the weights again: that is why it is much slower. It decides how fast the answer flows.`)}</p></div></div>
    <div class="riga" style="margin:16px 0"><button class="primo" id="misura" ${S.misuro || !S.modello ? 'disabled' : ''}${tx(`>Misura ${esc(S.modello || '')}`, `>Measure ${esc(S.modello || '')}`)}</button><span class="nota" role="status">${esc(S.misuro) || (S.raggi ? tx('Prova lo stesso modello sui due motori: LLM Anatomy e Ollama.', 'Tests the same model on both engines: LLM Anatomy and Ollama.') : tx('Per confrontare più modelli, cambiali in alto e ripeti: i risultati restano qui.', 'To compare several models, change model at the top and repeat: the results stay here.'))}</span></div>
    ${S.misure.length ? `<div class="scx"><table><thead><tr>${tx(`<th>Modello</th><th>Motore</th><th colspan="2">Lettura, token/s</th><th colspan="2">Scrittura, token/s</th><th>Attesa prima parola</th><th>RAM</th><th title="Velocità di scrittura divisa per la RAM occupata">Token/s per GB</th>`, `<th>Model</th><th>Engine</th><th colspan="2">Reading, tokens/s</th><th colspan="2">Writing, tokens/s</th><th>Wait for first word</th><th>RAM</th><th title="Writing speed divided by the RAM used">Tokens/s per GB</th>`)}</tr></thead><tbody>
    ${S.misure.map(m => `<tr><td><b>${esc(m.nome)}</b></td><td>${m.raggi ? 'LLM Anatomy (NumPy, CPU)' : 'Ollama' + (m.gpu ? ' (GPU)' : ' (CPU)')}</td>${barra(m, 'leggi', 'tok')}${barra(m, 'scrivi', 'usc')}<td class="n">${num(m.attesa, 0)} ms</td><td class="n">${GB(m.ram)}</td><td class="n">${m.ram ? num(m.scrivi / (m.ram / 1e9), 1) : '–'}</td></tr>`).join('')}</tbody></table></div>
    <p class="nota">${tx(`Stesso testo per tutti: circa 400 token letti e fino a 64 scritti, a temperatura 0. Il caricamento del modello è escluso. Le barre confrontano le righe della stessa colonna. I valori cambiano un po' a ogni prova, anche per gli altri programmi aperti.`, `Same text for all: about 400 tokens read and up to 64 written, at temperature 0. Model loading is excluded. The bars compare the rows of the same column. Values change a little with every run, also because of other open programs.`)}</p>` : ''}
    ${S.misure.length ? graficoPrefill() : ''}
    ${c ? tx(`<h3>Quanto fa risparmiare la KV cache</h3><p>Con la cache il motore di LLM Anatomy scrive <b>${num(c.scrivi, 1)} token/s</b>. Senza, dovrebbe rileggere tutti i ${num(c.letti + c.scritti, 0)} token ogni volta e scenderebbe a <b>${num(c.senza_cache, 1)} token/s</b>: ${num(c.scrivi / c.senza_cache, 1)} volte più lento, e peggio a ogni token in più.</p>`, `<h3>How much the KV cache saves</h3><p>With the cache the LLM Anatomy engine writes <b>${num(c.scrivi, 1)} tokens/s</b>. Without it, it would have to reread all ${num(c.letti + c.scritti, 0)} tokens every time and would drop to <b>${num(c.senza_cache, 1)} tokens/s</b>: ${num(c.scrivi / c.senza_cache, 1)} times slower, and worse with every extra token.</p>`) : ''}
    ${c && o ? tx(`<h3>Perché Ollama è diverso</h3><p>I conti del transformer sono gli stessi. Ollama li fa ${o.gpu ? 'sulla GPU, ' : ''}con codice ottimizzato e con i pesi quantizzati, cioè scritti con pochi bit. LLM Anatomy usa NumPy sulla CPU e pesi a 32 bit, per restare leggibile. Su questo modello Ollama legge ${num(o.leggi / c.leggi, 1)} volte e scrive ${num(o.scrivi / c.scrivi, 1)} volte la velocità di LLM Anatomy, con ${GB(o.ram)} di RAM contro ${GB(c.ram)}.</p><p class="nota">La RAM di Ollama comprende la KV cache, che viene riservata subito per tutto il contesto previsto. LLM Anatomy invece la fa crescere a ogni token. Per questo un modello piccolo può occupare in Ollama molto più del suo file.</p>`, `<h3>Why Ollama is different</h3><p>The transformer computations are the same. Ollama does them ${o.gpu ? 'on the GPU, ' : ''}with optimized code and with quantized weights, that is, written with few bits. LLM Anatomy uses NumPy on the CPU and 32-bit weights, to stay readable. On this model Ollama reads at ${num(o.leggi / c.leggi, 1)} times and writes at ${num(o.scrivi / c.scrivi, 1)} times the speed of LLM Anatomy, with ${GB(o.ram)} of RAM against ${GB(c.ram)}.</p><p class="nota">Ollama's RAM includes the KV cache, which is reserved right away for the whole expected context. LLM Anatomy instead grows it with every token. That is why a small model can take up much more in Ollama than its file.</p>`) : ''}`;
};
const nomeMotore = m => `${m.nome} · ${m.raggi ? 'LLM Anatomy' : 'Ollama'}`;
function graficoPrefill() { // wait for the first word as the text grows: one line per model and engine
  const M = S.misure, W = 860, H = 320, sx = 62, dx = 200, su = 14, giu = 44;
  const passo = x => { const b = 10 ** Math.floor(Math.log10(x)); return [1, 2, 5, 10].map(k => k * b).find(k => k >= x); };
  const tetto = Math.max(...M.flatMap(m => m.punti.map(p => p[1]))), py = passo(tetto / 5), my = Math.ceil(tetto / py) * py;
  const mxx = Math.ceil(Math.max(...M.flatMap(m => m.punti.map(p => p[0]))) / 200) * 200;
  const X = t => sx + t / mxx * (W - sx - dx), Y = ms => H - giu - ms / my * (H - su - giu);
  const griglia = Array.from({ length: Math.round(my / py) + 1 }, (_, i) => i * py).map(y => `<line class="gr" x1="${sx}" x2="${W - dx}" y1="${Y(y)}" y2="${Y(y)}"/><text x="${sx - 8}" y="${Y(y) + 4}" text-anchor="end">${num(y, 0)}</text>`).join('')
    + Array.from({ length: mxx / 200 + 1 }, (_, i) => i * 200).map(x => `<text x="${X(x)}" y="${H - giu + 18}" text-anchor="middle">${num(x, 0)}</text>`).join('');
  const linee = M.map(m => `<g style="--c:var(--s${m.col})"><polyline points="${m.punti.map(p => X(p[0]) + ',' + Y(p[1])).join(' ')}"/>${m.punti.map(p => `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="4.5"/>`).join('')}</g>`).join('');
  // names at the end of the lines, spaced so they do not overlap
  const fine = M.map(m => ({ m, y: Y(m.punti.at(-1)[1]) })).sort((a, b) => b.y - a.y);
  fine.forEach((f, i) => { f.t = i ? Math.min(f.y, fine[i - 1].t - 15) : f.y; });
  const nomi = fine.map(({ m, y, t }) => { const x = X(m.punti.at(-1)[0]); return `<line class="gu" x1="${x + 7}" y1="${y}" x2="${x + 18}" y2="${t}"/><text class="no" x="${x + 21}" y="${t + 4}">${esc(nomeMotore(m).length > 27 ? nomeMotore(m).slice(0, 26) + '…' : nomeMotore(m))}</text>`; }).join('');
  const centri = M[0].punti.map((_, i) => X(M.reduce((a, m) => a + m.punti[i][0], 0) / M.length));
  const fasce = centri.map((c, i) => { const a = i ? (centri[i - 1] + c) / 2 : sx, b = i < centri.length - 1 ? (c + centri[i + 1]) / 2 : W - dx + 10;
    return `<g class="fa" tabindex="0" data-fascia="${i}" ${tx(`aria-label="Valori a circa ${num(M[0].punti[i][0], 0)} token"`, `aria-label="Values at about ${num(M[0].punti[i][0], 0)} tokens"`)}><line x1="${c}" x2="${c}" y1="${su}" y2="${H - giu}"/><rect x="${a}" y="${su}" width="${b - a}" height="${H - su - giu}"/></g>`; }).join('');
  const q = M.filter(m => m.nome === S.modello), cresce = q.map(m => { const [a, b] = [m.punti[0], m.punti.at(-1)]; const x = num(b[0] / a[0], 1), y = num(b[1] / a[1], 1), con = m.raggi ? 'LLM Anatomy' : 'Ollama'; return tx(`con ${con} il testo diventa ${x} volte più lungo e l'attesa ${y} volte`, `with ${con} the text becomes ${x} times longer and the wait ${y} times longer`); });
  return `${tx(`<h3>Prefill: quanto aspetti se il testo si allunga</h3><p>Millisecondi per leggere tutto il testo, prima che esca la prima parola. Più la linea è bassa e piatta, meglio è.`, `<h3>Prefill: how long you wait as the text gets longer</h3><p>Milliseconds to read the whole text, before the first word comes out. The lower and flatter the line, the better.`)}</p>
    <div class="legenda">${M.map(m => `<span><i style="background:var(--s${m.col})"></i>${esc(nomeMotore(m))}</span>`).join('')}</div>
    <div class="scx"><svg class="grafico" viewBox="0 0 ${W} ${H}" role="group" ${tx(`aria-label="Attesa della prima parola in millisecondi secondo i token letti"`, `aria-label="Wait for the first word in milliseconds by tokens read"`)}>${griglia}<text x="${(sx + W - dx) / 2}" y="${H - 6}" text-anchor="middle"${tx(`>token letti</text>`, `>tokens read</text>`)}<text x="14" y="${(H - giu + su) / 2}" text-anchor="middle" transform="rotate(-90 14 ${(H - giu + su) / 2})"${tx(`>attesa, ms</text>`, `>wait, ms</text>`)}${fasce}${linee}${nomi}</svg></div>
    ${cresce.length ? `${tx(`<p>Per <b>${esc(S.modello)}</b>: `, `<p>For <b>${esc(S.modello)}</b>: `)}${cresce.join('; ')}.</p>` : ''}
    <p class="nota">${tx(`Ogni punto è la mediana di tre prove. Lo stesso testo può dare un numero di token diverso, perché ogni famiglia di modelli lo spezza a modo suo. Una parte del tempo è fissa e pesa di più sui testi corti. Il resto dipende dal tipo di attention: quella completa confronta ogni token con tutti quelli prima, quindi il suo costo cresce più in fretta del testo; quella a finestra e quella lineare crescono in proporzione. Il tipo di ogni layer è nella scheda <button class="link" data-vai="mappa">Architettura</button>.`, `Each point is the median of three runs. The same text can give a different number of tokens, because each family of models splits it in its own way. Part of the time is fixed and weighs more on short texts. The rest depends on the type of attention: full attention compares each token with all the earlier ones, so its cost grows faster than the text; sliding-window and linear attention grow in proportion. The type of each layer is in the <button class="link" data-vai="mappa">Architecture</button> tab.`)}</p>
    <details><summary>${tx(`I numeri del grafico</summary><div class="scx"><table><thead><tr><th>Modello e motore</th>`, `The numbers behind the chart</summary><div class="scx"><table><thead><tr><th>Model and engine</th>`)}${M[0].punti.map((_, i) => tx(`<th>Prova ${i + 1}</th>`, `<th>Test ${i + 1}</th>`)).join('')}</tr></thead><tbody>${M.map(m => `<tr><td>${esc(nomeMotore(m))}</td>${m.punti.map(([t, ms]) => `<td class="n">${tx(`${num(t, 0)} token: ${num(ms, 0)} ms`, `${num(t, 0)} tokens: ${num(ms, 0)} ms`)}</td>`).join('')}</tr>`).join('')}</tbody></table></div></details>`;
}
function popFascia(i) {
  return `${tx(`<b>Attesa della prima parola</b>`, `<b>Wait for the first word</b>`)}${[...S.misure].sort((a, b) => b.punti[i][1] - a.punti[i][1]).map(m => `<div class="rg"><i style="background:var(--s${m.col})"></i><span>${esc(nomeMotore(m))}</span><span class="mono">${num(m.punti[i][0], 0)} tok</span><span class="mono">${num(m.punti[i][1], 0)} ms</span></div>`).join('')}`;
}
async function misura() {
  const modello = S.modello, motori = S.raggi ? [true, false] : [false], mostra = () => { if (S.scheda === 'efficienza' && !S.apro) VISTE.efficienza($('#vista')); };
  try {
    for (const raggi of motori) {
      S.misuro = tx(`Misuro ${modello} con ${raggi ? 'LLM Anatomy' : 'Ollama'}: può volerci qualche decina di secondi…`, `Measuring ${modello} with ${raggi ? 'LLM Anatomy' : 'Ollama'}: it can take a few tens of seconds…`); mostra();
      const m = await api('misura', { modello, raggi }), r = await api('risorse', { modello, raggi });
      const altre = S.misure.filter(x => x.nome !== modello || x.raggi !== raggi).slice(-7), vecchia = S.misure.find(x => x.nome === modello && x.raggi === raggi);
      const col = vecchia?.col ?? [1, 2, 3, 4, 5, 6, 7, 8].find(k => altre.every(x => x.col !== k)); // the model keeps its color
      S.misure = [...altre, { ...m, col, nome: modello, raggi, ram: r.ram, gpu: r.gpu }];
    }
    avvisa('');
  } catch (e) { avvisa(esc(e.message)); }
  if (motori.length > 1) await api('rilascia', { modello, raggi: false }).catch(() => {}); // the copy in Ollama was only needed for the comparison
  S.misuro = ''; mostra();
}

const ESERCIZI = [
  [tx('La temperatura non cambia la classifica', 'Temperature does not change the ranking'), tx('Muovi la temperatura da 0,3 a 2 e guarda la tabella. L\'ordine dei token resta uguale: che cosa cambia? Poi genera con temperatura 2 e min-p 0, e di nuovo con min-p 0,05.', 'Move the temperature from 0.3 to 2 and watch the table. The order of the tokens stays the same: what changes? Then generate with temperature 2 and min-p 0, and again with min-p 0.05.'), { scheda: 'prossimo', conf: { ...BASE, min_p: 0, temp: 2 } }],
  [tx('Un fatto contro un racconto', 'A fact versus a story'), tx('Confronta l\'incertezza dopo "Umberto Eco (1" e dopo l\'inizio di un racconto. Quanti token restano con lo stesso min-p nei due casi?', 'Compare the uncertainty after "Umberto Eco (1" and after the beginning of a story. How many tokens remain with the same min-p in the two cases?'), { scheda: 'prossimo', modo: 'diretta', domanda: tx('Dimmi ciò che sai su Umberto Eco', 'Tell me what you know about Umberto Eco'), risposta: 'Umberto Eco (1', conf: { ...BASE } }],
  [tx('Dove nasce la risposta', 'Where the answer is born'), tx('Trova il layer in cui la previsione finale diventa la prima scelta. Cambia città: il layer è sempre lo stesso?', 'Find the layer where the final prediction becomes the first choice. Change the city: is it always the same layer?'), { scheda: 'layer', modo: 'libero', domanda: tx('La capitale della Francia è', 'The capital of France is'), risposta: '', raggi: 1 }],
  [tx('A caccia della head che copia', 'Hunting for the head that copies'), tx('Una sequenza si ripete. Cerca, di solito dai layer centrali in poi, una head in cui l\'ultimo token guarda quello che la volta prima veniva subito dopo. Si chiama induction head.', 'A sequence repeats. Look, usually from the middle layers on, for a head where the last token looks at the one that came right after it the first time. It is called an induction head.'), { scheda: 'attention', modo: 'libero', domanda: tx('gatto luna treno pane gatto luna treno', 'cat moon train bread cat moon train'), risposta: '', raggi: 1 }],
  [tx('Il token parcheggio', 'The parking token'), tx('Con qualsiasi frase, guarda quante head puntano quasi tutto il peso sul primissimo token. È dove una head guarda quando non ha niente da fare. Controlla la lunghezza del suo V.', 'With any sentence, see how many heads put almost all their weight on the very first token. It is where a head looks when it has nothing to do. Check the length of its V.'), { scheda: 'attention', raggi: 1 }],
  [tx('Verifica un conto a mano', 'Check a computation by hand'), tx('Nella tabella dell\'attention prendi due punteggi, calcola e<sup>a</sup>/e<sup>b</sup> e confrontalo col rapporto fra i due pesi. Devono coincidere: è la softmax.', 'In the attention table take two scores, compute e<sup>a</sup>/e<sup>b</sup> and compare it with the ratio of the two weights. They must match: that is softmax.'), { scheda: 'attention', raggi: 1 }],
  [tx('Esperti e tipi di parole', 'Experts and types of words'), tx('La frase mescola parole, numeri e codice. Cambia layer e cerca una colonna che si accende quasi solo per un tipo di token. Succede in tutti i layer?', 'The sentence mixes words, numbers and code. Change layer and look for a column that lights up almost only for one type of token. Does it happen in every layer?'), { scheda: 'router', modo: 'libero', domanda: tx('Il gatto dorme. 12 + 30 = 42. def somma(a, b): return a + b', 'The cat is sleeping. 12 + 30 = 42. def add(a, b): return a + b'), risposta: '' }],
  [tx('Togli un pezzo', 'Remove a part'), tx('Spegni la MLP del layer 0, poi quella di un layer centrale. Quale fa più danni? Poi prova con una sola head.', 'Switch off the MLP of layer 0, then that of a middle layer. Which does more damage? Then try with a single head.'), { scheda: 'esperimenti', raggi: 1 }],
];
VISTE.esercizi = v => { v.innerHTML = `${tx(`<h2>Esercizi</h2><p>Ognuno prepara LLM Anatomy e ti porta nella scheda giusta. Non c'è la soluzione: c'è qualcosa da osservare.`, `<h2>Exercises</h2><p>Each one sets up LLM Anatomy and takes you to the right tab. There is no solution: there is something to observe.`)}</p>${ESERCIZI.map((e, i) => [...e, i]).filter(e => visibile(e[2].scheda)).map(([t, x, , i], n) => `<div class="es"><h3>${n + 1}. ${t}</h3><p>${x}</p><button data-es="${i}">${tx(`Prepara l'esercizio`, `Set up the exercise`)}</button></div>`).join('')}`; };

let CODICE = null;
const codice = k => `<details><summary>${{ layer: tx('Il codice di un layer, quello che sta girando', 'The code of a layer, the one actually running'), smista: tx('Il codice del router e degli esperti', 'The code of the router and the experts'), avanti: tx('Il codice del ciclo sui layer', 'The code of the loop over the layers'), filtra: tx('Il codice del campionamento', 'The code of the sampling') }[k]}</summary><pre><code>${esc(CODICE?.[k] || '')}</code></pre></details>`;

/* ---------- controls ---------- */
function manopole() {
  if (!$('#manopole')) return;
  $('#manopole').innerHTML = MANOPOLE.map(([k, t, a, b, s, d]) => `<div class="manopola" title="${d}"><label for="m-${k}">${t}</label><input type="number" id="m-${k}" data-m="${k}" min="${a}" max="${b}" step="${k === 'min_p' ? .001 : s}" value="${S.conf[k]}">${k === 'seed' ? '' : `<input type="range" data-m="${k}" min="${a}" max="${b}" step="${s}" value="${S.conf[k]}" aria-label="${t}">`}<span class="nota" style="grid-column:1/-1">${d}</span></div>`).join('');
}
let quadro = 0;
document.addEventListener('input', e => {
  const t = e.target;
  if (t.dataset.m) {
    const x = parseFloat(t.value); if (!Number.isFinite(x)) return;
    S.conf[t.dataset.m] = Math.max(+t.min, Math.min(+t.max, x));
    document.querySelectorAll(`[data-m="${t.dataset.m}"]`).forEach(o => { if (o !== t) o.value = S.conf[t.dataset.m]; });
    cancelAnimationFrame(quadro); quadro = requestAnimationFrame(S.scheda === 'sampling' ? passi : classifica);
  } else if (t.dataset.so) {
    S.som[t.dataset.so] = t.value; S.som.errore = null; mostraSom();
    clearTimeout(S.som.timer); S.som.timer = setTimeout(somiglia, 500);
  } else if (t.dataset.d) {
    (t.dataset.d === 'testo' ? S.dec : S.dec[S.dec.tipo])[t.dataset.d] = t.value; S.dec.errore = null; mostraDec();
    clearTimeout(S.dec.timer); S.dec.timer = setTimeout(decidi, 500);
  } else if (t.id === 'domanda') { S.domanda = t.value; S.cont = []; presto(); }
  else if (t.id === 'risposta') { S.risposta = t.value; S.ids = null; S.cont = []; presto(); }
  else if (t.id === 'cerca') { S.cerca = t.value; if (F) { $('#scorri').scrollTop = 0; cerca(); } }
  else if (t.id === 'max') S.max = Math.max(1, Math.min(1024, +t.value || 1));
  else if (t.id === 'lay') { S.layer = +t.value; $('label[for=lay] .mono').textContent = t.value; }
  else if (t.dataset.si) scriviSonda(t.dataset.si, 'inizio', t.value);
  else if (t.dataset.sa) scriviSonda(t.dataset.sa, 'atteso', t.value);
});
document.addEventListener('change', e => {
  const t = e.target;
  if (t.id === 'modello') usa(t.value);
  if (t.id === 'lay') rifai(); // on release: redrawing while dragging would detach the slider
  if (t.id === 'modo') { S.modo = t.value; S.cont = []; aggiorna(); }
  if (t.id === 'filtro') { S.filtro = t.value; $('#scorri').scrollTop = 0; cerca(); }
  if (t.id === 'n-cont') S.n = +t.value;
});
function usa(m, ripresa) {
  stop?.abort();
  const x = S.modelli.find(y => y.nome === m); if (!x) return;
  if (S.modello && S.modello !== m) S.lascia = { modello: S.modello, raggi: S.raggi };
  S.modello = m; S.raggi = x.raggi; S.ids = null; S.spenti.clear(); S.dati = null; S.cont = []; S.pos = null; S.prefill = null; S.blocco = 0; $('#r-vel').textContent = '–';
  S.sonde.forEach(y => { y.esito = y.errore = y.di = null; });
  if (!S.raggi && S.modo === 'ragiona') S.modo = 'diretta';
  if (ripresa) { Object.assign(S, ripresa); $('#domanda').value = S.domanda; $('#risposta').value = S.risposta; }
  $('#modo').value = S.modo; $('#modello').value = m;
  if (S.raggi && x.embedding) S.modo = $('#modo').value = 'libero';
  const apro = S.apro = { da: Date.now() };
  $('#r-ram').textContent = '–'; $('#r-ram2').textContent = !x.raggi && (x.decisione || x.embedding) ? tx('non caricato', 'not loaded') : tx('in caricamento', 'loading');
  sinistra(); aggiorna(); disegna();
  const orologio = setInterval(() => {
    if (S.apro !== apro) return clearInterval(orologio);
    const t = Math.round((Date.now() - apro.da) / 1000) + ' s', el = $('#secondi');
    if (el) el.textContent = t;
    stato(tx(`Carico il modello… ${t}`, `Loading the model… ${t}`));
  }, 500);
}
const rifai = async () => {
  const id = document.activeElement?.id;
  await VISTE[S.scheda]($('#vista'));
  if (id) document.getElementById(id)?.focus({ preventScroll: true });
};
function vai(s) {
  S.scheda = s; disegna();
  if ($('main').getBoundingClientRect().top < 0) $('main').scrollIntoView();
}
document.addEventListener('click', async e => {
  const b = e.target.closest('button,[data-agg],[data-k],[data-nodo],canvas'); if (!b) return;
  const D = b.dataset;
  if (D.s) vai(D.s);
  else if (D.strato) { S.layer = +D.strato; vai(D.scheda || 'blocco'); }
  else if (D.lay) { S.layer = +D.lay; rifai(); }
  else if (D.tipoD) { S.dec.tipo = D.tipoD; S.dec.errore = null; disegna(); $(`[data-tipo-d=${D.tipoD}]`).focus(); }
  else if (D.blocco) { S.blocco = +D.blocco; disegnaSchema(S.strutture[S.modello]); }
  else if (D.nodo) { S.nodo = D.nodo; disegnaSchema(S.strutture[S.modello]); $(`[data-nodo="${D.nodo}"]`)?.focus({ preventScroll: true }); }
  else if (D.vai) vai(D.vai);
  else if (D.agg) { if (!stop && !occupato) aggiungi(+D.agg); }
  else if (D.head) { S.head = +D.head; rifai(); }
  else if (b.dataset.mini) { S.head = +D.mini; rifai(); }
  else if (D.pos) { S.pos = +D.pos; rifai(); }
  else if (D.k) { A.sel = +D.k; coppia(); }
  else if (D.cella) { const [l, p] = D.cella.split(',').map(Number); S.layer = l; S.pos = p; vai('blocco'); }
  else if (D.spegni) { S.spenti.has(D.spegni) ? S.spenti.delete(D.spegni) : S.spenti.add(D.spegni); S.scheda = 'esperimenti'; aggiorna(); }
  else if (D.usa) usa(D.usa);
  else if (D.scarica) scarica(D.scarica);
  else if (D.alg) { S.conf = { ...S.conf, ...ALGORITMI[D.alg][3] }; disegna(); }
  else if (D.es) prepara(ESERCIZI[D.es][2]);
  else if (b.id === 'matrice') {
    const r = b.getBoundingClientRect(), i = Math.floor((e.clientY - r.top) / A.lato), j = Math.floor((e.clientX - r.left) / A.lato);
    if (i >= 0 && i < A.T) { S.pos = i; await rifai(); if (j <= i && j >= 0) { A.sel = j; coppia(); } }
  }
  else switch (b.id) {
    case 'uno': case 'uno-mappa': if (!stop) estrai(); break;
    case 'corri': genera(1, true); break;
    case 'genera': genera(S.n, false); break;
    case 'pulisci-r': S.cont = []; scriviRisposta('', null); aggiorna(); break;
    case 'annulla':
      if (stop) break;
      if (S.raggi && S.ids) { const x = S.ids.slice(0, -1); scriviRisposta(testoDa(x), x); } else scriviRisposta(S.risposta.replace(/\s*\S+\s*$/, ''), null);
      aggiorna(); break;
    case 'reset': S.conf = { ...BASE }; disegna(); break;
    case 'mille': mille(); break;
    case 'riaccendi': S.spenti.clear(); aggiorna(); break;
    case 'l-': S.layer = Math.max(0, S.layer - 1); rifai(); break;
    case 'l+': S.layer = Math.min(S.dati.scheda.L - 1, S.layer + 1); rifai(); break;
    case 'anima': anima(); break;
    case 'lingua': cambiaLingua(); break;
    case 'misura': if (!stop && !occupato) misura(); break;
    case 'sonda-nuova': S.sonde.push({ inizio: '', atteso: '' }); disegna(); break;
  }
});
document.addEventListener('keydown', e => { // the diagram parts are drawings: they need Enter and Space
  const n = e.target.closest?.('[data-nodo]'); if (n && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); n.dispatchEvent(new MouseEvent('click', { bubbles: true })); }
});
function prepara(c) {
  for (const k of ['modo', 'domanda', 'risposta']) if (k in c) { S[k] = c[k]; $('#' + k).value = c[k]; }
  if ('risposta' in c) S.ids = null;
  if (c.conf) { S.conf = { ...c.conf }; manopole(); }
  S.pos = null; S.cont = []; aggiorna(); vai(c.scheda); // aggiorna first: it marks the old data as outdated
}
async function scarica(m) {
  const p = $('#scarico'); document.querySelectorAll('[data-scarica]').forEach(b => { b.disabled = true; });
  const di = t => { const q = $('#scarico'); if (q) q.textContent = t; };
  try {
    await flusso('scarica', { modello: m }, e => di(e.total ? `${m}: ${num((e.completed || 0) / e.total * 100, 0)}%` : `${m}: ${e.status}`));
    await modelli(); usa(m);
  } catch (e) { di(e.message); document.querySelectorAll('[data-scarica]').forEach(b => { b.disabled = false; }); }
}
const mostra = e => {
  const f = e.target.closest?.('[data-fascia]'); if (f) return apriPop(popFascia(+f.dataset.fascia), f);
  const g = e.target.closest?.('[data-g]'); if (!g) return;
  const [c, k] = g.dataset.g.split(',').map(Number); apriPop(popToken(S.cont[c].g[k]), g);
};
document.addEventListener('mouseover', mostra); document.addEventListener('focusin', mostra);
document.addEventListener('mouseout', e => { if (e.target.closest?.('[data-g],[data-fascia],#matrice')) chiudiPop(); });
document.addEventListener('focusout', chiudiPop); addEventListener('scroll', chiudiPop, true);
document.addEventListener('mousemove', e => {
  if (e.target.id !== 'matrice') return;
  const r = e.target.getBoundingClientRect(), i = Math.floor((e.clientY - r.top) / A.lato), j = Math.floor((e.clientX - r.left) / A.lato);
  if (i < 0 || j < 0 || i >= A.T || j >= A.T) return chiudiPop();
  const n = k => `<code>${esc(vedi(nome(S.dati.ids[k])))}</code>`;
  apriPop(j > i ? tx(`${n(i)} non può vedere ${n(j)}: viene dopo`, `${n(i)} cannot see ${n(j)}: it comes later`) : `${tx(`${n(i)} guarda ${n(j)}: `, `${n(i)} looks at ${n(j)}: `)}<b style="display:inline">${pct(A.pesi[i * A.T + j])}</b>`, { getBoundingClientRect: () => ({ left: e.clientX, top: e.clientY - 6, bottom: e.clientY + 12, width: 0 }) });
});

/* ---------- status bar: live RAM and disk ---------- */
const GB = b => b == null ? '–' : b < 1e9 ? num(b / 1e6, 0) + ' MB' : num(b / 1e9, 1) + ' GB';
const storia = [];
let storiaDi = null;
async function risorse() {
  if (S.modello && !document.hidden) {
    try {
      const m = S.modello, r = await api('risorse', { modello: m, raggi: S.raggi });
      if (m === S.modello && !S.apro) {
        if (storiaDi !== m) { storia.length = 0; storiaDi = m; }
        storia.push(r.ram || 0); if (storia.length > 80) storia.shift();
        $('#r-ram').textContent = r.ram ? GB(r.ram) : tx('non caricato', 'not loaded');
        $('#r-ram2').textContent = S.raggi ? tx(`pesi ${GB(r.pesi)}, KV cache ${GB(r.kv)}`, `weights ${GB(r.pesi)}, KV cache ${GB(r.kv)}`) : r.ram ? (r.gpu ? `${num(r.gpu / r.ram * 100, 0)}${tx(`% su GPU`, `% on GPU`)}` : tx('tutto su CPU', 'all on CPU')) : tx('liberato da Ollama: si ricarica alla prossima richiesta', 'freed by Ollama: it reloads on the next request');
        $('#r-sis').textContent = tx(`${GB(r.sis_usata)} di ${GB(r.sis_tot)}`, `${GB(r.sis_usata)} of ${GB(r.sis_tot)}`); $('#r-sisb').style.width = r.sis_usata / r.sis_tot * 100 + '%';
        $('#r-disco').textContent = GB(r.disco); $('#r-disco2').textContent = tx(`${GB(r.libero)} liberi`, `${GB(r.libero)} free`);
        const c = $('#r-graf'), g = c.getContext('2d'), mx = Math.max(...storia, 1) * 1.15, w = c.width / Math.max(20, storia.length - 1);
        g.clearRect(0, 0, c.width, c.height); g.beginPath();
        const x0 = Math.max(0, 21 - storia.length);
        storia.forEach((x, i) => g.lineTo((x0 + i) * w, c.height - 2 - x / mx * (c.height - 6)));
        g.strokeStyle = '#57c0d1'; g.lineWidth = 3; g.stroke();
        g.lineTo(c.width, c.height); g.lineTo(x0 * w, c.height); g.fillStyle = '#57c0d133'; g.fill();
      }
    } catch { if (!S.apro) $('#r-ram2').textContent = tx('misura non disponibile', 'measurement not available'); }
  }
  setTimeout(risorse, 1500);
}

/* ---------- language: the page reloads and picks up where it was ---------- */
const TESTI = ['domanda', 'risposta', 'ids', 'pos'], RIPRESA = ['modo', 'conf', 'scheda', 'layer', 'head', 'blocco', 'nodo', 'n', 'max', 'cerca', 'filtro', 'misure', 'dec', 'som', 'sonde'];
const foto = k => JSON.stringify(S[k], (c, v) => ['esito', 'errore', 'di', 'timer'].includes(c) ? undefined : v);
const INIZIO = Object.fromEntries([...TESTI, ...RIPRESA].map(k => [k, foto(k)])); // the examples still untouched change language too
function cambiaLingua() {
  if (stop) S.ids = null; // interrupted while writing: the ids lag behind the text
  const testi = ['domanda', 'risposta'].some(k => foto(k) !== INIZIO[k]) ? TESTI : [];
  const stato = Object.fromEntries([...testi, ...RIPRESA.filter(k => foto(k) !== INIZIO[k])].map(k => [k, JSON.parse(foto(k))]));
  sessionStorage.setItem('ripresa', JSON.stringify({ modello: S.modello, spenti: [...S.spenti], stato }));
  localStorage.setItem('lingua', tx('en', 'it'));
  location.reload();
}
function riprendi() { // true if there was a session to restore
  const r = JSON.parse(sessionStorage.getItem('ripresa')); sessionStorage.removeItem('ripresa');
  if (!r || !S.modelli.some(m => m.nome === r.modello)) return false;
  usa(r.modello, { ...r.stato, spenti: new Set(r.spenti) });
  return true;
}

async function modelli() {
  const d = await api('modelli');
  const firma = JSON.stringify(d.modelli);
  if (firma === S.firmaModelli) return; // nothing new: leave the menu alone, it might be open
  S.firmaModelli = firma; S.modelli = d.modelli; S.consigliati = d.consigliati;
  const g = (t, l) => l.length ? `<optgroup label="${t}">${l.map(m => `<option value="${esc(m.nome)}">${esc(m.nome)}</option>`).join('')}</optgroup>` : '';
  $('#modello').innerHTML = g(tx('Calcoli interni visibili', 'Internal computations visible'), d.modelli.filter(m => m.raggi)) + g(tx('Solo struttura e previsioni', 'Structure and predictions only'), d.modelli.filter(m => !m.raggi && !m.embedding && !m.decisione))
    + g(tx('Embedding e decisionali (non scrivono)', 'Embedding and decision (they do not write)'), d.modelli.filter(m => !m.raggi && (m.embedding || m.decisione)));
  $('#modello').value = S.modello || '';
}
function primoModello() {
  const buoni = S.modelli.filter(m => !m.embedding && !m.decisione).sort((a, b) => a.gb - b.gb), m = buoni.find(m => m.raggi) || buoni[0] || S.modelli[0]; // the smallest: it opens sooner and is simpler
  if (m) usa(m.nome);
  return m;
}
async function sorveglia() { // a model downloaded or removed while the app is open shows up by itself
  if (!document.hidden) try { await modelli(); if (!S.modello) primoModello(); } catch { /* Ollama is off: try again */ }
  setTimeout(sorveglia, 5000);
}
{ // initial size of the dedicated window (server.py, apri_finestra); in a normal tab resizeTo does nothing
  const m = location.hash.match(/^#finestra=(\d+)x(\d+)$/);
  if (m) {
    const w = Math.min(+m[1], screen.availWidth), h = Math.min(+m[2], screen.availHeight);
    resizeTo(w, h); moveTo(screen.availLeft + (screen.availWidth - w) / 2, screen.availTop + (screen.availHeight - h) / 2);
    history.replaceState(null, '', '/'); // reloading keeps the size chosen by hand
  }
}
(async () => {
  document.documentElement.lang = LINGUA;
  if (LINGUA === 'en') for (const e of document.querySelectorAll('[data-en],[data-en-title],[data-en-label]')) {
    if (e.dataset.en) e.textContent = e.dataset.en;
    if (e.dataset.enTitle) e.title = e.dataset.enTitle;
    if (e.dataset.enLabel) e.setAttribute('aria-label', e.dataset.enLabel);
  }
  $('#domanda').value = S.domanda; $('#risposta').value = S.risposta;
  disegna(); risorse();
  try {
    CODICE = await api('codice'); await modelli();
    if (!riprendi() && !primoModello()) avvisa(tx('Ollama non ha modelli. Scaricane uno: <code>ollama pull qwen3:0.6b</code>. Comparirà qui da solo.', 'Ollama has no models. Download one: <code>ollama pull qwen3:0.6b</code>. It will show up here by itself.'));
  } catch (e) { avvisa(esc(e.message)); }
  setTimeout(sorveglia, 5000);
})();
