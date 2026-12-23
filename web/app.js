'use strict';
const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const vedi = s => String(s).replace(/ /g, '·').replace(/\n/g, '↵').replace(/\t/g, '⇥').replace(/\r/g, '␍') || '∅';
const num = (x, d = 2) => x == null ? '–' : Number(x).toLocaleString('it-IT', { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = x => x == null ? '–' : x > 0 && x < 1e-4 ? '<0,01%' : num(x * 100) + '%';
const vettore = o => { const b = Uint8Array.from(atob(o.b), c => c.charCodeAt(0)); return new Float32Array(b.buffer); };

const BASE = { temp: 1, top_k: 0, top_p: 1, min_p: 0.05, rep: 1, seed: 42 };
const MANOPOLE = [
  ['temp', 'Temperatura', 0, 2, .05, 'Divide i logit: bassa = distribuzione appuntita, alta = piatta. 0 = sempre il primo.'],
  ['top_k', 'Top-k', 0, 200, 1, 'Tiene solo i k token più probabili. 0 = spento.'],
  ['top_p', 'Top-p', 0, 1, .01, 'Tiene i primi token finché la loro somma arriva a p. 1 = spento.'],
  ['min_p', 'Min-p', 0, 1, .005, 'Tiene i token con almeno questa frazione della probabilità del primo. 0 = spento.'],
  ['rep', 'Penalità di ripetizione', 1, 2, .05, 'Abbassa i logit dei token comparsi negli ultimi 64. 1 = spenta.'],
  ['seed', 'Seme', 0, 9999, 1, 'Stesso seme e stessi parametri = stesso testo.'],
];
const VIA = [['mappa', 'Architettura'], ['attention', 'Attention Q·K·V'], ['blocco', 'Blocco transformer'], ['router', 'Router degli esperti'], ['layer', 'Tutti i layer'], ['prossimo', 'Prossimo token'], ['sampling', 'Algoritmi di sampling']];
const PROVE = [['decisione', 'Decisione'], ['somiglianza', 'Somiglianza'], ['esperimenti', 'Spegni pezzi'], ['conoscenza', 'Che cosa sa'], ['efficienza', 'Efficienza'], ['esercizi', 'Esercizi']];
const S = { modelli: [], modello: null, raggi: false, modo: 'diretta', domanda: 'Scrivi un racconto breve di qualità letteraria',
  risposta: 'La vecchia casa del faro', ids: null, conf: { ...BASE }, scheda: 'mappa', layer: 0, head: 0, pos: null,
  spenti: new Set(), dati: null, vocab: [], vocabDi: null, cont: [], cerca: '', filtro: 'tutti', n: 4, max: 64 };
let giro = 0, giroVista = 0, occupato = false, stop = null, // occupato = S.dati non corrisponde ancora al testo
   timer = null, animazione = null;

async function api(via, corpo) {
  let r;
  try {
    r = await fetch('/api/' + via, corpo === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(corpo) });
  } catch { throw new Error('Il server di LLM Anatomy non risponde: riavvia avvia.command.'); }
  const d = await r.json();
  if (d.errore) throw new Error(d.errore);
  return d;
}
async function flusso(via, corpo, ogni, segnale) {
  const r = await fetch('/api/' + via, { method: 'POST', signal: segnale, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(corpo) });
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

/* ---------- campionamento: stessa logica di motore/campionamento.py ---------- */
function filtra(logit, c, recenti) {
  const n = logit.length, x = Float64Array.from(logit), r = c.rep || 1;
  if (r !== 1) for (const i of new Set(recenti)) x[i] = x[i] > 0 ? x[i] / r : x[i] * r;
  const memo = filtra.memo ??= new WeakMap(); // senza penalita' la classifica non cambia: si ordina una volta sola
  let ord = r === 1 && memo.get(logit);
  if (!ord) { ord = Uint32Array.from(x.keys()).sort((a, b) => x[b] - x[a] || a - b); if (r === 1) memo.set(logit, ord); }
  const p = new Float64Array(n), t = c.temp <= 0 ? 1 : c.temp, m = x[ord[0]];
  let somma = 0;
  for (let j = 0; j < n; j++) somma += p[j] = Math.exp((x[ord[j]] - m) / t); // p e' in ordine di classifica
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

/* ---------- aggiornamento ---------- */
function presto(ms = 350) { ++giro; occupato = true; clearTimeout(timer); timer = setTimeout(aggiorna, ms); }
async function aggiorna() {
  clearTimeout(timer);
  if (!S.modello) return;
  const io = ++giro, conIds = !!S.ids;
  occupato = true; stato('Calcolo…');
  try {
    if (S.lascia) { // prima si libera la memoria, poi si carica il modello nuovo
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
      if (conIds && !stop) scriviRisposta(r.testo, S.ids); // un'emoji puo' stare su piu' token: la ricompone il server
      if (S.pos != null && S.pos >= r.ids.length) S.pos = null;
      S.layer = Math.min(S.layer, r.scheda.L - 1); S.head = Math.min(S.head, r.scheda.H - 1);
      avvisa(embedding() ? `<b>${esc(S.modello)}</b> trasforma un testo in un vettore, non scrive. <button class="link" data-vai="somiglianza">Provalo nella scheda Somiglianza</button>. Le schede sulle previsioni sono nascoste.` : r.scheda.avviso && esc(r.scheda.avviso));
    } else if (decisione() || embedding()) {
      d = { ids: null, logit: new Float32Array(0) };
      avvisa(embedding() ? `<b>${esc(S.modello)}</b> trasforma un testo in un vettore, non scrive. <button class="link" data-vai="somiglianza">Provalo nella scheda Somiglianza</button>. Le schede sulle previsioni sono nascoste.` : `<b>${esc(S.modello)}</b> non scrive: gli dai un testo e delle opzioni, e dà la probabilità di ciascuna. <button class="link" data-vai="decisione">Provalo nella scheda Decisione</button>. Le schede sulle previsioni sono nascoste.`);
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
  stato(S.dati?.ms ? `ultimo calcolo ${num(S.dati.ms, 0)} ms` : ''); sinistra(); disegna();
}
const stato = t => { $('#stato').textContent = t; };

function sinistra() {
  const d = S.dati, c = d?.scheda;
  $('#scheda').textContent = c ? `${c.arch} · ${c.L} layer · ${c.H} head · d=${c.d} · ${c.quant}` : S.modello && !S.raggi ? embedding() ? 'modello di embedding, via Ollama' : decisione() ? 'modello decisionale, via Ollama' : 'struttura e previsioni, via Ollama' : '';
  const libero = S.modo === 'libero';
  $('#et-domanda').textContent = libero ? 'Testo da continuare' : 'Domanda';
  $('#et-risposta').textContent = libero ? 'Continuazione fin qui' : 'Risposta fin qui';
  $('#modo option[value=ragiona]').disabled = !(S.raggi && (!c || c.ragiona));
  $('#nota-modo').textContent = libero ? 'Il testo entra così com\'è, senza marcatori di chat.'
    : S.modo === 'ragiona' ? 'Il modello ragiona prima di rispondere: i primi token sono il suo ragionamento.'
      : c?.ragiona ? 'Il ragionamento viene chiuso subito, con un blocco <think></think> vuoto prima del tuo testo.' : 'La domanda viene avvolta nei marcatori di chat del modello.';
  $('#annulla').disabled = !(S.ids ? S.ids.length : S.risposta);
  $('#uno').parentElement.hidden = embedding() || decisione();
  $('#uno').disabled = !!stop || !d?.logit.length; $('#corri').disabled = !stop && !d?.logit.length;
  $('#ingresso').hidden = !d?.ids;
  if (d?.ids) {
    $('#n-token').textContent = num(d.ids.length, 0);
    $('#token').innerHTML = d.ids.map((i, k) => `<span title="posizione ${k} · #${i}">${esc(vedi(nome(i)))}</span>`).join('');
  }
}
function scriviRisposta(testo, ids) { S.risposta = testo; S.ids = ids; $('#risposta').value = testo; }
function aggiungi(j) { // j = indice nella distribuzione corrente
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

/* ---------- finestra sul token ---------- */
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
  let h = `<b>${g.rango === 1 ? 'Il più probabile' : g.rango ? g.rango + '° più probabile' : 'Oltre il 20° posto'}</b>`;
  h += g.primi.map(([t, p], i) => v(i + 1, t, p, i + 1 === g.rango)).join('');
  if (!g.rango || g.rango > g.primi.length) h += v(g.rango, g.t, g.p, true);
  return h + `<div class="nota">Prima dei filtri · temperatura ${num(g.temp, 2)}${g.ms ? ` · ${num(g.ms, 0)} ms` : ''}</div>`;
}

/* ---------- viste ---------- */
// i modelli di embedding non prevedono token: le schede sulle previsioni non hanno senso
const PREVISIONI = ['layer', 'prossimo', 'sampling', 'esperimenti', 'conoscenza', 'efficienza'];
const embedding = () => !!S.modelli?.find(x => x.nome === S.modello)?.embedding;
const decisione = () => !!S.modelli?.find(x => x.nome === S.modello)?.decisione; // sceglie fra opzioni date, con un'API sua
const esperti = () => S.raggi && !!S.modelli?.find(x => x.nome === S.modello)?.esperti; // MoE con i calcoli interni visibili
const visibile = k => k === 'router' ? esperti() : k === 'decisione' ? decisione() : k === 'somiglianza' ? embedding() : !(embedding() || decisione()) || !PREVISIONI.includes(k);
const VISTE = {};
function disegna() {
  clearInterval(animazione); animazione = null; chiudiPop();
  if (!visibile(S.scheda)) S.scheda = 'mappa';
  $('#domanda').closest('section').hidden = embedding() && !S.raggi || decisione() || S.scheda === 'somiglianza'; // caselle che qui non servono
  const voci = l => l.filter(x => visibile(x[0])).map(([k, t]) => `<button role="tab" data-s="${k}" aria-selected="${S.scheda === k}">${t}</button>`).join('');
  const aFuoco = document.activeElement?.dataset.s;
  $('#schede').innerHTML = `<div class="via"><p class="gr">Il percorso di un token</p>${voci(VIA)}</div><div><p class="gr">Mettilo alla prova</p>${voci(PROVE)}</div>`;
  if (aFuoco) $(`[data-s="${aFuoco}"]`).focus({ preventScroll: true });
  const sb = $('#spenti-barra');
  sb.hidden = !S.spenti.size;
  sb.innerHTML = `Pezzi spenti: <b>${[...S.spenti].map(etichettaSpento).join(', ')}</b>. Tutte le schede mostrano il modello modificato. <button class="link" id="riaccendi">Riaccendi tutto</button>`;
  const v = $('#vista'); v.dataset.sch = S.scheda;
  if (S.apro && S.scheda !== 'esercizi') {
    const x = S.modelli.find(m => m.nome === S.modello);
    v.innerHTML = `<h2>Carico ${esc(S.modello)}…</h2><p>${S.raggi ? 'LLM Anatomy apre' : 'Ollama carica in memoria'} ${num(x.gb, 1)} GB di pesi: <b id="secondi">0 s</b>.${x.gb > 15 ? ' Con un modello così grande possono volerci decine di secondi.' : ''}</p>`;
    return;
  }
  if (['layer', 'attention', 'blocco', 'router', 'esperimenti'].includes(S.scheda) && S.modello && !S.raggi) return serveRaggi(v);
  if (!S.dati && !['esercizi', 'conoscenza', 'efficienza', 'decisione', 'somiglianza'].includes(S.scheda)) { v.innerHTML = '<p class="nota">In attesa del modello…</p>'; return; }
  VISTE[S.scheda](v);
}
const etichettaSpento = k => { const [l, p] = k.split('.'); return `layer ${l} ${p === 'mlp' ? esperti() ? 'esperti' : 'MLP' : p === 'attn' ? 'attention' : 'head ' + p.slice(1)}`; };

function serveRaggi(v) {
  const m = S.modelli.find(x => x.nome === S.modello), pronti = S.modelli.filter(x => x.raggi);
  v.innerHTML = `${S.dati ? `<h2>${esc(S.modello)}${decisione() || embedding() ? '' : ' è caricato in Ollama e pronto'}</h2>
    <p>Con questo modello puoi usare:</p><div class="riga">${[['mappa', 'Architettura'], ['prossimo', 'Prossimo token'], ['sampling', 'Algoritmi di sampling'], ['conoscenza', 'Che cosa sa'], ['decisione', 'Decisione'], ['somiglianza', 'Somiglianza']].filter(x => visibile(x[0])).map(([k, t]) => `<button class="primo" data-vai="${k}">${t}</button>`).join('')}</div>
    <div id="com-e"></div><h3>Perché qui non ci sono i valori calcolati</h3>` : '<h2>Questa scheda ha bisogno dei pesi del modello</h2>'}
    <p>Ollama restituisce solo i token più probabili, non quello che succede dentro. Per vedere Q, K, V LLM Anatomy apre il file dei pesi con un motore suo, che conosce i transformer classici: Llama, Mistral, SmolLM, Qwen 2 e 3, Gemma 3, Granite a esperti.</p>
    ${m ? `<p><b>${esc(m.nome)}</b>: ${esc(m.motivo || '')}.</p>` : ''}
    ${pronti.length ? `<h3>Pronti sul tuo computer</h3><div class="riga">${pronti.map(x => `<button data-usa="${esc(x.nome)}">${esc(x.nome)}${x.embedding ? ' (embedding)' : ''}</button>`).join('')}</div>` : ''}
    <h3>Da scaricare con Ollama</h3><p class="nota">Bastano modelli piccoli: il meccanismo è lo stesso dei grandi.</p>
    <div class="riga">${S.consigliati.filter(c => !S.modelli.some(x => x.nome === c[0])).map(c => `<button data-scarica="${c[0]}">${c[0]} · ${c[1]}</button>`).join('')}</div><p id="scarico" class="nota"></p>`;
  const nm = S.modello, sc = S.scheda; // la struttura vera si puo' mostrare comunque
  if (S.dati) strutturaDi(nm).then(s => {
    const el = $('#com-e'); if (!el || S.modello !== nm || S.scheda !== sc) return;
    const quali = [...tipiDi(s, 'mix'), ...(sc === 'attention' ? [] : tipiDi(s, 'ffn'))];
    el.innerHTML = `<h3>${sc === 'attention' ? 'Che attention usa' : 'Com\'è fatto dentro'}</h3>${filaBlocchi(s, false)}<div style="margin:12px 0 0 -46px">${quali.map(k => cartaTipo(s, k) + (sc === 'attention' ? `<div class="scx" style="margin:8px 0 18px 46px">${dentroMix(s, s.blocchi.find(b => b.mix === k))}</div>` : '')).join('')}</div>${sc === 'attention' ? '' : `<ul>${noteBlocco(s).map(x => `<li>${x}</li>`).join('')}</ul>`}`;
  }).catch(() => {});
}

/* ---------- architettura: letta dai file del modello (motore/struttura.py), uguale per tutti ---------- */
S.strutture = {};
const mil = x => x >= 1e9 ? num(x / 1e9, 1) + ' miliardi' : x >= 1e6 ? num(x / 1e6, 0) + ' milioni' : num(x, 0), forma = (...x) => x.map(y => num(y, 0)).join(' × ');
const TIPI = { piena: ['A', 'Attention completa', 'att'], finestra: ['F', 'Attention a finestra', 'fin'], lineare: ['L', 'Attention lineare', 'lin'], ssm: ['S', 'State space (Mamba)', 'lin'], mlp: ['M', 'MLP', 'mlp'], esperti: ['E', 'Esperti (MoE)', 'esp'] };
const IGNOTO = ['?', 'Tipo non riconosciuto', 'norm'];
async function strutturaDi(m) { return S.strutture[m] ??= await api('struttura', { modello: m }); }
const tipiDi = (s, k) => [...new Set(s.blocchi.map(b => b[k]))].filter(Boolean);
const elencoLayer = b => { // 0, 1, 2, 4 -> "0-2, 4"
  const n = b.map(x => x.strati[0]), g = []; for (const x of n) g.length && g.at(-1)[1] === x - 1 ? g.at(-1)[1] = x : g.push([x, x]);
  return g.length > 9 ? '' : g.map(([a, z]) => a === z ? a : `${a}-${z}`).join(', ');
};
function filaBlocchi(s, clic) {
  const cella = b => { const ib = s.blocchi.indexOf(b); const [l, t, c] = TIPI[b.mix] || IGNOTO, [l2, t2, c2] = TIPI[b.ffn] || ['', '', '']; const nome = `layer ${b.strati.join(' e ')}: ${t}${t2 ? ' + ' + t2 : ''} · ${mil(b.par)} parametri${b.memoria ? ' · memoria di n-grammi' : ''}`;
    return `<${clic ? `button data-blocco="${ib}"` : 'span'} class="cella" title="${nome}" aria-label="${nome}"><i class="p-${c}">${l}</i>${t2 ? `<i class="p-${c2}">${l2}</i>` : '<i class="vuota"></i>'}<small>${b.strati[0]}</small></${clic ? 'button' : 'span'}>`; };
  const g = s.giro, dentro = b => g && b.strati[0] >= g.da && b.strati[0] <= g.a, pezzo = f => s.blocchi.filter(f).map(cella).join('');
  const usati = [...tipiDi(s, 'mix'), ...tipiDi(s, 'ffn')];
  return `<div class="legenda">${usati.map(k => `<span><i class="p-${TIPI[k][2]}">${TIPI[k][0]}</i>${TIPI[k][1]}: ${s.blocchi.filter(b => b.mix === k || b.ffn === k).length}</span>`).join('')}${s.blocchi.some(b => !b.mix) ? `<span><i class="p-norm">?</i>${IGNOTO[1]}</span>` : ''}</div>
    <div class="scx"><div class="fila">${g ? pezzo(b => b.strati[0] < g.da) + `<div class="giro"><b>× ${g.volte} volte</b><div class="fila">${pezzo(dentro)}</div></div>` + pezzo(b => b.strati[0] > g.a) : pezzo(() => true)}</div></div>`;
}
const stadio = (p, t, destra, testo) => `<div class="stadio p-${p} ${p === 'res' ? 'res' : ''}"><div class="testa"><b>${t}</b><span class="mono tenue">${destra}</span></div>${testo}</div>`;
function cartaTipo(s, k) {
  const b = s.blocchi.filter(x => x.mix === k || x.ffn === k), quali = elencoLayer(b), dove = b.length === s.blocchi.length ? 'in tutti i blocchi' : `in ${b.length} blocchi su ${s.blocchi.length}${quali ? ` (layer ${quali})` : ''}`;
  const c = (...p) => p.filter(Boolean).join(' ');
  const comune = c(s.Hkv && s.Hkv < s.H && `Le ${s.H} head di Q condividono ${s.Hkv === 1 ? 'una sola head' : s.Hkv + ' head'} di K e V, per occupare meno memoria.`,
    s.qk_norm && 'Q e K vengono normalizzati prima del confronto.', s.cancello && 'Un cancello (gate) decide quanta parte del risultato far passare.');
  const x = {
    piena: ['Attention completa', s.H ? `${s.H} head${s.hd ? ' da ' + s.hd : ''}` : '', c(`<b>I token si parlano.</b> ${s.causale ? 'Ognuno guarda sé stesso e quelli prima, mai quelli dopo' : 'Ognuno guarda tutti gli altri, prima e dopo di sé'}, e raccoglie le informazioni che gli servono.`, comune,
      s.scelti && b.some(y => y.indice) && `Non li guarda tutti: un piccolo indice, con pesi suoi, sceglie prima i ${num(s.scelti, 0)} token più promettenti, poi l'attention lavora solo su quelli.`, s.blocchi.some(y => y.limite_qk) && 'La lunghezza di Q e K ha un limite massimo.')],
    finestra: ['Attention a finestra', s.finestra ? `ultimi ${num(s.finestra, 0)} token` : '', c('Come quella completa, ma ogni token guarda solo i più vicini. Costa meno; ai ricordi lontani pensano i layer con attention completa.', !tipiDi(s, 'mix').includes('piena') && comune)],
    lineare: ['Attention lineare', s.lineare?.H ? s.lineare.H + ' head' + (s.lineare.Hv && s.lineare.Hv !== s.lineare.H ? ` per Q e K, ${s.lineare.Hv} per V` : '') : '', 'Non confronta ogni token con tutti quelli prima. Tiene un <b>riassunto di dimensione fissa</b> del testo: a ogni token ne dimentica una parte e scrive qualcosa di nuovo. Il costo per token non cresce con la lunghezza del testo, ma i dettagli lontani si ritrovano peggio.'],
    ssm: ['State space (Mamba)', '', 'Al posto dell\'attention tiene uno <b>stato di dimensione fissa</b> che si aggiorna a ogni token. Non confronta i token tra loro: il costo non cresce con la lunghezza del testo.'],
    mlp: ['MLP', s.d_ff ? `${forma(s.d)} → ${forma(s.d_ff)} → ${forma(s.d)}` : '', `<b>Ogni token elabora da solo</b> quello che ha raccolto${s.d_ff ? `, passando per ${num(s.d_ff, 0)} neuroni` : ''}.`],
    esperti: ['Esperti (MoE)', s.esperti ? `${s.esperti.attivi ?? '?'} attivi su ${s.esperti.n}` : '', s.esperti ? c(`Al posto di una sola MLP ce ne sono <b>${s.esperti.n} più piccole</b>. Per ogni token un selettore (router) ne accende ${s.esperti.attivi ?? 'alcune'}${s.esperti.comune ? ', più una comune sempre accesa' : ''}.`,
      s.esperti.attivi && `Dei ${mil(s.esperti.par)} di parametri degli esperti, ogni token ne usa circa ${mil(s.esperti.par * s.esperti.attivi / s.esperti.n)}: per questo un modello così grande può essere veloce.`) : 'Più MLP piccole: per ogni token se ne accendono solo alcune.'],
  }[k];
  return stadio(TIPI[k][2], x[0], x[1], `<p>${x[2]} <span class="nota">Presente ${dove}.</span></p>`);
}
function noteBlocco(s) { // particolarita' che valgono per tutto il modello
  const L = s.blocchi.length, dopo = s.giro && L + (s.giro.volte - 1) * s.blocchi.filter(b => b.strati[0] >= s.giro.da && b.strati[0] <= s.giro.a).length, mem = s.blocchi.find(b => b.memoria);
  return [s.giro && `<b>Layer ripetuti.</b> I layer da ${s.giro.da} a ${s.giro.a} vengono attraversati ${s.giro.volte} volte con gli stessi pesi: ${L} blocchi nel file, ${dopo} passaggi per ogni token.`,
    s.flussi && `<b>Residuo a ${s.flussi} flussi.</b> Invece di un solo vettore per token ne scendono ${s.flussi} in parallelo; ogni pezzo impara da quali leggere e in quali scrivere.`,
    s.residuo_attention && '<b>Attention sul residuo.</b> Un pezzo non riceve soltanto la somma di quello che c\'è prima: sceglie con un\'attention quali uscite dei blocchi precedenti riprendere.',
    mem && `<b>Memoria di n-grammi.</b> Nel layer ${mem.strati[0]} una grande tabella riconosce sequenze di token vicini e aggiunge un vettore già pronto: ${mil(s.parti.memoria)} di parametri, consultati e non calcolati.`,
    s.norm_dopo && '<b>Normalizzazione doppia.</b> Attention e MLP vengono normalizzate anche in uscita, prima di sommarsi al residuo.',
    s.conv && `<b>Piccole convoluzioni.</b> Mescolano ogni token con quelli subito accanto: ${s.blocchi.some(b => b.conv_su.includes('q')) ? 'su Q, K e V' : 'su K e V, non su Q'}${s.blocchi.every(b => b.conv_su.length) ? '' : ', solo in alcuni layer'}.${s.blocchi.some(b => b.conv_vettore) ? ' Altre due lavorano sul vettore intero, una per l\'attention e una per gli esperti: non sono disegnate, perché il file non dice in che punto.' : ''}`,
    s.scala_emb && `<b>Fattori di scala fissi.</b> Gli embedding vengono moltiplicati per ${num(s.scala_emb, 0)}; ciò che attention ed esperti sommano al residuo viene moltiplicato per ${num(s.scala_res)}.`,
    /^gemma/.test(s.arch) && `<b>Embedding ingranditi.</b> Prima del primo blocco ogni embedding viene moltiplicato per √${num(s.d, 0)}.`,
    { rope: '<b>Posizione.</b> Entra nell\'attention ruotando Q e K (RoPE).', relativa: '<b>Posizione.</b> Un punteggio imparato per ogni distanza fra due token, al posto di RoPE.', sommata: '<b>Posizione.</b> Un vettore imparato per ogni posizione, sommato all\'embedding.', nessuna: '<b>Posizione.</b> L\'attention completa non riceve la posizione dei token (NoPE).' }[s.posizione],
    s.finestra && !tipiDi(s, 'mix').includes('finestra') && `<b>Finestra.</b> La configurazione cita una finestra di ${num(s.finestra, 0)} token, senza dire in quali layer.`,
    s.ignoti.length && `<b>Pezzi non riconosciuti.</b> Il file contiene parti che LLM Anatomy non sa descrivere: ${s.ignoti.slice(0, 6).map(x => `<code>${esc(x)}</code>`).join(' ')}${s.ignoti.length > 6 ? ` e altre ${s.ignoti.length - 6}` : ''}.`].filter(Boolean);
}
const fonte = () => `<details><summary>Da dove vengono queste informazioni</summary><p>Dai file che Ollama ha scaricato in <code>~/.ollama/models</code>. Dai <b>nomi e dalle forme dei tensori</b> si ricavano tipo di ogni layer, dimensioni e parametri; dalla <b>configurazione del modello</b> (config.json, o i metadati del GGUF) il numero di head, gli esperti attivi, la finestra, le ripetizioni. Fa eccezione Gemma 3: il file non dice quali layer usano la finestra, quindi si applica la regola nota della famiglia (uno completo ogni sei).</p><p>Le spiegazioni a parole descrivono la tecnica che quei nomi indicano: i dettagli possono variare da un modello all'altro. Quello che LLM Anatomy non riconosce viene segnalato.</p></details>`;

/* ---------- schema a blocchi, dal basso verso l'alto: ogni pezzo c'e' solo se c'e' nel modello ---------- */
S.blocco = 0; S.nodo = 'mix';
const fr = 'marker-end="url(#pu)"';
const punta = '<defs><marker id="pu" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L8 4L0 8z"/></marker></defs>';
const lin = (d, c = '') => `<path class="fl ${c}" d="${d}" ${c.includes('np') ? '' : fr}/>`;
const scat = (x, y, w, h, t, sub, c, extra = '') => `<g class="nodo p-${c}" ${extra}><rect x="${x - w / 2}" y="${y - h}" width="${w}" height="${h}" rx="5"/><text x="${x}" y="${y - h / 2 + (sub ? -2 : 4)}" class="t">${t}</text>${sub ? `<text x="${x}" y="${y - h / 2 + 12}" class="s">${sub}</text>` : ''}</g>`;
const tela = (w, h, corpo, nome) => `<svg class="schema" viewBox="0 ${-h} ${w} ${h}" style="width:${w}px" role="group" aria-label="${nome}">${punta}${corpo}</svg>`;

// i modelli di embedding non scelgono un token: danno un vettore per tutto il testo
const vettoriale = s => s.pooling > 0 || embedding();
const POOL = { 1: ['Media dei token', 'fa la media dei vettori di tutti i token'], 2: ['Primo token', 'tiene solo il vettore del primo token'], 3: ['Ultimo token', 'tiene solo il vettore dell\'ultimo token, l\'unico che ha potuto guardare tutto il testo'] };
const pool = s => POOL[s.pooling] || ['Riduzione a un vettore', 'riduce i vettori dei token a uno solo; il file non dice come'];
function torre(s, b) { // tutto il modello, col blocco scelto al centro
  const W = 440, cx = 240, xr = 92, o = []; let y = -8;
  const su = (h = 18) => { o.push(lin(`M${cx} ${y}V${y - h}`)); y -= h; };
  const box = (id, t, sub, c, h = sub ? 40 : 28, w = 200) => { o.push(scat(cx, y, w, h, t, sub, c, `data-nodo="${id}" tabindex="0" role="button" aria-label="${t}" ${S.nodo === id ? 'data-sel' : ''}`)); y -= h; };
  const f = s.flussi || 1, N = s.norma;
  const sotto = (id, t, sub, c, prima, dopo, somma) => { // un ramo: copia dal residuo, lavora, somma
    const y0 = y - 6; o.push(lin(`M${cx} ${y}V${y0}`, 'np')); y = y0;
    su(14);
    if (s.residuo_attention && !(id === 'mix' && b === s.blocchi[0])) { box('resat', 'Attention sui residui', 'sceglie fra le uscite precedenti', 'res'); su(14); }
    if (prima) { const tre = id === 'mix' && b.norme_qkv; box('norm', N, tre ? 'una per Q, una per K, una per V' : '', 'norm', tre ? 40 : 24); su(14); }
    box(id, t, sub, c, 46); su(14); if (dopo) { box('norm', N, '', 'norm', 24); su(14); }
    const yp = y - 11;
    for (let k = 0; k < f; k++) o.push(lin(`M${cx} ${y0 - k * 3}H${xr - k * 5}V${yp + (k - (f - 1) / 2) * 3}H${cx - 12}`, `res ${k ? 'np' : ''}`));
    o.push(`<g class="nodo piu" data-nodo="res" tabindex="0" role="button" aria-label="Somma al residuo" ${S.nodo === 'res' ? 'data-sel' : ''}><circle cx="${cx}" cy="${yp}" r="11"/><path d="M${cx - 6} ${yp}h12M${cx} ${yp - 6}v12"/></g>`);
    y = yp - 11;
    if (somma) { su(14); box('norm', N, '', 'norm', 24); }
  };
  o.push(`<text x="${cx}" y="${y}" class="s">il tuo testo</text>`); y -= 16; su(14);
  box('token', 'Tokenizzatore', `vocabolario di ${num(s.V, 0)} voci`, 'tok'); const yRit = y + 20; su();
  box('emb', 'Embedding', `un vettore di ${num(s.d, 0)} numeri per token`, 'tok'); if (s.norma_emb) { su(14); box('normi', `${N} iniziale`, '', 'norm', 24); } su(30);
  const fondo = y + 12; let mix = TIPI[b.mix] || IGNOTO, ffn = TIPI[b.ffn];
  if (b.memoria) sotto('mem', 'Memoria di n-grammi', 'posizione nel blocco dedotta', 'q', false, false);
  sotto('mix', mix[1], { piena: s.H && `${s.H} head`, finestra: s.finestra && `ultimi ${num(s.finestra, 0)} token`, lineare: 'riassunto di dimensione fissa', ssm: 'stato di dimensione fissa' }[b.mix] || '', mix[2], b.norme.prima_mix, b.norme.dopo_mix, b.norme.somma_mix);
  if (ffn) sotto('ffn', ffn[1], b.ffn === 'esperti' ? s.esperti && `${s.esperti.attivi ?? '?'} attivi su ${s.esperti.n}` : s.d_ff ? `${num(s.d_ff, 0)} neuroni` : '', ffn[2], b.norme.prima_ffn, b.norme.dopo_ffn, b.norme.somma_ffn);
  const cima = y - 8, uguali = s.blocchi.filter(x => x.mix === b.mix && x.ffn === b.ffn && x.memoria === b.memoria).length;
  o.unshift(`<rect class="cornice" x="62" y="${cima}" width="${W - 62 - 62}" height="${fondo - cima}" rx="12"/>`);
  o.push(`<text x="30" y="${(cima + fondo) / 2}" class="nx">×${uguali}</text><text x="30" y="${(cima + fondo) / 2 + 16}" class="s">su ${s.blocchi.length}</text>`);
  const g = s.giro; if (g && b.strati[0] >= g.da && b.strati[0] <= g.a) o.push(lin(`M${cx + 60} ${cima - 6}H${W - 48}V${fondo + 8}H${cx + 8}`, 'giri'), ['layer', `${g.da}-${g.a}:`, `${g.volte} giri`].map((t, i) => `<text x="${W - 66}" y="${(cima + fondo) / 2 + i * 13 - 13}" class="s" style="text-anchor:end">${t}</text>`).join(''));
  su(28);
  const unione = () => { if (f > 1) { box('unione', `Unisce i ${f} flussi`, '', 'res', 24); su(); } };
  if (!s.norma_su_flussi) unione();
  if (s.norma_finale) { box('normf', `${N} finale`, '', 'norm', 24); su(); }
  if (s.norma_su_flussi) unione();
  if (vettoriale(s)) {
    box('pool', pool(s)[0], 'da un vettore per token a uno solo', 'usc'); su(); box('unita', 'Lunghezza 1', 'fuori dalla rete', 'norm'); su(); box('vett', 'Vettore del testo', `${num(s.d, 0)} numeri`, 'usc');
    return tela(W, -y + 8, o.join(''), `Schema di ${esc(S.modello)}, layer ${b.strati[0]}`);
  }
  if (decisione()) {
    box('uscita', 'Lineare', `${num(s.d, 0)} → ${num(s.V, 0)} logit`, 'usc'); su(); box('opz', 'Solo le opzioni', 'passaggio dedotto', 'norm'); su(); box('softo', 'Softmax', 'una probabilità per opzione', 'usc'); su(); box('risp', 'Risposta', 'fuori dalla rete', 'tok');
    return tela(W, -y + 8, o.join(''), `Schema di ${esc(S.modello)}, layer ${b.strati[0]}`);
  }
  box('uscita', 'Lineare', `${num(s.d, 0)} → ${num(s.V, 0)} logit`, 'usc'); su(); box('soft', 'Softmax', 'una probabilità per token', 'usc'); su(); box('scelta', 'Campionamento', 'fuori dalla rete', 'tok');
  o.push(lin(`M${cx + 100} ${y + 20}H${W - 14}V${yRit}H${cx + 104}`, 'rit'), `<text x="${W - 22}" y="${cima - 60}" class="s" style="text-anchor:end">il token nuovo</text><text x="${W - 22}" y="${cima - 47}" class="s" style="text-anchor:end">rientra</text>`);
  return tela(W, -y + 8, o.join(''), `Schema di ${esc(S.modello)}, layer ${b.strati[0]}`);
}

function dentroMix(s, b) { // Q, K, V e come si incontrano
  const W = 480, q = 90, k = 230, v = 385, o = []; let y = -8;
  const colonna = (x, y0, l) => l.filter(Boolean).reduce((yy, [t, sub, c]) => { o.push(lin(`M${x} ${yy}V${yy - 14}`)); o.push(scat(x, yy - 14, 118, sub ? 38 : 26, t, sub, c)); return yy - 14 - (sub ? 38 : 26); }, y0);
  const sopra = (x, l) => { y = colonna(x, y, l); };
  if (!['piena', 'finestra', 'lineare', 'ssm'].includes(b.mix)) return '';
  const pre = b.norme.prima_mix ? 'dal residuo, normalizzato' : 'dal residuo';
  if (b.mix === 'ssm') {
    o.push(`<text x="${k}" y="${y}" class="s">${pre}</text>`); y -= 16;
    sopra(k, [['Proiezione', '', 'norm'], b.conv && ['Convoluzione', 'mescola i token vicini', 'norm'], ['Stato', 'dimentica e aggiorna', 'lin'], ['Proiezione d\'uscita', '', 'att']]);
    return tela(W, -y + 14, o.join(''), 'Interno del layer state space') + '<p class="nota">Ordine dei passaggi dedotto: dal file si sa quali pezzi ci sono, non in che punto lavorano.</p>';
  }
  const completa = b.mix !== 'lineare', scelta = b.indice && s.scelti;
  o.push(`<text x="${k}" y="${y}" class="s">${b.norme_qkv ? 'dal residuo' : pre}</text>`); y -= 16; o.push(lin(`M${k} ${y}V${y - 10}`, 'np')); y -= 10; o.push(lin(`M${q} ${y}H${v}`, 'np'));
  const y0 = y; let ykv = y0;
  if (scelta) { // l'indice ha pesi suoi e lavora prima: K e V servono solo per i token scelti
    ykv = y0 - 54; o.push(lin(`M${(k + v) / 2} ${y0}V${y0 - 14}`), scat((k + v) / 2, y0 - 14, 273, 40, 'Indice', `sceglie i ${num(s.scelti, 0)} token più promettenti`, 'norm'));
  }
  const cv = c => b.conv_su.includes(c) && ['Convoluzione', 'token vicini', 'norm'], ni = b.norme_qkv && ['Norm', 'una per ciascuno', 'norm'];
  const poi = [b.qk_norm && ['Norm', '', 'norm'], b.limite_qk && ['Limite', 'lunghezza massima', 'norm'], completa && s.posizione === 'rope' && ['RoPE', 'posizione', 'norm']];
  const yq = colonna(q, y0, [ni, ['W_Q', 'che cosa cerco', 'q'], cv('q'), ...poi]);
  const yk = colonna(k, ykv, [ni, ['W_K', 'che cosa offro', 'k'], cv('k'), ...poi]);
  const yv = colonna(v, ykv, [ni, ['W_V', 'che cosa consegno', 'v'], cv('v')]);
  y = Math.min(yq, yk);
  const largo = (x, w, t, sub, c) => { const h = sub ? 40 : 28; o.push(scat(x, y, w, h, t, sub, c)); y -= h; }, su = x => { o.push(lin(`M${x} ${y}V${y - 14}`)); y -= 14; };
  const xm = (q + k) / 2;
  if (completa) {
    o.push(lin(`M${q} ${yq}V${y - 14}`), lin(`M${k} ${yk}V${y - 14}`)); y -= 14;
    largo(xm, 258, 'Q · K', scelta ? 'solo con i token scelti' : 'ogni token confrontato con gli altri', 'att'); su(xm);
    if (s.posizione === 'relativa') { largo(xm, 258, '+ punteggio della distanza', '', 'norm'); su(xm); }
    largo(xm, 258, 'Scala', s.scala ? `diviso ${num(1 / s.scala, 0)}` : S.raggi && s.hd ? `diviso √${s.hd}` : '', 'norm'); su(xm);
    if (s.causale) { largo(xm, 258, 'Maschera', b.mix === 'finestra' ? `niente futuro, solo gli ultimi ${num(s.finestra, 0)}` : 'niente futuro', 'norm'); su(xm); }
    largo(xm, 258, 'Softmax', 'i punteggi diventano pesi: somma 100%', 'att');
    o.push(lin(`M${xm} ${y}V${y - 14}`), lin(`M${v} ${yv}V${y - 14}`)); y -= 14;
    largo((q + v) / 2, 414, 'Pesi · V', 'media dei V, secondo i pesi', 'att');
  } else {
    o.push(lin(`M${q} ${yq}V${y - 26}`), lin(`M${k} ${yk}V${y - 26}`), lin(`M${v} ${yv}V${y - 26}`)); y -= 26;
    const ys = y; largo((q + v) / 2, 414, 'Riassunto', 'K e V lo aggiornano, Q lo legge', 'lin');
    o.push(lin(`M${v + 40} ${ys - 40}V${ys - 56}H${v + 78}V${ys - 20}H${v + 62}`, 'giri'), `<text x="${v + 34}" y="${ys - 48}" class="s" style="text-anchor:end">passa al token dopo</text>`); y -= 8; o.push(lin(`M${k} ${y + 8}V${y}`, 'np'));
  }
  const xc = k; su(xc);
  const head = completa ? s.H : s.lineare?.Hv || s.lineare?.H;
  if (b.norma_uscita) { largo(xc, 230, 'Norm', '', 'norm'); su(xc); }
  if (head) { largo(xc, 230, `Unisce le ${head} head`, '', 'norm'); su(xc); }
  if (b.cancello) { largo(xc, 230, 'Cancello', 'quanta parte far passare', 'norm'); su(xc); }
  largo(xc, 230, 'W_O', `torna a ${num(s.d, 0)} numeri`, 'att'); su(xc); o.push(`<text x="${xc}" y="${y - 5}" class="s">al residuo</text>`);
  const dedotti = [b.cancello && 'il cancello', b.conv_su.length && 'le convoluzioni', b.limite_qk && 'il limite di lunghezza', b.norma_uscita && 'la norm d\'uscita'].filter(Boolean).join(', ');
  return tela(W, -y + 18, o.join(''), `Interno: ${TIPI[b.mix][1]}`) + (dedotti ? `<p class="nota">Posizione dedotta per ${dedotti}: il file dice quali pezzi ci sono, non in che punto lavorano.</p>` : '');
}
function dentroFfn(s, b) {
  const W = 480, cx = 230, o = []; let y = -8;
  const largo = (x, w, t, sub, c) => { const h = sub ? 40 : 28; o.push(scat(x, y, w, h, t, sub, c)); y -= h; }, su = (x = cx) => { o.push(lin(`M${x} ${y}V${y - 14}`)); y -= 14; };
  const E = b.ffn === 'esperti' && s.esperti, dff = E ? E.d_ff : s.d_ff, dentro = E && E.latente || s.d;
  const att = { silu: 'SiLU', gelu: 'GELU', gelu_pytorch_tanh: 'GELU', relu: 'ReLU', squared_relu: 'ReLU al quadrato' }[s.attivazione] || (S.raggi && S.dati?.scheda?.attivazione) || 'Attivazione';
  o.push(`<text x="${cx}" y="${y}" class="s">${b.norme.prima_ffn ? 'dal residuo, normalizzato' : 'dal residuo'}</text>`); y -= 16;
  if (E) {
    su(); largo(cx, 290, 'Router', `sceglie ${E.attivi ?? 'alcuni'} esperti su ${E.n}`, 'esp'); su();
    if (E.latente) { largo(cx, 290, 'Riduzione', `${num(s.d, 0)} → ${num(E.latente, 0)} numeri`, 'norm'); su(); }
    const y1 = y, nomi = ['1', '2', '3', '4', '…', E.n]; o.push(lin(`M50 ${y}H410`, 'np'));
    nomi.forEach((n, i) => { const x = 50 + i * 72, acceso = i === 1 || i === 3; o.push(lin(`M${x} ${y1}V${y1 - 14}`, acceso ? '' : 'spento np'), `<g class="${acceso ? '' : 'spento'}">${scat(x, y1 - 14, 58, 30, n, '', 'esp')}</g>`, lin(`M${x} ${y1 - 44}V${y1 - 58}`, acceso ? 'np' : 'spento np')); });
    y = y1 - 58; o.push(lin(`M50 ${y}H410`, 'np')); su(); largo(cx, 290, 'Somma pesata', 'dei soli esperti accesi', 'esp');
    if (b.norma_esperti) { su(); largo(cx, 290, 'Norm', '', 'norm'); }
    if (E.latente) { su(); largo(cx, 290, 'Espansione', `${num(E.latente, 0)} → ${num(s.d, 0)} numeri`, 'norm'); }
    if (E.comune) { su(); largo(cx, 290, '+ esperto comune', 'acceso per ogni token', 'esp'); }
    su(); o.push(`<text x="${cx}" y="${y - 5}" class="s">al residuo</text>`);
    const alto = tela(W, -y + 16, o.join(''), 'Interno degli esperti'); o.length = 0; y = -8;
    return alto + `<p class="nota">Gli esperti accesi nel disegno sono un esempio. ${esperti() ? '<button class="link" data-vai="router">Guarda quelli scelti davvero per la tua frase</button>' : 'Per vedere le scelte vere servono i calcoli interni: prova <code>granite3.1-moe:1b</code>, scheda Router.'}</p>` + (b.scorciatoia ? '<p class="nota">Gli esperti hanno anche un secondo ingresso (nel file: shortcut_moe). Non è disegnato: il file non dice da dove legge.</p>' : '') + '<p><b>Dentro ogni esperto: una piccola MLP</b></p>' + rete(false);
  }
  return rete(true);
  function rete(intera) {
    if (!intera) { o.push(`<text x="${cx}" y="${y}" class="s">all'esperto</text>`); y -= 16; }
    const piu = `${num(dentro, 0)}${dff ? ` → ${num(dff, 0)}` : ''}`, c = intera ? 'mlp' : 'esp';
    if (b.rete_gate) {
      o.push(lin(`M${cx} ${y}V${y - 10}`, 'np'), lin(`M130 ${y - 10}H330`, 'np')); y -= 10; const y0 = y;
      o.push(lin(`M130 ${y0}V${y0 - 14}`), scat(130, y0 - 14, 150, 40, 'W_gate', piu, c), lin(`M130 ${y0 - 54}V${y0 - 68}`), scat(130, y0 - 68, 150, 28, att, '', 'norm'), lin(`M130 ${y0 - 96}V${y0 - 110}`), lin(`M330 ${y0}V${y0 - 14}`), scat(330, y0 - 14, 150, 40, 'W_up', piu, c), lin(`M330 ${y0 - 54}V${y0 - 110}`));
      y = y0 - 110; largo(cx, 350, '×', 'un ramo decide quanto dell\'altro far passare', 'norm');
    } else { su(); largo(cx, 230, 'W_up', piu, c); su(); largo(cx, 230, att, '', 'norm'); }
    su(); largo(cx, 230, 'W_down', `${dff ? num(dff, 0) + ' → ' : ''}${num(dentro, 0)}`, c); su(); o.push(`<text x="${cx}" y="${y - 5}" class="s">${intera ? 'al residuo' : 'alla somma pesata'}</text>`);
    return tela(W, -y + 18, o.join(''), 'Interno della MLP');
  }
}
function tensoriDi(b, parti) { // la prova: i pesi che ci sono davvero nel file
  const t = b.tensori.filter(x => parti.includes(x[0])); if (!t.length) return '';
  return `<details><summary>I pesi veri di questo pezzo, nel layer ${b.strati[0]}</summary><div class="scx"><table><thead><tr><th>Nome nel file</th><th>Forma</th></tr></thead><tbody>${t.map(([, n, f, c]) => `<tr><td class="mono">${esc(n)}${c > 1 ? ` (${c})` : ''}</td><td class="n">${f.map(x => num(x, 0)).join(' × ') || '1'}</td></tr>`).join('')}</tbody></table></div></details>`;
}
function pannello(s, b) { // il pezzo scelto nello schema
  const d = S.dati, T = d.ids?.length, apri = (k, t) => `<button class="link" data-vai="${k}">${t}</button>`, f = d.logit.length ? filtra(d.logit, SPENTO, []) : null, l = b.strati[0];
  const conta = k => { const c = document.createElement('div'); c.innerHTML = cartaTipo(s, k); return c.querySelector('p').innerHTML; };
  const n = { token: ['Tokenizzatore', `<p>Spezza il testo in pezzi presi da un vocabolario fisso di ${num(s.V, 0)} voci. Il modello non vede lettere, solo i numeri dei pezzi.</p>${T ? `<p>Gli ultimi della tua frase: ${d.ids.slice(-5).map(i => `<code>${esc(vedi(nome(i)))}</code> <span class="mono tenue">#${i}</span>`).join(' ')}</p>` : ''}`],
    emb: ['Embedding', `<p>Ogni numero sceglie una riga di una tabella da ${forma(s.V, s.d)}. Quella riga è il vettore del token: dice quale token è, ma non sa nulla di quelli vicini.</p>${T ? `<p>La tua frase diventa una matrice ${forma(T, s.d)}.</p>` : ''}`],
    norm: [s.norma, `<p>Riporta ogni vettore a una scala standard, così i conti restano stabili anche dopo decine di blocchi.</p><p>In questo blocco si trova: ${[['prima_mix', 'prima dell\'attention'], ['dopo_mix', 'dopo l\'attention'], ['prima_ffn', 'prima della parte che elabora'], ['dopo_ffn', 'dopo la parte che elabora'], ['somma_mix', 'dopo la prima somma al residuo'], ['somma_ffn', 'dopo la seconda somma al residuo']].filter(x => b.norme[x[0]]).map(x => x[1]).join(', ')}.</p>${tensoriDi(b, ['norm'])}`],
    res: ['Somma al residuo', `<p>La linea a sinistra è il <b>residuo</b>: aggira ogni pezzo e porta avanti il vettore com'era. Il pezzo aggiunge la sua parte, senza sostituire niente. Senza questa scorciatoia sarebbe molto difficile addestrare reti così profonde.</p>${s.flussi ? `<p>In questo modello le linee sono ${s.flussi}: i flussi scendono in parallelo e ogni pezzo impara da quali leggere e in quali scrivere.</p>` : ''}${s.residuo_attention ? '<p>Qui la somma non è l\'unica via: un\'attention sceglie quali uscite dei blocchi precedenti riprendere.</p>' : ''}${tensoriDi(b, ['collegamenti'])}`],
    mem: ['Memoria di n-grammi', `<p>Una grande tabella riconosce sequenze di token vicini e aggiunge un vettore già pronto: ${mil(s.parti.memoria || 0)} di parametri, consultati e non calcolati.</p>${tensoriDi(b, ['memoria'])}`],
    mix: [(TIPI[b.mix] || IGNOTO)[1], TIPI[b.mix] ? `<p>${conta(b.mix)}</p>${dentroMix(s, b)}${S.raggi ? `<p><button class="link" data-strato="${l}" data-scheda="attention">Vedi Q, K e V calcolati sulla tua frase, layer ${l}</button></p>` : ''}${tensoriDi(b, ['attention', 'lineare', 'ssm'])}` : `<p>Questo tipo di layer non è fra quelli che LLM Anatomy riconosce.</p>${tensoriDi(b, ['altro'])}`],
    ffn: [(TIPI[b.ffn] || IGNOTO)[1], b.ffn ? `<p>${conta(b.ffn)}</p>${dentroFfn(s, b)}${S.raggi ? `<p><button class="link" data-strato="${l}">Vedi i valori calcolati sulla tua frase, layer ${l}</button></p>` : ''}${tensoriDi(b, ['mlp', 'esperti'])}` : ''],
    unione: [`Unisce i ${s.flussi} flussi`, `<p>Dopo l'ultimo blocco i ${s.flussi} flussi paralleli del residuo diventano di nuovo un solo vettore per token, con proporzioni imparate in addestramento.</p>`],
    resat: ['Attention sui residui', '<p>Di solito un pezzo riceve la somma di tutto quello che è stato scritto prima. Qui invece un\'attention sceglie quali uscite dei blocchi precedenti riprendere, e in che misura.</p>' + (b.norme_qkv ? '<p>In questo layer la scelta è fatta tre volte: Q, K e V leggono ognuno una miscela propria.</p>' : '') + '<p class="nota">Dedotto dai nomi e dalle forme dei pesi: la posizione esatta non è scritta nel file.</p>'],
    normi: [`${s.norma} iniziale`, '<p>Riporta gli embedding a una scala standard prima del primo blocco.</p>'],
    normf: [`${s.norma} finale`, '<p>L\'ultima normalizzazione, dopo tutti i blocchi. ' + (vettoriale(s) ? '' : 'Da qui in poi conta solo il vettore dell\'ultimo token.') + '</p>'],
    opz: ['Solo le opzioni', `<p>Invece di considerare tutte le ${num(s.V, 0)} voci del vocabolario, tiene soltanto i punteggi delle opzioni che hai dato.</p><p class="nota">Dedotto: nel file non ci sono pesi dedicati alla decisione, quindi la risposta passa per la normale uscita sul vocabolario. Come Ollama ne ricavi le probabilità non è scritto nel file.</p>`],
    softo: ['Softmax', '<p>Trasforma i punteggi delle opzioni in probabilità che sommano a 100%.</p>'],
    risp: ['Risposta', '<p>La probabilità di ogni opzione. Non c\'è un token che rientra dal basso: basta una lettura del testo, per questo è veloce.</p>'],
    pool: [pool(s)[0], `<p>Dopo l'ultimo blocco c'è un vettore per ogni token. Questo passo ${pool(s)[1]}.</p><p>Qui un modello che scrive confronterebbe il vettore con tutto il vocabolario per scegliere il prossimo token. Questo modello si ferma prima.</p>`],
    unita: ['Lunghezza 1', '<p>Ollama divide il vettore per la sua lunghezza. Così, per confrontare due testi, conta solo la direzione dei loro vettori.</p>'],
    vett: ['Vettore del testo', `<p>${num(s.d, 0)} numeri che riassumono il significato del testo. Testi simili danno vettori vicini: serve per cercare documenti, raggrupparli o trovare quelli che si somigliano.</p>`],
    uscita: ['Lineare', `<p>Confronta il vettore finale con una riga per ogni token del vocabolario: ne escono ${num(s.V, 0)} punteggi, i <b>logit</b>. ${s.legato ? 'Usa la stessa tabella degli embedding.' : 'Usa una tabella sua, diversa da quella degli embedding.'}</p>`],
    soft: ['Softmax', `<p>Trasforma i punteggi in probabilità che sommano a 100%.</p>${f ? `<p>Sulla tua frase, in testa:</p>${[0, 1, 2, 3, 4].filter(j => j < f.ord.length).map(j => { const p = S.raggi ? f.p[j] : Math.exp(d.logit[f.ord[j]]); return `<div class="alt p-usc"><code>${esc(vedi(nomeQui(f.ord[j])))}</code><div class="barra"><i style="width:${p * 100}%"></i></div><span class="mono">${pct(p)}</span></div>`; }).join('')}` : ''}<p>${apri('prossimo', 'Vedi la classifica')}</p>`],
    scelta: ['Campionamento', `<p>Non fa parte della rete: estrae un token secondo le probabilità. Il token si aggiunge al testo e il giro ricomincia dal basso. Una risposta lunga è questo ciclo ripetuto centinaia di volte.</p><p><button class="link" id="uno-mappa">Estrai un token e rifai il giro</button> · ${apri('sampling', 'Come si sceglie')}</p>`] };
  const [t, x] = n[S.nodo] || n.mix; return `<h3>${t}</h3>${x}`;
}
function disegnaSchema(s) {
  S.blocco = Math.min(S.blocco, s.blocchi.length - 1); const b = s.blocchi[S.blocco];
  $('#titolo-b').textContent = `Layer ${b.strati.join(' e ')}: ${(TIPI[b.mix] || IGNOTO)[1]}${b.ffn ? ' + ' + TIPI[b.ffn][1] : ''}`;
  $('#torre').innerHTML = torre(s, b);
  if (!$(`#torre [data-nodo="${S.nodo}"]`)) { S.nodo = 'mix'; $('#torre').innerHTML = torre(s, b); } // pezzo assente in questo blocco o modello
  $('#pannello').innerHTML = pannello(s, b);
  document.querySelectorAll('[data-blocco]').forEach(e => e.setAttribute('aria-pressed', +e.dataset.blocco === S.blocco));
}
function confronto2017(s) { // che cosa e' cambiato rispetto alla figura di "Attention Is All You Need"
  const mix = tipiDi(s, 'mix'), n = s.blocchi, prima = n.every(b => b.norme.prima_mix), dopo = n.some(b => b.norme.dopo_mix);
  const r = [['Struttura', 'Encoder e decoder, per tradurre', decisione() ? 'Solo decoder: sceglie fra opzioni date' : !s.causale ? 'Solo encoder: legge in entrambe le direzioni e dà un vettore' : vettoriale(s) ? 'Solo decoder, senza l\'uscita: dà un vettore, non un testo' : 'Solo decoder: continua un testo'], ['Blocchi', '6 + 6, tutti uguali fra loro', `${n.length}${new Set(n.map(b => b.mix + b.ffn)).size > 1 ? `, di ${new Set(n.map(b => b.mix + b.ffn)).size} tipi diversi` : ', tutti uguali'}${s.giro ? `, in parte ripetuti ${s.giro.volte} volte` : ''}`],
    ['Attention', 'Completa, 8 head', mix.map(k => TIPI[k][1].toLowerCase()).join(' e ') + (s.Hkv < s.H ? `; ${s.H} head di Q su ${s.Hkv} di K e V` : '')], ['Posizione', 'Sommata agli embedding', { rope: 'Rotazione di Q e K (RoPE)', relativa: 'Punteggio per ogni distanza', sommata: 'Sommata agli embedding, come nel 2017', nessuna: 'Non indicata all\'attention completa (NoPE)' }[s.posizione] || 'Non indicata nel file'],
    ['Normalizzazione', 'LayerNorm, dopo la somma', `${s.norma}, ${n.every(b => b.norme.somma_mix) ? 'dopo la somma, come nel 2017' : prima && dopo ? 'prima e dopo ogni pezzo' : prima ? 'prima di ogni pezzo' : 'dopo ogni pezzo'}`], ['Elaborazione', 'MLP a due strati con ReLU', tipiDi(s, 'ffn').map(k => k === 'mlp' ? (n.some(b => b.ffn === 'mlp' && b.rete_gate) ? 'MLP con cancello' : 'MLP') : `${s.esperti?.n ?? ''} esperti`).join(' e ')]];
  return `<h3>Che cosa è cambiato dalla figura del 2017</h3><p>Lo schema segue la stessa logica della celebre figura di "Attention Is All You Need". Queste sono le differenze di ${esc(S.modello)}.</p><div class="scx"><table><thead><tr><th></th><th>Transformer originale</th><th>${esc(S.modello)}</th></tr></thead><tbody>${r.map(x => `<tr><td><b>${x[0]}</b></td><td>${x[1]}</td><td>${x[2]}</td></tr>`).join('')}</tbody></table></div>`;
}

VISTE.mappa = async v => {
  const m = S.modello, d = S.dati;
  if (!S.strutture[m]) v.innerHTML = '<p class="nota">Leggo la struttura del modello…</p>';
  let s; try { s = await strutturaDi(m); } catch (e) { if (S.modello === m && S.scheda === 'mappa') v.innerHTML = `<h2>Architettura</h2><p>Non riesco a leggere la struttura di ${esc(m)}: ${esc(e.message)}</p>`; return; }
  if (S.modello !== m || S.scheda !== 'mappa' || S.dati !== d) return;
  const L = s.blocchi.length, mx = d.misure && Math.max(...d.misure.flatMap(x => [x[1], x[2]])), P = s.parti, note = noteBlocco(s);
  const voci = [['embedding', 'Embedding', 'tok', 'una riga per ogni token del vocabolario'], ['attention', 'Attention', 'att', 'le matrici di Q, K, V e dell\'uscita'], ['lineare', 'Attention lineare', 'lin', 'le matrici che aggiornano il riassunto'], ['ssm', 'State space', 'lin', 'le matrici che aggiornano lo stato'], ['mlp', 'MLP', 'mlp', 'i neuroni che elaborano ogni token'],
    ['esperti', 'Esperti', 'esp', 'le MLP piccole e chi le sceglie'], ['memoria', 'Memoria di n-grammi', 'q', 'tabella di sequenze di token'], ['collegamenti', 'Collegamenti', 'res', 'gestiscono i flussi del residuo'], ['norm', 'Normalizzazioni', 'norm', 'fattori di scala'], ['altro', 'Non riconosciuti', 'norm', 'pezzi che LLM Anatomy non sa descrivere'], ['uscita', 'Uscita', 'usc', 'una riga per ogni token del vocabolario']].filter(x => P[x[0]]);
  v.innerHTML = `<h2>L'architettura di ${esc(m)}</h2>
    <p>Lo schema si legge <b>dal basso verso l'alto</b>: il testo entra sotto, ${vettoriale(s) ? 'un vettore che ne riassume il significato' : decisione() ? 'la probabilità di ogni opzione' : 'la probabilità del prossimo token'} esce sopra. È disegnato con i dati del file di ${esc(m)}: ogni pezzo c'è solo se c'è nel modello.${S.raggi || !d.logit.length ? '' : ' Ollama non mostra i calcoli interni, quindi i valori sulla tua frase si vedono solo all\'uscita.'}</p>
    <h3>1. Scegli un layer</h3><p class="nota">I ${L} blocchi, nell'ordine reale${s.numerati && s.numerati !== L ? `. Il file numera attention e MLP separatamente e ne conta ${s.numerati}` : ''}.</p>${filaBlocchi(s, true)}
    <h3>2. Guarda com'è collegato, e clicca un pezzo per aprirlo</h3><p class="nota" id="titolo-b"></p>
    <div class="mappa"><div class="scx" id="torre"></div><div id="pannello" aria-live="polite"></div></div>
    ${note.length ? `<h3>Particolarità di questo modello</h3><ul>${note.map(x => `<li>${x}</li>`).join('')}</ul>` : ''}
    ${confronto2017(s)}
    ${S.raggi ? `<h3>Chi scrive di più sulla tua frase</h3><p class="nota">Quanto aggiungono al residuo dell'ultimo token <span class="lg a"></span> attention e <span class="lg m"></span> MLP in ogni layer. Clic per aprire i valori.</p>
    <div class="pila" style="margin-left:0">${d.misure.map((x, l) => `<button data-strato="${l}" aria-label="Apri il layer ${l}" title="layer ${l} · attention ${num(x[1], 1)} · MLP ${num(x[2], 1)}"><span><i style="height:${x[1] / mx * 100}%"></i><i class="m" style="height:${x[2] / mx * 100}%"></i></span>${l}</button>`).join('')}</div>` : ''}
    <h3>Dove stanno i ${mil(s.par)} di parametri</h3><p class="nota">I parametri sono i numeri imparati in addestramento: restano fissi mentre il modello scrive.</p>
    <div class="scx"><table><thead><tr><th>Parte</th><th>Parametri</th><th>Quota</th><th style="width:30%"></th><th>Che cosa sono</th></tr></thead><tbody>${voci.map(([k, t, c, x]) => `<tr class="p-${c}"><td><b class="eti">${t}</b></td><td class="n">${mil(P[k])}</td><td class="n">${pct(P[k] / s.par)}</td><td><div class="barra"><i style="width:${P[k] / s.par * 100}%"></i></div></td><td>${x}</td></tr>`).join('')}</tbody></table></div>
    ${Object.keys(s.extra).length ? `<p class="nota">Il file contiene anche parti fuori da questo percorso: ${[s.extra.sensi && `${mil(s.extra.sensi)} di parametri per immagini o audio`, s.extra.futuro && `${mil(s.extra.futuro)} per provare a prevedere più token alla volta e andare più veloce`].filter(Boolean).join('; ')}.</p>` : ''}
    ${fonte()}${S.raggi ? codice('avanti') : ''}`;
  disegnaSchema(s);
};

VISTE.prossimo = v => {
  const d = S.dati;
  v.innerHTML = `<h2>Prossimo token</h2><div class="con-lato"><div>
    <div class="sommario" id="somma"></div>
    <div class="riga"><label for="n-cont">Continuazioni</label><select id="n-cont">${[1, 2, 4, 6, 8].map(n => `<option ${n === S.n ? 'selected' : ''}>${n}</option>`).join('')}</select>
      <label for="max">Token massimi</label><input type="number" id="max" min="1" max="1024" value="${S.max}" style="width:90px">
      <button class="primo" id="genera">${stop ? 'Ferma' : 'Genera'}</button></div>
    <div id="cont"></div>
    <div class="riga" style="margin:16px 0 8px"><input type="text" id="cerca" placeholder="Cerca un token o #ID" value="${esc(S.cerca)}" style="flex:1" aria-label="Cerca un token">
      <select id="filtro" aria-label="Quali token"><option value="tutti">Tutti i token</option><option value="tenuti">Solo i tenuti</option><option value="tagliati">Solo i tagliati</option></select></div>
    <p class="nota"><span id="quanti"></span>. Fai clic su una riga per aggiungere quel token alla risposta.</p>
    <div class="scx"><div style="min-width:620px"><div class="griglia-t intesta"><span>#</span><span>Token</span><span>Logit</span><span>Probabilità</span><span>Relativa</span><span>Dopo i filtri</span></div>
    <div class="scorri" id="scorri" tabindex="0"><div id="corpo"></div></div></div></div></div>
    <aside class="lato"><div class="testa"><h3>Campionamento</h3><button class="link" id="reset">Ripristina</button></div>
    <p class="nota">Dai logit al token, in quest'ordine: penalità, top-k, temperatura, top-p, min-p. Poi si estrae a sorte fra i rimasti.</p><div id="manopole"></div></aside></div>`;
  manopole();
  $('#filtro').value = S.filtro;
  $('#scorri').onscroll = righe;
  classifica(); continuazioni();
};
let F = null, elenco = [];
function classifica() {
  const d = S.dati; if (!d || S.scheda !== 'prossimo' || !$('#somma')) return;
  F = filtra(d.logit, S.conf, (d.ids || []).slice(-64));
  if (!d.logit.length) { $('#somma').innerHTML = '<p>Il modello considera conclusa la risposta: non c\'è un prossimo token.</p>'; return; }
  let H = 0; for (const p of F.p) if (p > 0) H -= p * Math.log(p);
  const soglia = S.conf.min_p * F.p[0];
  $('#somma').innerHTML = `<div class="grosso">${num(F.tieni, 0)} token in gioco</div><span class="nota">${S.raggi ? `su ${num(F.ord.length, 0)} del vocabolario` : 'sui primi 20 dati da Ollama: percentuali ricalcolate fra questi, quindi più alte del vero'}</span>
    <div class="barra"><i style="width:${F.massa * 100}%"></i></div>
    <p class="nota">${pct(1 - F.massa)} di probabilità scartata${S.conf.min_p ? ` · soglia min-p ${pct(soglia)}` : ''} · incertezza: come scegliere fra ${num(Math.exp(H), 1)} token equiprobabili</p>`;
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
  $('#quanti').textContent = `${num(elenco.length, 0)} di ${num(n, 0)} token`;
  $('#corpo').style.height = elenco.length * 34 + 'px';
  righe();
}
function righe() {
  const s = $('#scorri'), da = Math.max(0, Math.floor(s.scrollTop / 34) - 5), a = Math.min(elenco.length, da + 25);
  let h = '';
  for (let r = da; r < a; r++) {
    const j = elenco[r], i = F.ord[j], ok = j < F.tieni;
    h += `<div class="griglia-t ${ok ? '' : 'fuori'} ${j === F.tieni - 1 && F.tieni < F.ord.length ? 'taglio' : ''}" style="top:${r * 34}px" data-agg="${i}" title="${S.raggi ? '#' + i : ''}${j === F.tieni - 1 ? ' · ultimo prima del taglio' : ''}"><span>${j + 1}</span><span class="tok">${esc(vedi(nomeQui(i)))}</span><span>${num(F.x[i])}</span><span class="pbar" style="--w:${F.p[j] / F.p[0] * 100}%">${pct(F.p[j])}</span><span>${pct(F.p[j] / F.p[0])}</span><span>${ok ? pct(F.p[j] / F.massa) : '–'}</span></div>`;
  }
  $('#corpo').innerHTML = h;
}
const tinta = r => r === 1 ? '' : `--s:${r == null || r > 20 ? 48 : r > 5 ? 30 : 14}%`;
const spanTok = (g, c, k) => `<span class="g" tabindex="0" data-g="${c},${k}" style="${tinta(g.rango)}">${esc(g.t)}</span>`;
function continuazioni() {
  const el = $('#cont'); if (!el) return;
  if (!S.cont.length) { el.innerHTML = ''; return; }
  el.innerHTML = `<p class="nota">Passa il mouse su un token per vedere le alternative. Più è colorato, più era in basso in classifica.${S.prefill ? ` Lettura iniziale: ${S.prefill.n_ctx} token in ${num(S.prefill.prefill, 0)} ms, KV cache ${num(S.prefill.kv_mb, 1)} MB; poi un token alla volta.` : ''}</p>
    <div class="cont">${S.cont.map((c, i) => `<div data-c="${i}"><small>#${i + 1} · <span class="fine">${c.g.length} token${c.fine ? ' · ' + c.fine : ''}</span></small><span class="pre">${esc(c.pre)}</span>${c.g.map((g, k) => spanTok(g, i, k)).join('')}</div>`).join('')}</div>`;
}
let tempi = [];
async function genera(n, corri) {
  if (stop) { stop.abort(); return; }
  const mio = stop = new AbortController(), temp = S.conf.temp || 1, pre = S.risposta, idsPre = S.ids;
  const cont = S.cont = Array.from({ length: corri ? 1 : n }, () => ({ pre, g: [], fine: '' })); S.prefill = null; tempi = [];
  $('#corri').textContent = 'Ferma'; $('#uno').disabled = true;
  if (S.scheda !== 'prossimo') { S.scheda = 'prossimo'; }
  disegna();
  try {
    await flusso('genera', richiesta({ conf: S.conf, n: corri ? 1 : n, max: S.max }), e => {
      if (S.cont !== cont) return mio.abort(); // testo o modello cambiati nel frattempo
      if (e.prefill != null) { S.prefill = e; continuazioni(); return; }
      const c = S.cont[e.c]; if (!c) return;
      const box = $(`#cont [data-c="${e.c}"]`);
      if (e.ms) { tempi.push(e.ms); if (tempi.length > 12) tempi.shift(); $('#r-vel').textContent = num(1000 * tempi.length / tempi.reduce((a, b) => a + b, 0), 1) + ' tok/s'; }
      if (e.fine) c.fine = e.fine;
      else { c.g.push({ ...e, temp }); box?.insertAdjacentHTML('beforeend', spanTok(c.g.at(-1), e.c, c.g.length - 1)); }
      if (box) $('.fine', box).textContent = `${c.g.length} token${c.fine ? ' · ' + c.fine : ''}`;
      if (corri && !e.fine) { S.risposta = pre + c.g.map(g => g.t).join(''); $('#risposta').value = S.risposta; }
    }, mio.signal);
  } catch (e) { if (e.name !== 'AbortError') avvisa(esc(e.message)); }
  for (const c of cont) if (!c.fine) c.fine = 'interrotta';
  stop = null; $('#corri').textContent = 'Continua';
  if (S.cont !== cont) { if (!occupato) { sinistra(); disegna(); } return; }
  if (corri) { if (S.raggi && idsPre) S.ids = [...idsPre, ...S.cont[0].g.map(g => g.id)]; aggiorna(); }
  else { $('#uno').disabled = false; disegna(); }
}

/* ---------- algoritmi di sampling ---------- */
const SPENTO = { temp: 1, top_k: 0, top_p: 1, min_p: 0, rep: 1 };
const ALGORITMI = [
  ['Greedy', 'Prende sempre il primo. Ripetibile, ma tende a girare in tondo.', 'argmax(logit)', { ...SPENTO, temp: 0 }],
  ['Campionamento puro', 'Estrae da tutta la distribuzione. La coda è enorme: ogni token è raro, ma insieme pesano.', 'softmax(logit)', { ...SPENTO }],
  ['Temperatura 0,7', 'Appuntisce la distribuzione senza scartare nessuno.', 'softmax(logit / 0,7)', { ...SPENTO, temp: .7 }],
  ['Top-k 40', 'Tiene un numero fisso di token, che il modello sia sicuro o no.', 'i primi 40', { ...SPENTO, top_k: 40 }],
  ['Top-p 0,9 (nucleus)', 'Tiene il gruppo più piccolo che copre il 90%. Si adatta all\'incertezza.', 'Σ p ≥ 0,9', { ...SPENTO, top_p: .9 }],
  ['Min-p 0,05', 'La soglia dipende dal primo: se il modello è sicuro taglia molto, se è incerto poco.', 'p ≥ 0,05 · p_max', { ...SPENTO, min_p: .05 }],
];
const recenti = () => (S.dati.ids || []).slice(-64);
VISTE.sampling = v => {
  const d = S.dati;
  if (!d.logit.length) { v.innerHTML = '<h2>Algoritmi di sampling</h2><p>Il modello considera conclusa la risposta: non c\'è un token da scegliere.</p>'; return; }
  const righeAlg = ALGORITMI.map(([t, x, form, c], i) => {
    const f = filtra(d.logit, c, []); let H = 0;
    for (let j = 0; j < f.tieni; j++) { const p = f.p[j] / f.massa; if (p > 0) H -= p * Math.log(p); }
    return `<tr><td><b>${t}</b><br><span class="nota">${x}</span></td><td><code>${form}</code></td><td class="n">${num(f.tieni, 0)}</td><td class="n">${pct(1 / f.massa * f.p[0])}</td><td class="n">${num(Math.exp(H), 1)}</td><td><button data-alg="${i}">Usa</button></td></tr>`;
  }).join('');
  v.innerHTML = `<h2>Dai logit al token scelto</h2><p>Il modello finisce il suo lavoro quando ha dato un punteggio (logit) a ogni token. Scegliere è un passo separato, fuori dalla rete: gli stessi logit, con un altro algoritmo, danno un altro testo.${S.raggi ? '' : ' Con questo modello si vedono solo i primi 20 token, quindi i numeri sono indicativi.'}</p>
    <div class="con-lato"><div><h3 style="margin-top:0">Che cosa fa ogni passaggio, sui primi 15 token</h3><p class="nota">Ogni colonna applica un filtro in più, da sinistra a destra. Le probabilità vengono ricalcolate fra i rimasti.</p>
    <div class="scx" id="passi"></div>
    <h3>L'estrazione</h3><p>Una probabilità del 20% vuol dire una volta su cinque, non "poco probabile". Provalo.</p><button id="mille" class="primo">Estrai 1.000 volte</button><div id="esito" class="scx"></div></div>
    <aside class="lato"><div class="testa"><h3>Parametri</h3><button class="link" id="reset">Ripristina</button></div><div id="manopole"></div></aside></div>
    <h3>Gli algoritmi a confronto, su questa frase</h3><p class="nota">"Scelte equivalenti" misura l'incertezza rimasta: fra quanti token ugualmente probabili è come scegliere. Cambia frase e guarda chi si adatta: top-k 40 tiene sempre 40 token, top-p e min-p no.</p>
    <div class="scx"><table><thead><tr><th>Algoritmo</th><th>Regola</th><th>Token in gioco</th><th>Prob. del primo</th><th>Scelte equivalenti</th><th></th></tr></thead><tbody>${righeAlg}</tbody></table></div>${codice('filtra')}`;
  manopole(); passi();
};
function passi() {
  const c = S.conf, d = S.dati, r = recenti(); if (!$('#passi')) return;
  const fasi = [['Partenza', {}], ['Penalità ' + num(c.rep), { rep: c.rep }], ['Top-k ' + (c.top_k || 'spento'), { top_k: c.top_k }], ['Temperatura ' + num(c.temp), { temp: c.temp }],
    ['Top-p ' + (c.top_p < 1 ? num(c.top_p) : 'spento'), { top_p: c.top_p }], ['Min-p ' + (c.min_p ? num(c.min_p, 3) : 'spento'), { min_p: c.min_p }]];
  let acc = { ...SPENTO };
  const col = fasi.map(([t, x]) => {
    acc = { ...acc, ...x }; const f = filtra(d.logit, acc, r), p = new Map();
    for (let j = 0; j < f.tieni; j++) p.set(f.ord[j], f.p[j] / f.massa);
    return { t, f, p };
  });
  const primi = [...col[0].f.ord].slice(0, 15), mx = Math.max(...col.map(k => k.f.p[0] / k.f.massa));
  $('#passi').innerHTML = `<table><thead><tr><th>Token</th><th>Logit</th>${col.map(k => `<th>${k.t}</th>`).join('')}</tr></thead><tbody>
    ${primi.map(i => `<tr><td class="tok">${esc(vedi(nomeQui(i)))}</td><td class="n">${num(d.logit[i])}</td>${col.map(k => k.p.has(i) ? `<td class="n pbar" style="--w:${k.p.get(i) / mx * 100}%">${pct(k.p.get(i))}</td>` : '<td class="n" style="color:var(--caldo)">fuori</td>').join('')}</tr>`).join('')}
    <tr><td colspan="2" class="nota">Token in gioco</td>${col.map(k => `<td class="n"><b>${num(k.f.tieni, 0)}</b></td>`).join('')}</tr></tbody></table>`;
  $('#esito').innerHTML = '';
}
function mille() {
  const f = filtra(S.dati.logit, S.conf, recenti()), conta = new Map(), cum = new Float64Array(f.tieni); let a = 0;
  for (let j = 0; j < f.tieni; j++) cum[j] = a += f.p[j];
  for (let k = 0; k < 1000; k++) { const u = Math.random() * a; let lo = 0, hi = f.tieni - 1; while (lo < hi) { const m = lo + hi >> 1; if (cum[m] > u) hi = m; else lo = m + 1; } conta.set(lo, (conta.get(lo) || 0) + 1); }
  const v = [...conta].sort((x, y) => y[1] - x[1]);
  $('#esito').innerHTML = `<p class="nota">Sono usciti ${num(v.length, 0)} token diversi. I dieci più estratti:</p><table><thead><tr><th>Token</th><th>Usciti</th><th>Attesi</th></tr></thead><tbody>${v.slice(0, 10).map(([j, n]) => `<tr><td class="tok">${esc(vedi(nomeQui(f.ord[j])))}</td><td class="n">${n}</td><td class="n">${num(f.p[j] / f.massa * 1000, 0)}</td></tr>`).join('')}</tbody></table>`;
}

/* disegno di vettori e matrici */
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
const scegliToken = pos => `<div class="gettoni" id="posizioni">${S.dati.ids.map((i, k) => `<button data-pos="${k}" class="${k === pos ? 'sel' : ''}" title="posizione ${k}">${esc(vedi(nome(i)))}</button>`).join('')}</div>`;
const manLayer = () => `<div class="riga"><button id="l-" aria-label="Layer precedente">‹</button><label for="lay">Layer <span class="mono">${S.layer}</span> di ${S.dati.scheda.L - 1}</label><input type="range" id="lay" min="0" max="${S.dati.scheda.L - 1}" value="${S.layer}"><button id="l+" aria-label="Layer successivo">›</button></div>`;
const posiz = () => S.pos ?? S.dati.ids.length - 1;
async function carica(v, via, extra) { // chiede dati per una vista e scarta le risposte superate
  const io = ++giroVista;
  if (!v.childElementCount || v.dataset.di !== S.scheda) v.innerHTML = '<p class="nota">Calcolo…</p>';
  v.dataset.di = S.scheda;
  if (occupato) return null; // ci pensa aggiorna() a ridisegnare
  try { const d = await api(via, richiesta(extra)); return io === giroVista && !occupato ? d : null; }
  catch (e) { if (io === giroVista) avvisa(esc(e.message)); return null; }
}

VISTE.layer = async v => {
  const d = await carica(v, 'lente'); if (!d) return;
  const ids = S.dati.ids, L = S.dati.scheda.L;
  const primo = d.strada.findIndex((x, i) => d.strada.slice(i).every(y => y[1] === 1));
  const mx = Math.max(...S.dati.misure.map(m => Math.max(m[1], m[2])));
  v.innerHTML = `<h2>Il viaggio in tutti i layer</h2>
    <p>Ogni riga è un layer, ogni colonna un token del testo. La casella dice: <b>se il modello si fermasse qui, che token verrebbe dopo?</b> Più è colorata, più ne è sicuro. Questa tecnica si chiama <i>logit lens</i>; nei primi layer è poco leggibile, perché quei vettori non sono ancora pensati per l'uscita.</p>
    <p>Previsione finale: <code>${esc(vedi(nome(d.finale)))}</code>. ${primo < 0 ? '' : primo === L ? 'Diventa la prima scelta solo dopo l\'ultimo layer.' : `È stabilmente la prima scelta ${primo ? `dopo il layer ${primo - 1}` : 'fin dall\'inizio'}.`}</p>
    <div class="scx"><table class="lente"><thead><tr><th>dopo</th>${d.pos.map(p => `<th title="posizione ${p}">${esc(vedi(nome(ids[p])))}</th>`).join('')}</tr></thead>
    <tbody>${d.griglia.map((r, l) => `<tr><th>${l ? 'layer ' + (l - 1) : 'ingresso'}</th>${r.map(([i, p], k) => `<td><button data-cella="${Math.max(0, l - 1)},${d.pos[k]}" style="background:color-mix(in srgb,var(--acc) ${Math.round(4 + p * 96)}%,var(--piano));color:${p > .55 ? 'var(--su-acc)' : 'inherit'}" title="${esc(vedi(nome(i)))} ${pct(p)}">${esc(vedi(nome(i)))}</button></td>`).join('')}</tr>`).join('')}</tbody></table></div>
    <p class="nota">${ids.length > d.pos.length ? `Ultime ${d.pos.length} posizioni. ` : ''}Clic su una casella per aprire quel layer e quel token.</p>
    <h3>Chi scrive di più, layer per layer</h3><p>Lunghezza di ciò che attention e MLP sommano al vettore dell'ultimo token, e posto in classifica della previsione finale in quel punto.</p>
    <div class="scx"><table><thead><tr><th>Layer</th><th style="width:28%">Attention</th><th style="width:28%">${esperti() ? 'Esperti' : 'MLP'}</th><th>Lunghezza del residuo</th><th>Prob. di <code>${esc(vedi(nome(d.finale)))}</code></th><th>Posto</th></tr></thead><tbody>
    ${S.dati.misure.map((m, l) => `<tr><td>${l}</td>${[m[1], m[2]].map((x, k) => `<td><div class="barra p-${k ? 'mlp' : 'att'}" title="${num(x)}"><i style="width:${x / mx * 100}%"></i></div></td>`).join('')}<td class="n">${num(m[3], 1)}</td><td class="n">${pct(d.strada[l + 1][0])}</td><td class="n">${num(d.strada[l + 1][1], 0)}°</td></tr>`).join('')}</tbody></table></div>`;
};

/* ---------- router dei modelli a esperti ---------- */
const RIGHE_R = 40; // ultimi token mostrati nella mappa
VISTE.router = async v => {
  const pos = posiz(), d = await carica(v, 'router'); if (!d) return;
  const c = S.dati.scheda, ids = S.dati.ids, [L, T, n] = d.quote.f, q = vettore(d.quote), l = Math.min(S.layer, L - 1), pari = c.attivi / n;
  const riga = (la, t) => q.subarray((la * T + t) * n, (la * T + t + 1) * n), mio = riga(l, pos);
  const scelti = [...mio.keys()].filter(e => mio[e] > 0).sort((a, b) => mio[b] - mio[a]);
  const usi = Array.from({ length: n }, (_, e) => { let k = 0; for (let t = 0; t < T; t++) k += q[(l * T + t) * n + e] > 0; return k / T; });
  const ordine = [...usi.keys()].sort((a, b) => usi[b] - usi[a]), fermi = usi.filter(x => !x).length;
  const cella = (x, e) => `<td title="esperto ${e}: ${x ? pct(x) : 'non scelto'}" style="${x ? `background:color-mix(in srgb,var(--tinta) ${Math.round(18 + Math.min(1, x * 2) * 82)}%,var(--piano))` : ''}"></td>`;
  const mappaR = (nome, righe) => `<div class="scx"><table class="esperti"><caption>${nome}</caption><thead><tr><th></th>${usi.map((_, e) => `<th scope="col">${e}</th>`).join('')}</tr></thead><tbody>${righe.map(([testa, r, sel]) => `<tr class="${sel ? 'sel' : ''}"><th scope="row">${testa}</th>${[...r].map(cella).join('')}</tr>`).join('')}</tbody></table></div>`;
  const barre = (l, x, mx) => l.map(e => `<div class="riga-e"><span>esperto ${e}</span><div class="barra"><i style="width:${x[e] / mx * 100}%"></i></div><b class="mono">${pct(x[e])}</b></div>`).join('');
  const da = Math.max(0, T - RIGHE_R), tok = t => esc(vedi(nome(ids[t])));
  v.innerHTML = `<h2>Il router: chi lavora su ogni token</h2>
    <p>In questo modello ogni layer ha <b>${n} esperti</b>, cioè ${n} piccole MLP. Il router dà un punteggio a tutti, <b>accende i ${c.attivi} più alti</b> e trasforma i loro punteggi in pesi che sommano a 100%. Gli altri non fanno nessun conto: per questo un modello a esperti è più veloce di quanto direbbe la sua dimensione.</p>
    ${manLayer()}${S.spenti.has(l + '.mlp') ? '<p class="nota">Gli esperti di questo layer sono spenti: il router sceglie, ma la loro uscita viene azzerata.</p>' : ''}
    <h3>1. Gli esperti scelti per ogni token</h3><p class="nota">Ogni riga è un token${da ? ` (gli ultimi ${RIGHE_R} di ${T})` : ''}, ogni colonna un esperto. Casella vuota = spento; più è scura, più conta. Clic su un token per seguirlo.</p>
    ${mappaR(`Layer ${l}`, Array.from({ length: T - da }, (_, i) => da + i).map(t => [`<button data-pos="${t}" title="posizione ${t}">${tok(t)}</button>`, riga(l, t), t === pos]))}
    <div class="due"><div><h3>2. Il token <code>${tok(pos)}</code></h3><p class="nota">I ${scelti.length} esperti accesi nel layer ${l} e quanto pesa ognuno.</p>${barre(scelti, mio, mio[scelti[0]])}</div>
    <div><h3>3. Chi lavora di più</h3><p class="nota">Su quanti dei ${T} token viene acceso ogni esperto, nel layer ${l}. Se si dividessero il lavoro in parti uguali sarebbe ${pct(pari)} per tutti.</p>${barre(ordine.slice(0, 8), usi, 1)}
      <p class="nota">${fermi === 1 ? 'Un esperto non è mai stato acceso.' : fermi ? `${fermi} esperti su ${n} non sono mai stati accesi.` : 'Tutti gli esperti sono stati accesi almeno una volta.'} Con testi corti è normale che il lavoro sia diviso in modo irregolare.</p></div></div>
    <h3>4. Lo stesso token, layer per layer</h3><p class="nota">Il percorso di <code>${tok(pos)}</code> attraverso il modello. Lo stesso numero in due layer diversi indica due esperti diversi: ogni layer ha i suoi. Clic su un layer per aprirlo.</p>
    ${mappaR(`Token in posizione ${pos}`, Array.from({ length: L }, (_, la) => [`<button data-lay="${la}">layer ${la}</button>`, riga(la, pos), la === l]))}
    <p>Gli esperti non hanno un mestiere assegnato: si dividono il lavoro da soli durante l'addestramento, spesso in base a tipi di parole o di segni più che ad argomenti. Prova a scrivere numeri, codice o un'altra lingua e guarda quali colonne si accendono.</p>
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
  v.innerHTML = `<h2>Attention: chi guarda chi</h2>
    <p>L'attention è l'unico punto in cui i token si parlano. Ogni token crea tre vettori: <b class="eti p-q">Q</b> (query, che cosa cerco), <b class="eti p-k">K</b> (key, che etichetta espongo) e <b class="eti p-v">V</b> (value, che cosa consegno). Q di un token si confronta con le K di quelli prima; il risultato decide quanto prendere dei loro V.</p>
    ${manLayer()}
    <h3>1. Scegli una head</h3><p class="nota">${c.H} head lavorano in parallelo, ognuna con le sue Q, K, V${c.Hkv < c.H ? ` (qui K e V sono condivise a gruppi di ${c.H / c.Hkv})` : ''}. La barra dice quanto ognuna scrive sul token scelto.${d.globale ? '' : ` In questo layer si vedono solo gli ultimi ${c.finestra} token.`}</p>
    <div class="teste">${d.norme.map((x, h) => `<button data-head="${h}" class="${h === d.head ? 'sel' : ''}" title="scrive ${num(x)}"><canvas data-mini="${h}"></canvas><span>head ${h}</span><span class="barra" style="width:58px;margin:0"><i style="width:${x / mn * 100}%"></i></span></button>`).join('')}</div>
    <h3>2. Scegli il token che guarda</h3>${scegliToken(pos)}
    <div class="due"><div><h3>Matrice dei pesi · head ${d.head}</h3><p class="nota">Riga = token che guarda, colonna = token guardato. Il triangolo vuoto è il futuro, vietato dalla maschera causale. Clic per scegliere.</p>
      <div class="scx"><canvas id="matrice" style="cursor:crosshair"></canvas></div></div>
    <div><h3>Dove guarda <code>${esc(vedi(nome(ids[pos])))}</code></h3><div class="chiavi"><table><thead><tr><th>Token</th><th title="prodotto fra Q e K, già moltiplicato per la scala">Q·K scalato</th><th>Peso</th><th></th><th title="lunghezza del vettore V">|V|</th></tr></thead><tbody>
      ${[...riga].slice(0, pos + 1).map((w, j) => `<tr data-k="${j}"><td class="tok">${esc(vedi(nome(ids[j])))}</td><td class="n">${num(A.punti[j])}</td><td class="n">${pct(w)}</td><td style="width:35%"><div class="barra"><i style="width:${w * 100}%"></i></div></td><td class="n">${num(nv(j), 1)}</td></tr>`).join('')}</tbody></table></div></div></div>
    <h3>3. Il conto, con i numeri veri</h3><p class="nota">Ogni strisciolina è un vettore: petrolio positivo, ruggine negativo.</p>
    ${vet('s-x', `x · ingresso normalizzato`, 'd=' + c.d)}
    ${vet('s-q', `Q = x · W<sub>Q</sub>${S.strutture[S.modello]?.qk_norm ? ', normalizzato' : ''}`, 'hd=' + c.hd, 'q')}${vet('s-qr', 'Q dopo RoPE', 'posizione ' + pos, 'q')}
    <p>RoPE ruota Q e K secondo la posizione: così il loro prodotto dipende anche da quanto sono distanti i due token. V non viene ruotato.</p>
    <div id="coppia"></div>
    <h3>4. Somma e uscita</h3><p>Softmax trasforma i punteggi in pesi che sommano a 100%. L'uscita Z è la media dei V secondo quei pesi; W<sub>O</sub> la riporta a d=${c.d} e la somma al residuo.</p>
    ${vet('s-z', 'Z = Σ peso · V', '|Z|=' + num(norma(A.z), 1), 'att')}
    ${embedding() ? '' : `<p>Presa da sola, questa head spinge verso: ${gett(d.promossi)}. <button class="link" data-spegni="${d.layer}.h${d.head}">${S.spenti.has(`${d.layer}.h${d.head}`) ? 'Riaccendila' : 'Spegnila e guarda cosa cambia'}</button></p>`}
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
  $('#coppia').innerHTML = `<p>Confronto fra <code>${esc(vedi(nome(ids[d.pos])))}</code> e <code>${esc(vedi(nome(ids[j])))}</code> <span class="nota">(scegli un'altra riga nella tabella sopra)</span></p>
    ${vet('s-k', `K = x · W<sub>K</sub>, ${S.strutture[S.modello]?.qk_norm ? 'normalizzato, ' : ''}dopo RoPE`, 'posizione ' + j, 'k')}${vet('s-p', 'Q × K, dimensione per dimensione', 'somma ' + num(som))}
    <p class="mono">${num(som)} × ${num(d.scala, 4)} (cioè 1/${S.strutture[S.modello]?.scala ? num(1 / d.scala, 0) : '√' + num(1 / d.scala ** 2, 0)}) = ${num(som * d.scala)} → softmax → ${pct(A.pesi[d.pos * A.T + j])}</p>${vet('s-v', `V = x · W<sub>V</sub>`, 'pesato ' + pct(A.pesi[d.pos * A.T + j]), 'v')}`;
  striscia($('#s-k'), k); striscia($('#s-p'), prod); striscia($('#s-v'), val);
}

VISTE.blocco = async v => {
  const pos = posiz(), d = await carica(v, 'blocco', { layer: S.layer, pos }); if (!d) return;
  const c = S.dati.scheda, s = d.stadi, T = S.dati.ids.length;
  const st = (k, t, testo, res) => `<div class="stadio p-${{ attn: 'att', mlp: 'mlp', h: 'norm', h2: 'norm' }[k] || 'res'} ${res ? 'res' : ''}"><div class="testa"><b>${t}</b><span class="mono tenue">d=${c.d} · lunghezza ${num(s[k].norma, 1)}</span></div><canvas class="str" id="b-${k}"></canvas><p>${testo}</p>
    ${s[k].primi && !embedding() ? `<p class="nota">Se il modello finisse qui: ${s[k].primi.map(([i, p]) => `<code>${esc(vedi(nome(i)))}</code> ${pct(p)}`).join(' · ')}</p>` : ''}${s[k].promossi && !embedding() ? `<p class="nota">Spinge verso: ${gett(s[k].promossi)}</p>` : ''}</div>`;
  const gem = c.arch === 'gemma3' ? ', poi un\'altra RMSNorm' : '';
  v.innerHTML = `<div class="testa"><h2>Il loop del transformer</h2><button id="anima">Attraversa i layer</button></div>
    <p>${embedding() ? `Il vettore di ogni token passa attraverso ${c.L} blocchi uguali nella forma ma con pesi diversi. Il testo si legge una volta sola: non c'è un token nuovo da aggiungere.` : `Due cicli, uno dentro l'altro. Quello <b>interno</b> passa il vettore di ogni token attraverso ${c.L} blocchi uguali nella forma ma con pesi diversi. Quello <b>esterno</b> prende il token estratto, lo aggiunge al testo e ricomincia.`}</p>
    ${manLayer()}<h3>Token seguito</h3>${scegliToken(pos)}<h3>Dentro il layer ${d.layer}</h3><p class="nota">La colonna colorata è il residuo, che attraversa tutto il modello. Attention e MLP sono deviazioni: leggono il residuo e ci sommano qualcosa.</p><div class="flusso">
    ${st('x', 'Residuo in ingresso', d.layer ? `Quello che i ${d.layer} layer precedenti hanno scritto finora.` : 'È l\'embedding: la riga del vocabolario che corrisponde a questo token. Non sa ancora nulla degli altri.', 1)}
    <div class="freccia">↓ una copia va all'attention</div>
    ${st('h', 'RMSNorm', 'Riporta il vettore a una scala standard, così i conti restano stabili.')}
    ${st('attn', 'Uscita dell\'attention', `${c.H} head raccolgono informazioni dai token precedenti; W<sub>O</sub> le ricombina${gem}. <button class="link" data-vai="attention">Apri Q·K·V</button>`)}
    <div class="freccia">↓ + si somma al residuo, non lo sostituisce</div>
    ${st('meta', 'Residuo dopo l\'attention', 'Il token ora contiene anche il contesto che ha raccolto.', 1)}
    <div class="freccia">↓ una copia va ${c.esperti ? 'al router e agli esperti' : 'alla MLP'}</div>
    ${st('h2', 'RMSNorm', 'Di nuovo normalizzato.')}
    ${c.esperti ? st('mlp', 'Uscita degli esperti', `Il router sceglie ${c.attivi} esperti su ${c.esperti}, ognuno una piccola MLP da ${num(c.d, 0)} a ${num(c.d_ff, 0)} neuroni e ritorno; le uscite si sommano secondo i pesi del router. Lavora su ogni token da solo. <button class="link" data-vai="router">Apri il router</button>`) : st('mlp', 'Uscita della MLP', `Da ${num(c.d, 0)} a ${num(c.d_ff, 0)} neuroni e ritorno${gem}: <code>W_down · (${c.attivazione}(W_gate·x) × W_up·x)</code>. Lavora su ogni token da solo. Il ${pct(d.accesi)} dei neuroni supera un decimo del più acceso.`)}
    <details><summary>I neuroni che pesano di più su questo token</summary><table><thead><tr><th>${c.esperti ? 'Esperto · neurone' : 'Neurone'}</th><th>Attivazione</th><th>Peso</th>${embedding() ? '' : '<th>Spinge verso</th>'}</tr></thead><tbody>${d.neuroni.map(x => `<tr><td class="n">${x.i}</td><td class="n">${num(x.a)}</td><td class="n">${num(x.p)}</td>${embedding() ? '' : `<td>${gett(x.tok)}</td>`}</tr>`).join('')}</tbody></table></details>
    <div class="freccia">↓ + si somma al residuo</div>
    ${st('fuori', 'Residuo in uscita', d.layer < c.L - 1 ? `Entra nel layer ${d.layer + 1}.` : embedding() ? 'Era l\'ultimo layer: ora RMSNorm, poi un solo vettore per tutto il testo.' : `Era l'ultimo layer: ora RMSNorm e confronto con le ${num(c.V, 0)} righe del vocabolario danno i logit${c.legato ? ' (è la stessa matrice degli embedding)' : ''}.`, 1)}</div>
    ${embedding() ? '' : `<h3>Il ciclo esterno e la KV cache</h3>
    <p>Le K e le V dei token già letti non cambiano più, perché nessun token vede il futuro. Quindi si conservano: al primo giro il modello legge ${T} token insieme, poi solo quello nuovo. Qui la cache pesa 2 × ${c.L} layer × ${c.Hkv} head × ${c.hd} × ${T} token × 4 byte = <b>${num(2 * c.L * c.Hkv * c.hd * T * 4 / 1e6, 1)} MB</b>, e cresce a ogni token.</p>`}
    ${codice('avanti')}${codice('layer')}`;
  for (const k in s) striscia($('#b-' + k), vettore(s[k].v));
};
function anima() {
  if (animazione) { clearInterval(animazione); animazione = null; $('#anima').textContent = 'Attraversa i layer'; return; }
  S.layer = 0;
  const passo = async () => {
    await VISTE.blocco($('#vista')); if (!animazione) return;
    $('#anima').textContent = 'Ferma';
    if (++S.layer >= S.dati.scheda.L) { S.layer = S.dati.scheda.L - 1; clearInterval(animazione); animazione = null; $('#anima').textContent = 'Attraversa i layer'; }
  };
  animazione = setInterval(passo, 1100); passo();
}

VISTE.esperimenti = v => {
  const d = S.dati, c = d.scheda, on = k => S.spenti.has(k) ? 'off' : '';
  let conf = '<p class="nota">Spegni qualcosa per vedere il confronto.</p>';
  if (d.base) {
    const a = filtra(d.base, { ...BASE, min_p: 0 }, []), b = filtra(d.logit, { ...BASE, min_p: 0 }, []), dopo = new Map([...b.ord].map((i, j) => [i, j]));
    let kl = 0; a.ord.forEach((i, j) => { if (a.p[j] > 1e-12) kl += a.p[j] * Math.log(a.p[j] / Math.max(b.p[dopo.get(i)], 1e-12)); });
    conf = `<table><thead><tr><th>Token</th><th>Intero</th><th>Modificato</th><th>Posto dopo</th></tr></thead><tbody>${[...a.ord].slice(0, 10).map((i, j) => `<tr><td class="tok">${esc(vedi(nome(i)))}</td><td class="n">${pct(a.p[j])}</td><td class="n">${pct(b.p[dopo.get(i)])}</td><td class="n">${num(dopo.get(i) + 1, 0)}°</td></tr>`).join('')}</tbody></table>
      <p>Ora il primo è <code>${esc(vedi(nome(b.ord[0])))}</code> (${pct(b.p[0])}). Distanza fra le due distribuzioni (KL): <b>${num(kl, 3)}</b>; zero vuol dire nessun effetto.</p>`;
  }
  v.innerHTML = `<h2>Spegni pezzi del modello</h2><p>Azzera l'uscita di una head, di tutta l'attention o della MLP di un layer e guarda come cambia la previsione. È così che si scopre a che cosa serve un componente. Una head può contare molto in una frase e niente in un'altra.</p>
    <div class="due"><div class="scx"><table class="abl"><thead><tr><th></th><th></th><th></th><th colspan="${c.H}">Head</th></tr></thead><tbody>${Array.from({ length: c.L }, (_, l) => `<tr><th>${l}</th><td class="l"><button class="p-att ${on(l + '.attn')}" data-spegni="${l}.attn" aria-label="attention layer ${l}">Attn</button></td><td class="l"><button class="p-mlp ${on(l + '.mlp')}" data-spegni="${l}.mlp" aria-label="${c.esperti ? 'esperti' : 'MLP'} layer ${l}">${c.esperti ? 'Esp' : 'MLP'}</button></td>${Array.from({ length: c.H }, (_, h) => `<td><button class="${on(`${l}.h${h}`)}" data-spegni="${l}.h${h}" aria-label="head ${h} layer ${l}">${h}</button></td>`).join('')}</tr>`).join('')}</tbody></table></div>
    <div><h3 style="margin-top:0">Effetto sul prossimo token</h3><p class="nota">Temperatura 1, nessun filtro.</p>${conf}</div></div>`;
};

/* ---------- modelli decisionali: un testo, una domanda, delle opzioni ---------- */
const TIPI_D = { choice: ['Scegli fra opzioni', 'Una per riga. Dopo i due punti puoi spiegare che cosa significa.'], noul: ['Vero o falso', ''], score: ['Dai un voto', 'Un livello per riga, dal più basso al più alto.'] };
S.dec = { tipo: 'choice', testo: 'Ho controllato l\'estratto conto: a ottobre mi avete addebitato due volte l\'abbonamento. Non ho cambiato piano.',
  choice: { domanda: 'Qual è il motivo del messaggio?', opzioni: 'Doppio addebito: il cliente ha pagato più di una volta\nDisdetta: vuole chiudere l\'abbonamento\nCarta rifiutata: il pagamento non è riuscito\nAltro' },
  noul: { domanda: 'Il cliente chiede in modo esplicito un rimborso?', opzioni: '' }, score: { domanda: 'Quanto è urgente la richiesta?', opzioni: 'Per niente\nUn po\'\nMolto' } };
const chiaveDec = () => JSON.stringify([S.modello, S.dec.tipo, S.dec.testo, S.dec[S.dec.tipo]]);
VISTE.decisione = v => {
  const x = S.dec, q = x[x.tipo], [, aiuto] = TIPI_D[x.tipo];
  v.innerHTML = `<h2>Fai decidere il modello</h2><p>Questo modello non scrive: legge una volta sola il testo, la domanda e le opzioni, e dà una probabilità a ciascuna. Cambia qualcosa e guarda come si spostano.</p>
    <div class="due"><div><label for="d-testo"><b>Testo da giudicare</b></label><textarea id="d-testo" data-d="testo" rows="4">${esc(x.testo)}</textarea>
      <div class="riga" role="group" aria-label="Tipo di domanda" style="margin:12px 0">${Object.entries(TIPI_D).map(([k, [t]]) => `<button data-tipo-d="${k}" aria-pressed="${k === x.tipo}" class="${k === x.tipo ? 'primo' : ''}">${t}</button>`).join('')}</div>
      <label for="d-domanda"><b>Domanda</b></label><textarea id="d-domanda" data-d="domanda" rows="2">${esc(q.domanda)}</textarea>
      ${aiuto ? `<label for="d-opzioni"><b>${x.tipo === 'score' ? 'Livelli' : 'Opzioni'}</b> <span class="nota">${aiuto}</span></label><textarea id="d-opzioni" data-d="opzioni" rows="5">${esc(q.opzioni)}</textarea>` : ''}</div>
    <div id="esito-d" aria-live="polite"></div></div>`;
  mostraDec(); if (x.di !== chiaveDec()) decidi();
};
function mostraDec() { // tocca solo l'esito: le caselle restano ferme mentre si scrive
  const el = $('#esito-d'), x = S.dec, e = x.esito; if (!el) return;
  if (x.errore) { el.innerHTML = `<p class="avviso">${esc(x.errore)}</p>`; return; }
  if (!e || x.di !== chiaveDec()) { el.innerHTML = '<p class="nota">Calcolo…</p>'; return; }
  const [primo, p] = e.opzioni.reduce((a, b) => b[1] > a[1] ? b : a), voto = x.tipo === 'score';
  el.innerHTML = `<div class="p-usc"><span class="nota">${voto ? 'Il voto del modello' : 'Il modello sceglie'}</span><div class="grosso">${voto ? `${num(e.punteggio, 2)} <span class="tenue">su ${e.opzioni.length - 1}</span>` : `${esc(primo)} <span class="tenue">${pct(p)}</span>`}</div>
    ${e.opzioni.map(([n, q], i) => `<div class="scelta-d"><div class="testa"><span>${voto ? `<span class="mono tenue">${i}</span> ` : ''}${esc(n)}</span><span class="mono">${pct(q)}</span></div><div class="barra"><i style="width:${q * 100}%"></i></div></div>`).join('')}
    ${voto ? '<p class="nota">Il voto è la media dei livelli (il primo vale 0), pesata con le probabilità.</p>' : ''}
    ${e.confidenza == null ? '' : `<p>Concentrazione: <b>${pct(e.confidenza)}</b> <span class="nota">Alta se la probabilità sta quasi tutta su un'opzione. Non dice se la risposta è giusta.</span></p>`}
    <p class="nota">Token letti: ${num(e.letti, 0)} · token scritti: ${num(e.scritti, 0)} · ${num(e.ms, 0)} ms. ${e.letti ? 'I token letti comprendono le istruzioni che Ollama aggiunge al tuo testo.' : ''}</p></div>`;
}
async function decidi() {
  const x = S.dec, di = x.di = chiaveDec(); x.esito = x.errore = null; mostraDec();
  let esito = null, errore = null;
  try { esito = await api('decidi', { modello: S.modello, tipo: x.tipo, testo: x.testo, ...x[x.tipo] }); } catch (e) { errore = e.message; }
  if (x.di !== di || chiaveDec() !== di) return; // superata da una modifica
  x.esito = esito; x.errore = errore; mostraDec();
}

/* ---------- modelli di embedding: testi simili, vettori vicini ---------- */
S.som = { testo: 'Come faccio a riavere i miei soldi?', altri: 'Per ottenere un rimborso compila il modulo entro 30 giorni\nIl negozio è aperto dalle 9 alle 18\nLa consegna richiede due giorni lavorativi\nI gatti dormono fino a sedici ore al giorno' };
const chiaveSom = () => JSON.stringify([S.modello, S.som.testo, S.som.altri]);
VISTE.somiglianza = v => {
  const x = S.som;
  v.innerHTML = `<h2>Trova i testi che si somigliano</h2><p>Il modello trasforma ogni testo in un vettore. Testi con un significato vicino danno vettori che puntano quasi nella stessa direzione, <b>anche se non hanno parole in comune</b>. È così che funziona la ricerca per significato.</p>
    <div class="due"><div><label for="so-testo"><b>Testo di partenza</b></label><textarea id="so-testo" data-so="testo" rows="2">${esc(x.testo)}</textarea>
      <label for="so-altri"><b>Testi da confrontare</b> <span class="nota">Uno per riga.</span></label><textarea id="so-altri" data-so="altri" rows="7">${esc(x.altri)}</textarea></div>
    <div id="esito-so" aria-live="polite"></div></div>`;
  mostraSom(); if (x.di !== chiaveSom()) somiglia();
};
function mostraSom() {
  const el = $('#esito-so'), x = S.som, e = x.esito; if (!el) return;
  if (x.errore) { el.innerHTML = `<p class="avviso">${esc(x.errore)}</p>`; return; }
  if (!e || x.di !== chiaveSom()) { el.innerHTML = '<p class="nota">Calcolo…</p>'; return; }
  el.innerHTML = `<div class="p-usc"><span class="nota">Dal più simile al meno simile</span>
    ${e.testi.map(([t, c]) => `<div class="scelta-d"><div class="testa" style="flex-wrap:nowrap"><span>${esc(t)}</span><span class="mono">${num(c, 3)}</span></div><div class="barra"><i style="width:${Math.max(0, c) * 100}%"></i></div></div>`).join('')}
    <p class="nota">Il numero è la somiglianza del coseno: 1 vuol dire stessa direzione, 0 nessuna relazione. Conta l'ordine più del valore, e i valori di modelli diversi non si confrontano.</p>
    <p class="nota">Il testo di partenza è diventato ${num(e.numeri, 0)} numeri: <span class="mono">${e.inizio.map(n => num(n, 3)).join(' · ')} …</span></p>
    <p class="nota">Token letti: ${num(e.letti, 0)} · ${num(e.ms, 0)} ms, con Ollama. I testi entrano così come sono. Se l'ordine ti sembra sbagliato, può essere la lingua: alcuni modelli, come nomic-embed-text v1.5, conoscono bene solo l'inglese. Altri rendono meglio con un prefisso, indicato nella loro pagina.</p></div>`;
}
async function somiglia() {
  const x = S.som, di = x.di = chiaveSom(); x.esito = x.errore = null; mostraSom();
  let esito = null, errore = null;
  try { esito = await api('somiglia', { modello: S.modello, testo: x.testo, altri: x.altri }); } catch (e) { errore = e.message; }
  if (x.di !== di || chiaveSom() !== di) return; // superata da una modifica
  x.esito = esito; x.errore = errore; mostraSom();
}

const FATTI = [['Umberto Eco è nato ad Alessandria nel ', '1932'], ['La capitale dell\'Australia è', ' Canberra'], ['Ermenegildo Brustolazzi è nato a Frascati nel ', '1932']];
S.sonde = FATTI.map(([inizio, atteso]) => ({ inizio, atteso }));
VISTE.conoscenza = v => {
  v.innerHTML = `<h2>Che cosa sa il modello</h2>
    <p>Un modello non consulta un archivio: i fatti sono sparsi nei pesi. Scrivi l'inizio di una frase e <b>il modello la completa con quello che ha imparato in addestramento</b>. Se un fatto è stato imparato bene, la probabilità si concentra su una sola risposta.</p>
    <p class="nota">Una data o una parola può essere fatta di più token (1, 9, 3, 2): qui vengono uniti, e la percentuale vale per la risposta intera.</p>
    ${piuGrandi()}
    <p>Se aggiungi il seguito che ti aspetti, vedi anche quanto se lo aspetta il modello, un token alla volta.</p>
    <p class="nota">Probabilità alta vuol dire sicuro, non vero: un modello può essere sicuro di un errore. Per questo il terzo esempio usa una persona inventata: confronta quanto è incerto lì. Il testo entra senza marcatori di chat.</p>
    ${S.sonde.map((x, i) => `<div class="es"><div class="riga"><input type="text" data-si="${i}" value="${esc(x.inizio)}" placeholder="Inizio della frase" style="flex:3;min-width:220px" aria-label="Inizio"><input type="text" data-sa="${i}" value="${esc(x.atteso)}" placeholder="Seguito atteso (facoltativo)" style="flex:1;min-width:110px" aria-label="Seguito atteso, facoltativo"></div><div data-esito="${i}" aria-live="polite"></div></div>`).join('')}
    <div class="riga"><button id="sonda-nuova">Aggiungi una riga</button></div>`;
  S.sonde.forEach((x, i) => { mostraSonda(i); if (!occupato && S.modello && x.di !== chiaveSonda(x)) sonda(i); });
};
function piuGrandi() { // i modelli piccoli sanno pochi fatti: propone quelli piu' grandi gia' installati
  const gb = S.modelli.find(m => m.nome === S.modello)?.gb, l = S.modelli.filter(m => !m.embedding && m.gb > gb).sort((a, b) => a.gb - b.gb).slice(0, 3);
  return l.length ? `<div class="riga"><span class="nota">Un modello più grande ricorda più fatti. Prova le stesse frasi con:</span>${l.map(m => `<button data-usa="${esc(m.nome)}">${esc(m.nome)}</button>`).join('')}</div>` : '';
}
const chiaveSonda = x => JSON.stringify([S.modello, [...S.spenti], x.inizio, x.atteso]);
function mostraSonda(i) { // tocca solo l'esito: le caselle restano ferme mentre si scrive
  const el = $(`[data-esito="${i}"]`), x = S.sonde[i]; if (!el) return;
  el.innerHTML = esitoSonda(x, i);
  x.esito?.token.forEach((t, k) => { const c = $(`[data-strada="${i},${k}"]`); if (c) striscia(c, t.strada, 1); });
}
function esitoSonda(x, i) {
  if (x.errore) return `<p class="avviso">${esc(x.errore)}</p>`;
  if (!x.inizio) return '<p class="nota">Scrivi un inizio per vedere come lo completa il modello.</p>';
  if (!x.esito) return '<p class="nota">Calcolo…</p>';
  const t = x.esito.token, noto = t.every(y => y.p != null), tot = t.reduce((a, y) => a * (y.p ?? 0), 1);
  if (!x.esito.parole.length) return '<p class="nota">Il modello considera finito il testo.</p>';
  const [[primo, pp], ...altri] = x.esito.parole, bello = s => esc(vedi(s.trim() || s));
  return `<div class="prox p-usc"><div><span class="nota">Il modello risponde</span><div class="grosso">${bello(primo)} <span class="tenue">${pct(pp)}</span></div>
    <p class="frase">${esc(x.inizio)}<b class="eti">${esc(primo)}</b>${esc(x.esito.frase.trimEnd())}</p>${pp < .5 ? '<p class="nota">È incerto: anche la risposta migliore ha meno di una probabilità su due. Può essere sbagliata.</p>' : ''}</div>
    <div><span class="nota">Le altre risposte più probabili</span>${altri.map(([a, p]) => `<div class="alt"><code>${bello(a)}</code><div class="barra"><i style="width:${p * 100}%"></i></div><span class="mono">${pct(p)}</span></div>`).join('')}</div></div>
    ${t.length ? `<p>Probabilità del seguito atteso: <b>${noto ? pct(tot) : 'non misurabile, fuori dai primi 20'}</b></p><div class="scx"><table><thead><tr><th>Token atteso</th><th>Prob.</th><th>Posto</th><th>Le prime scelte del modello</th>${t[0].strada ? '<th style="width:170px">Quando emerge, dal primo all\'ultimo layer</th>' : ''}</tr></thead><tbody>
    ${t.map((y, k) => `<tr><td class="tok">${esc(vedi(y.t))}</td><td class="n">${pct(y.p)}</td><td class="n">${y.rango ? num(y.rango, 0) + '°' : '>20'}</td><td>${y.primi.map(([a, p]) => `<code>${esc(vedi(a))}</code> ${pct(p)}`).join(' ')}</td>${y.strada ? `<td><canvas class="str" data-strada="${i},${k}"></canvas></td>` : ''}</tr>`).join('')}</tbody></table></div>` : ''}`;
}
async function sonda(i) {
  const x = S.sonde[i], di = x.di = chiaveSonda(x); // se la chiave cambia, la risposta e' superata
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

/* ---------- efficienza del motore ---------- */
S.misure = []; S.misuro = '';
VISTE.efficienza = v => {
  const mx = k => Math.max(...S.misure.map(m => m[k])), barra = (m, k, p) => `<td class="n">${num(m[k], m[k] < 100 ? 1 : 0)}</td><td style="width:16%"><div class="barra p-${p}"><i style="width:${m[k] / mx(k) * 100}%"></i></div></td>`;
  const c = S.misure.find(m => m.nome === S.modello && m.senza_cache), o = S.misure.find(m => m.nome === S.modello && !m.raggi);
  v.innerHTML = `<h2>Quanto è efficiente il motore</h2>
    <p>Il motore di inferenza è il programma che fa i conti del modello. Lavora in due fasi molto diverse:</p>
    <div class="due"><div class="stadio p-tok" style="margin-left:0"><b>Lettura (prefill)</b><p>Tutti i token del testo passano insieme nei layer: tanti conti in parallelo, quindi molti token al secondo. Decide quanto aspetti la prima parola.</p></div>
    <div class="stadio p-usc" style="margin-left:0"><b>Scrittura (decode)</b><p>Un token alla volta, perché ognuno dipende da quello prima. A ogni giro si usano di nuovo tutti i pesi: per questo è molto più lenta. Decide quanto scorre veloce la risposta.</p></div></div>
    <div class="riga" style="margin:16px 0"><button class="primo" id="misura" ${S.misuro || !S.modello ? 'disabled' : ''}>Misura ${esc(S.modello || '')}</button><span class="nota" role="status">${esc(S.misuro) || (S.raggi ? 'Prova lo stesso modello sui due motori: LLM Anatomy e Ollama.' : 'Per confrontare più modelli, cambiali in alto e ripeti: i risultati restano qui.')}</span></div>
    ${S.misure.length ? `<div class="scx"><table><thead><tr><th>Modello</th><th>Motore</th><th colspan="2">Lettura, token/s</th><th colspan="2">Scrittura, token/s</th><th>Attesa prima parola</th><th>RAM</th><th title="Velocità di scrittura divisa per la RAM occupata">Token/s per GB</th></tr></thead><tbody>
    ${S.misure.map(m => `<tr><td><b>${esc(m.nome)}</b></td><td>${m.raggi ? 'LLM Anatomy (NumPy, CPU)' : 'Ollama' + (m.gpu ? ' (GPU)' : ' (CPU)')}</td>${barra(m, 'leggi', 'tok')}${barra(m, 'scrivi', 'usc')}<td class="n">${num(m.attesa, 0)} ms</td><td class="n">${GB(m.ram)}</td><td class="n">${m.ram ? num(m.scrivi / (m.ram / 1e9), 1) : '–'}</td></tr>`).join('')}</tbody></table></div>
    <p class="nota">Stesso testo per tutti: circa 400 token letti e fino a 64 scritti, a temperatura 0. Il caricamento del modello è escluso. Le barre confrontano le righe della stessa colonna. I valori cambiano un po' a ogni prova, anche per gli altri programmi aperti.</p>` : ''}
    ${S.misure.length ? graficoPrefill() : ''}
    ${c ? `<h3>Quanto fa risparmiare la KV cache</h3><p>Con la cache il motore di LLM Anatomy scrive <b>${num(c.scrivi, 1)} token/s</b>. Senza, dovrebbe rileggere tutti i ${num(c.letti + c.scritti, 0)} token ogni volta e scenderebbe a <b>${num(c.senza_cache, 1)} token/s</b>: ${num(c.scrivi / c.senza_cache, 1)} volte più lento, e peggio a ogni token in più.</p>` : ''}
    ${c && o ? `<h3>Perché Ollama è diverso</h3><p>I conti del transformer sono gli stessi. Ollama li fa ${o.gpu ? 'sulla GPU, ' : ''}con codice ottimizzato e con i pesi quantizzati, cioè scritti con pochi bit. LLM Anatomy usa NumPy sulla CPU e pesi a 32 bit, per restare leggibile. Su questo modello Ollama legge ${num(o.leggi / c.leggi, 1)} volte e scrive ${num(o.scrivi / c.scrivi, 1)} volte la velocità di LLM Anatomy, con ${GB(o.ram)} di RAM contro ${GB(c.ram)}.</p><p class="nota">La RAM di Ollama comprende la KV cache, che viene riservata subito per tutto il contesto previsto. LLM Anatomy invece la fa crescere a ogni token. Per questo un modello piccolo può occupare in Ollama molto più del suo file.</p>` : ''}`;
};
const nomeMotore = m => `${m.nome} · ${m.raggi ? 'LLM Anatomy' : 'Ollama'}`;
function graficoPrefill() { // attesa della prima parola al crescere del testo: una linea per modello e motore
  const M = S.misure, W = 860, H = 320, sx = 62, dx = 200, su = 14, giu = 44;
  const passo = x => { const b = 10 ** Math.floor(Math.log10(x)); return [1, 2, 5, 10].map(k => k * b).find(k => k >= x); };
  const tetto = Math.max(...M.flatMap(m => m.punti.map(p => p[1]))), py = passo(tetto / 5), my = Math.ceil(tetto / py) * py;
  const mxx = Math.ceil(Math.max(...M.flatMap(m => m.punti.map(p => p[0]))) / 200) * 200;
  const X = t => sx + t / mxx * (W - sx - dx), Y = ms => H - giu - ms / my * (H - su - giu);
  const griglia = Array.from({ length: Math.round(my / py) + 1 }, (_, i) => i * py).map(y => `<line class="gr" x1="${sx}" x2="${W - dx}" y1="${Y(y)}" y2="${Y(y)}"/><text x="${sx - 8}" y="${Y(y) + 4}" text-anchor="end">${num(y, 0)}</text>`).join('')
    + Array.from({ length: mxx / 200 + 1 }, (_, i) => i * 200).map(x => `<text x="${X(x)}" y="${H - giu + 18}" text-anchor="middle">${num(x, 0)}</text>`).join('');
  const linee = M.map(m => `<g style="--c:var(--s${m.col})"><polyline points="${m.punti.map(p => X(p[0]) + ',' + Y(p[1])).join(' ')}"/>${m.punti.map(p => `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="4.5"/>`).join('')}</g>`).join('');
  // nomi a fine linea, distanziati perche' non si coprano
  const fine = M.map(m => ({ m, y: Y(m.punti.at(-1)[1]) })).sort((a, b) => b.y - a.y);
  fine.forEach((f, i) => { f.t = i ? Math.min(f.y, fine[i - 1].t - 15) : f.y; });
  const nomi = fine.map(({ m, y, t }) => { const x = X(m.punti.at(-1)[0]); return `<line class="gu" x1="${x + 7}" y1="${y}" x2="${x + 18}" y2="${t}"/><text class="no" x="${x + 21}" y="${t + 4}">${esc(nomeMotore(m).length > 27 ? nomeMotore(m).slice(0, 26) + '…' : nomeMotore(m))}</text>`; }).join('');
  const centri = M[0].punti.map((_, i) => X(M.reduce((a, m) => a + m.punti[i][0], 0) / M.length));
  const fasce = centri.map((c, i) => { const a = i ? (centri[i - 1] + c) / 2 : sx, b = i < centri.length - 1 ? (c + centri[i + 1]) / 2 : W - dx + 10;
    return `<g class="fa" tabindex="0" data-fascia="${i}" aria-label="Valori a circa ${num(M[0].punti[i][0], 0)} token"><line x1="${c}" x2="${c}" y1="${su}" y2="${H - giu}"/><rect x="${a}" y="${su}" width="${b - a}" height="${H - su - giu}"/></g>`; }).join('');
  const q = M.filter(m => m.nome === S.modello), cresce = q.map(m => { const [a, b] = [m.punti[0], m.punti.at(-1)]; return `con ${m.raggi ? 'LLM Anatomy' : 'Ollama'} il testo diventa ${num(b[0] / a[0], 1)} volte più lungo e l'attesa ${num(b[1] / a[1], 1)} volte`; });
  return `<h3>Prefill: quanto aspetti se il testo si allunga</h3><p>Millisecondi per leggere tutto il testo, prima che esca la prima parola. Più la linea è bassa e piatta, meglio è.</p>
    <div class="legenda">${M.map(m => `<span><i style="background:var(--s${m.col})"></i>${esc(nomeMotore(m))}</span>`).join('')}</div>
    <div class="scx"><svg class="grafico" viewBox="0 0 ${W} ${H}" role="group" aria-label="Attesa della prima parola in millisecondi secondo i token letti">${griglia}<text x="${(sx + W - dx) / 2}" y="${H - 6}" text-anchor="middle">token letti</text><text x="14" y="${(H - giu + su) / 2}" text-anchor="middle" transform="rotate(-90 14 ${(H - giu + su) / 2})">attesa, ms</text>${fasce}${linee}${nomi}</svg></div>
    ${cresce.length ? `<p>Per <b>${esc(S.modello)}</b>: ${cresce.join('; ')}.</p>` : ''}
    <p class="nota">Ogni punto è la mediana di tre prove. Lo stesso testo può dare un numero di token diverso, perché ogni famiglia di modelli lo spezza a modo suo. Una parte del tempo è fissa e pesa di più sui testi corti. Il resto dipende dal tipo di attention: quella completa confronta ogni token con tutti quelli prima, quindi il suo costo cresce più in fretta del testo; quella a finestra e quella lineare crescono in proporzione. Il tipo di ogni layer è nella scheda <button class="link" data-vai="mappa">Architettura</button>.</p>
    <details><summary>I numeri del grafico</summary><div class="scx"><table><thead><tr><th>Modello e motore</th>${M[0].punti.map((_, i) => `<th>Prova ${i + 1}</th>`).join('')}</tr></thead><tbody>${M.map(m => `<tr><td>${esc(nomeMotore(m))}</td>${m.punti.map(([t, ms]) => `<td class="n">${num(t, 0)} token: ${num(ms, 0)} ms</td>`).join('')}</tr>`).join('')}</tbody></table></div></details>`;
}
function popFascia(i) {
  return `<b>Attesa della prima parola</b>${[...S.misure].sort((a, b) => b.punti[i][1] - a.punti[i][1]).map(m => `<div class="rg"><i style="background:var(--s${m.col})"></i><span>${esc(nomeMotore(m))}</span><span class="mono">${num(m.punti[i][0], 0)} tok</span><span class="mono">${num(m.punti[i][1], 0)} ms</span></div>`).join('')}`;
}
async function misura() {
  const modello = S.modello, motori = S.raggi ? [true, false] : [false], mostra = () => { if (S.scheda === 'efficienza' && !S.apro) VISTE.efficienza($('#vista')); };
  try {
    for (const raggi of motori) {
      S.misuro = `Misuro ${modello} con ${raggi ? 'LLM Anatomy' : 'Ollama'}: può volerci qualche decina di secondi…`; mostra();
      const m = await api('misura', { modello, raggi }), r = await api('risorse', { modello, raggi });
      const altre = S.misure.filter(x => x.nome !== modello || x.raggi !== raggi).slice(-7), vecchia = S.misure.find(x => x.nome === modello && x.raggi === raggi);
      const col = vecchia?.col ?? [1, 2, 3, 4, 5, 6, 7, 8].find(k => altre.every(x => x.col !== k)); // il colore resta al modello
      S.misure = [...altre, { ...m, col, nome: modello, raggi, ram: r.ram, gpu: r.gpu }];
    }
    avvisa('');
  } catch (e) { avvisa(esc(e.message)); }
  if (motori.length > 1) await api('rilascia', { modello, raggi: false }).catch(() => {}); // la copia in Ollama serviva solo al confronto
  S.misuro = ''; mostra();
}

const ESERCIZI = [
  ['La temperatura non cambia la classifica', 'Muovi la temperatura da 0,3 a 2 e guarda la tabella. L\'ordine dei token resta uguale: che cosa cambia? Poi genera con temperatura 2 e min-p 0, e di nuovo con min-p 0,05.', { scheda: 'prossimo', conf: { ...BASE, min_p: 0, temp: 2 } }],
  ['Un fatto contro un racconto', 'Confronta l\'incertezza dopo "Umberto Eco (1" e dopo l\'inizio di un racconto. Quanti token restano con lo stesso min-p nei due casi?', { scheda: 'prossimo', modo: 'diretta', domanda: 'Dimmi ciò che sai su Umberto Eco', risposta: 'Umberto Eco (1', conf: { ...BASE } }],
  ['Dove nasce la risposta', 'Trova il layer in cui la previsione finale diventa la prima scelta. Cambia città: il layer è sempre lo stesso?', { scheda: 'layer', modo: 'libero', domanda: 'La capitale della Francia è', risposta: '', raggi: 1 }],
  ['A caccia della head che copia', 'Una sequenza si ripete. Cerca, di solito dai layer centrali in poi, una head in cui l\'ultimo token guarda quello che la volta prima veniva subito dopo. Si chiama induction head.', { scheda: 'attention', modo: 'libero', domanda: 'gatto luna treno pane gatto luna treno', risposta: '', raggi: 1 }],
  ['Il token parcheggio', 'Con qualsiasi frase, guarda quante head puntano quasi tutto il peso sul primissimo token. È dove una head guarda quando non ha niente da fare. Controlla la lunghezza del suo V.', { scheda: 'attention', raggi: 1 }],
  ['Verifica un conto a mano', 'Nella tabella dell\'attention prendi due punteggi, calcola e<sup>a</sup>/e<sup>b</sup> e confrontalo col rapporto fra i due pesi. Devono coincidere: è la softmax.', { scheda: 'attention', raggi: 1 }],
  ['Esperti e tipi di parole', 'La frase mescola parole, numeri e codice. Cambia layer e cerca una colonna che si accende quasi solo per un tipo di token. Succede in tutti i layer?', { scheda: 'router', modo: 'libero', domanda: 'Il gatto dorme. 12 + 30 = 42. def somma(a, b): return a + b', risposta: '' }],
  ['Togli un pezzo', 'Spegni la MLP del layer 0, poi quella di un layer centrale. Quale fa più danni? Poi prova con una sola head.', { scheda: 'esperimenti', raggi: 1 }],
];
VISTE.esercizi = v => { v.innerHTML = `<h2>Esercizi</h2><p>Ognuno prepara LLM Anatomy e ti porta nella scheda giusta. Non c'è la soluzione: c'è qualcosa da osservare.</p>${ESERCIZI.map((e, i) => [...e, i]).filter(e => visibile(e[2].scheda)).map(([t, x, , i], n) => `<div class="es"><h3>${n + 1}. ${t}</h3><p>${x}</p><button data-es="${i}">Prepara l'esercizio</button></div>`).join('')}`; };

let CODICE = null;
const codice = k => `<details><summary>${{ layer: 'Il codice di un layer, quello che sta girando', smista: 'Il codice del router e degli esperti', avanti: 'Il codice del ciclo sui layer', filtra: 'Il codice del campionamento' }[k]}</summary><pre><code>${esc(CODICE?.[k] || '')}</code></pre></details>`;

/* ---------- comandi ---------- */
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
  if (t.id === 'lay') rifai(); // al rilascio: ridisegnare durante il trascinamento staccherebbe il cursore
  if (t.id === 'modo') { S.modo = t.value; S.cont = []; aggiorna(); }
  if (t.id === 'filtro') { S.filtro = t.value; $('#scorri').scrollTop = 0; cerca(); }
  if (t.id === 'n-cont') S.n = +t.value;
});
function usa(m) {
  stop?.abort();
  const x = S.modelli.find(y => y.nome === m); if (!x) return;
  if (S.modello && S.modello !== m) S.lascia = { modello: S.modello, raggi: S.raggi };
  S.modello = m; S.raggi = x.raggi; S.ids = null; S.spenti.clear(); S.dati = null; S.cont = []; S.pos = null; S.prefill = null; S.blocco = 0; $('#r-vel').textContent = '–';
  S.sonde.forEach(y => { y.esito = y.errore = y.di = null; });
  if (!S.raggi && S.modo === 'ragiona') S.modo = 'diretta';
  $('#modo').value = S.modo; $('#modello').value = m;
  if (S.raggi && x.embedding) S.modo = $('#modo').value = 'libero';
  const apro = S.apro = { da: Date.now() };
  $('#r-ram').textContent = '–'; $('#r-ram2').textContent = !x.raggi && (x.decisione || x.embedding) ? 'non caricato' : 'in caricamento';
  sinistra(); aggiorna(); disegna();
  const orologio = setInterval(() => {
    if (S.apro !== apro) return clearInterval(orologio);
    const t = Math.round((Date.now() - apro.da) / 1000) + ' s', el = $('#secondi');
    if (el) el.textContent = t;
    stato(`Carico il modello… ${t}`);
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
    case 'misura': if (!stop && !occupato) misura(); break;
    case 'sonda-nuova': S.sonde.push({ inizio: '', atteso: '' }); disegna(); break;
  }
});
document.addEventListener('keydown', e => { // i pezzi dello schema sono disegni: servono Invio e Spazio
  const n = e.target.closest?.('[data-nodo]'); if (n && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); n.dispatchEvent(new MouseEvent('click', { bubbles: true })); }
});
function prepara(c) {
  for (const k of ['modo', 'domanda', 'risposta']) if (k in c) { S[k] = c[k]; $('#' + k).value = c[k]; }
  if ('risposta' in c) S.ids = null;
  if (c.conf) { S.conf = { ...c.conf }; manopole(); }
  S.pos = null; S.cont = []; aggiorna(); vai(c.scheda); // prima aggiorna: segna i dati vecchi come superati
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
  apriPop(j > i ? `${n(i)} non può vedere ${n(j)}: viene dopo` : `${n(i)} guarda ${n(j)}: <b style="display:inline">${pct(A.pesi[i * A.T + j])}</b>`, { getBoundingClientRect: () => ({ left: e.clientX, top: e.clientY - 6, bottom: e.clientY + 12, width: 0 }) });
});

/* ---------- barra di stato: RAM e disco dal vivo ---------- */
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
        $('#r-ram').textContent = r.ram ? GB(r.ram) : 'non caricato';
        $('#r-ram2').textContent = S.raggi ? `pesi ${GB(r.pesi)}, KV cache ${GB(r.kv)}` : r.ram ? (r.gpu ? `${num(r.gpu / r.ram * 100, 0)}% su GPU` : 'tutto su CPU') : 'liberato da Ollama: si ricarica alla prossima richiesta';
        $('#r-sis').textContent = `${GB(r.sis_usata)} di ${GB(r.sis_tot)}`; $('#r-sisb').style.width = r.sis_usata / r.sis_tot * 100 + '%';
        $('#r-disco').textContent = GB(r.disco); $('#r-disco2').textContent = `${GB(r.libero)} liberi`;
        const c = $('#r-graf'), g = c.getContext('2d'), mx = Math.max(...storia, 1) * 1.15, w = c.width / Math.max(20, storia.length - 1);
        g.clearRect(0, 0, c.width, c.height); g.beginPath();
        const x0 = Math.max(0, 21 - storia.length);
        storia.forEach((x, i) => g.lineTo((x0 + i) * w, c.height - 2 - x / mx * (c.height - 6)));
        g.strokeStyle = '#57c0d1'; g.lineWidth = 3; g.stroke();
        g.lineTo(c.width, c.height); g.lineTo(x0 * w, c.height); g.fillStyle = '#57c0d133'; g.fill();
      }
    } catch { if (!S.apro) $('#r-ram2').textContent = 'misura non disponibile'; }
  }
  setTimeout(risorse, 1500);
}

async function modelli() {
  const d = await api('modelli');
  const firma = JSON.stringify(d.modelli);
  if (firma === S.firmaModelli) return; // niente di nuovo: il menu non si tocca, potrebbe essere aperto
  S.firmaModelli = firma; S.modelli = d.modelli; S.consigliati = d.consigliati;
  const g = (t, l) => l.length ? `<optgroup label="${t}">${l.map(m => `<option value="${esc(m.nome)}">${esc(m.nome)}</option>`).join('')}</optgroup>` : '';
  $('#modello').innerHTML = g('Calcoli interni visibili', d.modelli.filter(m => m.raggi)) + g('Solo struttura e previsioni', d.modelli.filter(m => !m.raggi && !m.embedding && !m.decisione))
    + g('Embedding e decisionali (non scrivono)', d.modelli.filter(m => !m.raggi && (m.embedding || m.decisione)));
  $('#modello').value = S.modello || '';
}
function primoModello() {
  const buoni = S.modelli.filter(m => !m.embedding && !m.decisione).sort((a, b) => a.gb - b.gb), m = buoni.find(m => m.raggi) || buoni[0] || S.modelli[0]; // il piu' piccolo: apre prima ed e' piu' semplice
  if (m) usa(m.nome);
  return m;
}
async function sorveglia() { // un modello scaricato o tolto ad app aperta compare da solo
  if (!document.hidden) try { await modelli(); if (!S.modello) primoModello(); } catch { /* Ollama spento: si riprova */ }
  setTimeout(sorveglia, 5000);
}
{ // misura iniziale della finestra dedicata (server.py, apri_finestra); in una scheda normale resizeTo non fa nulla
  const m = location.hash.match(/^#finestra=(\d+)x(\d+)$/);
  if (m) {
    const w = Math.min(+m[1], screen.availWidth), h = Math.min(+m[2], screen.availHeight);
    resizeTo(w, h); moveTo(screen.availLeft + (screen.availWidth - w) / 2, screen.availTop + (screen.availHeight - h) / 2);
    history.replaceState(null, '', '/'); // ricaricando resta la misura scelta a mano
  }
}
(async () => {
  $('#domanda').value = S.domanda; $('#risposta').value = S.risposta;
  disegna(); risorse();
  try {
    CODICE = await api('codice'); await modelli();
    if (!primoModello()) avvisa('Ollama non ha modelli. Scaricane uno: <code>ollama pull qwen3:0.6b</code>. Comparirà qui da solo.');
  } catch (e) { avvisa(esc(e.message)); }
  setTimeout(sorveglia, 5000);
})();
