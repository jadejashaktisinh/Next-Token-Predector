// train.js: word vectors from scratch
// Part 1: co-occurrence counts + PPMI
// Part 2: training vectors by prediction (word2vec style)
//
import { readFileSync, writeFileSync } from "node:fs";

const INDEX_FILE = "/home/webdev4/projects/ai/search_index.json";
const file = process.argv[2] ?? "corpus.txt";
const text = readFileSync(file, "utf8");

// // ---------- Shared: text prep ----------
const STOP = new Set([
  "the",
  "a",
  "an",
  "and",
  "or",
  "of",
  "to",
  "in",
  "on",
  "is",
  "are",
  "was",
  "were",
  "for",
  "with",
  "that",
  "it",
  "as",
  "by",
  "from",
  "this",
  "i",
  "he",
  "she",
  "they",
  "his",
  "at",
  "which",
  "not",
  "had",
  "but",
  "be",
  "you",
  "passepartout",
  "have",
  "would",
  "who",
  "so",
  "its",
  "no",
  "out",
  "been",
  "when",
  "mr",
  "more",
  "my",
  "him",
  "than",
  "well",
  "if",
  "him",
  "there",
]);

const sentences = [];

const sentenceVecs = [];
const wordCountSentence = new Map();

function tokenize(text) {
  return (text.toLowerCase().match(/[a-z]+/g) ?? []).filter(
    (w) => w.length > 1 && !STOP.has(w),
  );
}

const counts = new Map();
for (const w of tokenize(text)) counts.set(w, (counts.get(w) ?? 0) + 1);

// // ---------- Part 1: co-occurrence counts ----------
function buildFromText(text, windowSize = 2) {
  const table = new Map();
  for (const sentence of text.split(/[.!?]+/)) {
    buildCooccurrence(table, tokenize(sentence), windowSize);
  }
  return table;
}

// word -> Map(neighbourWord -> count)
function buildCooccurrence(table, words, windowSize = 2) {
  for (let i = 0; i < words.length; i++) {
    const word = words[i];
    if (!table.has(word)) table.set(word, new Map());
    const neighbours = table.get(word);

    const start = Math.max(0, i - windowSize);
    const end = Math.min(words.length - 1, i + windowSize);
    for (let j = start; j <= end; j++) {
      if (j === i) continue;
      const n = words[j];
      neighbours.set(n, (neighbours.get(n) ?? 0) + 1);
    }
  }
  return table;
}

// sparse cosine: works on Map vectors
function cosine(a, b) {
  let dot = 0,
    na = 0,
    nb = 0;
  for (const [k, v] of a) {
    na += v * v;
    if (b.has(k)) dot += v * b.get(k);
  }
  for (const v of b.values()) nb += v * v;
  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
}

function nearest(table, word, topN = 5) {
  const target = table.get(word);
  if (!target) return [];
  const scores = [];
  for (const [other, vec] of table) {
    if (other === word) continue;
    scores.push([other, cosine(target, vec)]);
  }
  return scores.sort((x, y) => y[1] - x[1]).slice(0, topN);
}

function shared(table, a, b) {
  const va = table.get(a);
  const vb = table.get(b);
  return [...va.keys()].filter((k) => vb.has(k));
}

// PPMI: weight each neighbour by how surprising it is
function toPPMI(table) {
  let total = 0;
  const rowSum = new Map();
  for (const [w, neighbours] of table) {
    let s = 0;
    for (const c of neighbours.values()) s += c;
    rowSum.set(w, s);
    total += s;
  }

  const out = new Map();
  for (const [w, neighbours] of table) {
    const v = new Map();
    for (const [c, count] of neighbours) {
      const pmi = Math.log((count * total) / (rowSum.get(w) * rowSum.get(c)));
      if (pmi > 0) v.set(c, pmi);
    }
    out.set(w, v);
  }
  return out;
}
function fisherYatesShuffle(arr) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

// // ---------- Part 2: training vectors ----------
function mulberry32(seed) {
  return function () {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = mulberry32(42); // fixed seed = same result every run

const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const dot = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};

function makePairs(text, windowSize = 2) {
  const pairs = [];
  for (const sentence of text.split(/[.!?]+/)) {
    const words = tokenize(sentence);
    for (let i = 0; i < words.length; i++) {
      const start = Math.max(0, i - windowSize);
      const end = Math.min(words.length - 1, i + windowSize);
      for (let j = start; j <= end; j++) {
        if (j !== i) pairs.push([words[i], words[j]]);
      }
    }
  }
  return pairs;
}
const W = new Map(); // center vectors (the word vectors we keep)
const C = new Map(); // context vectors
function train(
  text,
  { dim = 10, epochs = 300, lr = 0.1, negatives = 3, windowSize = 2 } = {},
) {
  const pairs = makePairs(text, windowSize);
  const vocab = [...new Set(pairs.flat())];

  const counts = new Map();
  for (const [a] of pairs) counts.set(a, (counts.get(a) ?? 0) + 1);

  const t = 0.005;
  const discard = new Map();
  for (const [w, c] of counts) {
    const f = c / pairs.length;
    discard.set(w, Math.max(0, 1 - Math.sqrt(t / f)));
  }

  const negPool = [];
  for (const [w, c] of counts) {
    for (let i = 0; i < Math.ceil(Math.pow(c, 0.75)); i++) negPool.push(w);
  }

  const init = () => Array.from({ length: dim }, () => (rand() - 0.5) / dim);
  for (const w of vocab) {
    W.set(w, init());
    C.set(w, init());
    for (let sen of sentences) {
      if (sen.includes(w)) {
        const sentencesPerWord = wordCountSentence.get(w) ?? [];
        sentencesPerWord.push(sen);
        wordCountSentence.set(w, sentencesPerWord);
      }
    }
  }
  function update(word, ctx, label) {
    const w = W.get(word);
    const c = C.get(ctx);
    const err = sigmoid(dot(w, c)) - label;
    for (let k = 0; k < dim; k++) {
      const wk = w[k]; // keep the old value for the context update
      w[k] -= lr * err * c[k];
      c[k] -= lr * err * wk;
    }
  }

  // console.log(pairs['association'])
  for (let e = 0; e < epochs; e++) {
    let loss = 0;
    for (const [word, ctx] of pairs) {
      if (rand() < discard.get(word) || rand() < discard.get(ctx)) continue; // subsample
      loss -= Math.log(sigmoid(dot(W.get(word), C.get(ctx)))); // real pair loss
      update(word, ctx, 1); // real pair: pull together
      for (let n = 0; n < negatives; n++) {
        const fake = vocab[Math.floor(rand() * vocab.length)];
        if (fake !== ctx) update(word, fake, 0); // random pair: push apart
      }
    }
    if (e % 10 === 0) console.log(`epoch ${e}  loss ${loss.toFixed(2)}`);
    fisherYatesShuffle(pairs);
  }

  return W;
}

function createSentence() {
  for (const rawSentence of text.split(/[.!?]+/)) {
    const cleaned = rawSentence
      .replace(/\s+/g, " ") // turn \n, \r, and multiple spaces into a single space
      .replace(/^["'\s]+|["'\s]+$/g, "") // trim quotes and whitespace from start/end
      .toLowerCase();

    if (cleaned.length > 0) {
      sentences.push(cleaned);
    }
  }
}

function tfIDF(sen, dim) {
  let finalVec = [];
  let idfVectors = [];
  let totalIdf = 0;
  const words = tokenize(sen);
  for (const w of words) {
    if (!wordCountSentence.get(w)) {
      continue;
    }
    const IDF = Math.log(
      sentences.length - 1,
      wordCountSentence.get(w).length ?? 0,
    );
    const wVec = W.get(w);
    const idfVec = [];
    for (let num of wVec) {
      idfVec.push(num * IDF);
    }
    totalIdf += IDF;
    idfVectors.push(idfVec);
    if (finalVec.length === 0) {
      finalVec = idfVec;
    } else {
      for (let i = 0; i < idfVec.length - 1; i++) {
        finalVec[i] = finalVec[i] + idfVec[i];
      }
    }
  }

  const senVec = [];
  for (let i = 0; i < finalVec.length - 1; i++) {
    senVec[i] = finalVec[i] / totalIdf;
  }
  return senVec;
}

// ---------- Run ----------

const table = buildFromText(text);
createSentence();

// show the most frequent words so you can pick query words
const freq = [...table].map(([w, n]) => [
  w,
  [...n.values()].reduce((a, b) => a + b, 0),
]);
freq.sort((a, b) => b[1] - a[1]);
console.log("vocab size:", table.size);
console.log(
  "frequent words:",
  freq
    .slice(0, 30)
    .map(([w]) => w)
    .join(", "),
);

const ppmi = toPPMI(table);
const vectors = train(text, { dim: 100, epochs: 200, lr: 0.05, negatives: 5 });

console.log("total sentance =>", sentences.length);
for (const sen of sentences) {
  const senVec = tfIDF(sen, 100);
  sentenceVecs.push([sen, senVec]);
}

saveIndex(vectors, sentenceVecs);

function saveIndex(wordVectors, sentenceData) {
  wordVectors = Object.fromEntries(wordVectors);
  const data = {
    wordVectors,
    sentenceData, // e.g., [{ text: "...", vector: [...] }, ...]
  };
  writeFileSync(INDEX_FILE, JSON.stringify(data));
  console.log("Saved index to", INDEX_FILE);
}
