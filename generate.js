const fs = require("fs");
const readline = require("readline");

const { wordVectors } = JSON.parse(fs.readFileSync("search_index.json", "utf-8"));
const {
  vocab,
  maxLen,
  dim,
  Wq,
  Wk,
  Wv,
  Wout,
  W1,
  b1,
  W2,
  b2,
} = JSON.parse(fs.readFileSync("transformer.json", "utf-8"));

const FFN_HIDDEN = W1 ? W1[0].length : 0;
const REPETITION_PENALTY = 1.8; // divide logits of recently used words by this

const wordToId = Object.fromEntries(vocab.map((w, i) => [w, i]));

function tokenize(text) {
  return text.toLowerCase().match(/[a-z]+/g) || [];
}

function createSinusoidalPositions(maxLen, dim) {
  const posVectors = [];
  for (let pos = 0; pos < maxLen; pos++) {
    const vec = new Array(dim);
    for (let i = 0; i < dim; i += 2) {
      const angle = pos / Math.pow(10000, i / dim);
      vec[i] = Math.sin(angle);
      if (i + 1 < dim) vec[i + 1] = Math.cos(angle);
    }
    posVectors.push(vec);
  }
  return posVectors;
}

const posVectors = createSinusoidalPositions(maxLen, dim);

function dot(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

function vecMatMul(vec, mat) {
  const cols = mat[0].length;
  const out = new Array(cols).fill(0);
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i];
    for (let j = 0; j < cols; j++) out[j] += v * mat[i][j];
  }
  return out;
}

function softmax(arr) {
  const max = Math.max(...arr);
  const exps = arr.map((x) => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

// Predict the next word using Temperature + Top-K sampling
function predictNextWord(ids, temperature = 0.8, topK = 5) {
  const windowIds = ids.slice(-maxLen); // Keep within maxLen
  const X = windowIds.map((id, pos) =>
    wordVectors[vocab[id]].map((val, i) => val + posVectors[pos][i])
  );

  const T = X.length;
  const scale = 1 / Math.sqrt(dim);

  const Q_last = vecMatMul(X[T - 1], Wq);
  const K = X.map((x) => vecMatMul(x, Wk));
  const V = X.map((x) => vecMatMul(x, Wv));

  const scores = K.map((k) => dot(Q_last, k) * scale);
  const attn = softmax(scores);

  const z = new Array(dim).fill(0);
  for (let j = 0; j < T; j++) {
    for (let d = 0; d < dim; d++) z[d] += attn[j] * V[j][d];
  }

  const h = z.map((val, d) => val + X[T - 1][d]);

  // FFN: same Linear -> ReLU -> Linear as in train_transformer.js
  let hOut = h;
  if (W1 && W2) {
    const ffnHidden = new Array(FFN_HIDDEN).fill(0);
    for (let d = 0; d < dim; d++) {
      for (let f = 0; f < FFN_HIDDEN; f++) ffnHidden[f] += h[d] * W1[d][f];
    }
    for (let f = 0; f < FFN_HIDDEN; f++) {
      ffnHidden[f] = Math.max(0, ffnHidden[f] + (b1 ? b1[f] : 0));
    }
    const ffnOut = new Array(dim).fill(0);
    for (let f = 0; f < FFN_HIDDEN; f++) {
      const a = ffnHidden[f];
      if (a === 0) continue;
      for (let d = 0; d < dim; d++) ffnOut[d] += a * W2[f][d];
    }
    hOut = h.map((val, d) => val + (b2 ? b2[d] : 0) + ffnOut[d]);
  }

  // Repetition penalty + temperature, applied before picking the top K
  const recentIds = new Set(ids.slice(-6)); // look at last 6 words
  const logits = vecMatMul(hOut, Wout).map((l, id) => {
    const penalized = recentIds.has(id) && l > 0 ? l / REPETITION_PENALTY : l;
    return penalized / temperature;
  });

  // Pick top K candidates and sample randomly by weight
  const ranked = logits
    .map((logit, id) => ({ id, logit }))
    .sort((a, b) => b.logit - a.logit)
    .slice(0, topK);

  const topProbs = softmax(ranked.map((r) => r.logit));
  let rand = Math.random();
  for (let i = 0; i < ranked.length; i++) {
    rand -= topProbs[i];
    if (rand <= 0) return ranked[i].id;
  }
  return ranked[0].id;
}

function generate(prompt, numWords = 12) {
  const tokens = tokenize(prompt);
  const ids = tokens.map((w) => wordToId[w]).filter((id) => id !== undefined);

  if (ids.length === 0) return "(No known words in prompt)";

  const outputWords = [...tokens.filter((w) => wordToId[w] !== undefined)];
  for (let step = 0; step < numWords; step++) {
    const nextId = predictNextWord(ids);
    ids.push(nextId);
    outputWords.push(vocab[nextId]);
  }
  return outputWords.join(" ");
}

// Interactive CLI
const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
console.log('Transformer ready! Enter a prompt (e.g., "phileas fogg") or "exit":');

const ask = () => {
  rl.question("\nPrompt > ", (input) => {
    if (input.trim().toLowerCase() === "exit") return rl.close();
    console.log("Generated:", generate(input, 30));
    ask();
  });
};
ask();
