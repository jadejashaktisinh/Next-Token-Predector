const fs = require("fs");

// --- CONFIG ---
const CORPUS_FILE = process.argv[2] || "corpus.txt";
const INDEX_FILE = "search_index.json"; // Your existing saved wordVectors
const MODEL_FILE = "transformer.json";
const MAX_LEN = 64;
const EPOCHS = 25;
const LEARNING_RATE = 0.02;

// --- 1. LOAD EXISTING WORD VECTORS ---
if (!fs.existsSync(INDEX_FILE)) {
  console.error(`Missing ${INDEX_FILE}. Run your embedding trainer first!`);
  process.exit(1);
}
const { wordVectors } = JSON.parse(fs.readFileSync(INDEX_FILE, "utf-8"));
const vocab = Object.keys(wordVectors);
const wordToId = Object.fromEntries(vocab.map((w, i) => [w, i]));
const DIM = wordVectors[vocab[0]].length;

console.log(`Loaded vocab: ${vocab.length} words | Embedding dim: ${DIM}`);

// --- 2. TEXT & POSITION HELPERS ---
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

const posVectors = createSinusoidalPositions(MAX_LEN, DIM);

function embedIds(ids) {
  return ids.map((id, pos) => {
    const wVec = wordVectors[vocab[id]];
    const pVec = posVectors[pos];
    return wVec.map((val, i) => val + pVec[i]);
  });
}

// --- 3. BUILD TRAINING PAIRS FROM CORPUS ---
const rawText = fs.readFileSync(CORPUS_FILE, "utf-8");
const sentences = rawText
  .split(/[.!?]+/)
  .map((s) => s.replace(/\s+/g, " ").trim())
  .filter((s) => s.length > 0);

const pairs = [];
for (const sentence of sentences) {
  const tokens = tokenize(sentence).slice(0, MAX_LEN);
  const ids = tokens.map((w) => wordToId[w]).filter((id) => id !== undefined);
  for (let end = 1; end < ids.length; end++) {
    pairs.push({
      inputIds: ids.slice(0, end),
      targetId: ids[end],
    });
  }
}
console.log(`Built ${pairs.length} training pairs from ${sentences.length} sentences.`);

// --- 4. MATH & MATRIX HELPERS ---
function randMatrix(rows, cols, scale = 0.05) {
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => (Math.random() - 0.5) * 2 * scale)
  );
}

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

// --- 5. INITIALIZE WEIGHTS (Wq, Wk, Wv, Wout) ---
const Wq = randMatrix(DIM, DIM);
const Wk = randMatrix(DIM, DIM);
const Wv = randMatrix(DIM, DIM);

// Initialize Wout with your transposed wordVectors for a strong head start,
// but scale them down by 0.1 so the initial logits aren't huge.
const Wout = Array.from({ length: DIM }, (_, d) =>
  vocab.map((word) => wordVectors[word][d] * 0.1)
);

// --- FFN: small 2-layer MLP (Linear -> ReLU -> Linear) ---
const FFN_HIDDEN = DIM * 4;
const W1 = randMatrix(DIM, FFN_HIDDEN);
const b1 = new Array(FFN_HIDDEN).fill(0);
const W2 = randMatrix(FFN_HIDDEN, DIM);
const b2 = new Array(DIM).fill(0);

// --- 6. SINGLE TRAINING STEP (FORWARD + BACKPROP) ---
function trainStep(X, targetId, lr) {
  const T = X.length;
  const scale = 1 / Math.sqrt(DIM);

  // Forward pass
  const Q_last = vecMatMul(X[T - 1], Wq);
  const K = X.map((x) => vecMatMul(x, Wk));
  const V = X.map((x) => vecMatMul(x, Wv));

  const scores = K.map((k) => dot(Q_last, k) * scale);
  const attn = softmax(scores);

  const z = new Array(DIM).fill(0);
  for (let j = 0; j < T; j++) {
    for (let d = 0; d < DIM; d++) z[d] += attn[j] * V[j][d];
  }

  // Residual connection
  const h = z.map((val, d) => val + X[T - 1][d]);

  // FFN: Linear -> ReLU -> Linear (with a residual around it)
  const ffnHidden = new Array(FFN_HIDDEN).fill(0);
  for (let d = 0; d < DIM; d++) {
    for (let f = 0; f < FFN_HIDDEN; f++) ffnHidden[f] += h[d] * W1[d][f];
  }
  for (let f = 0; f < FFN_HIDDEN; f++) {
    ffnHidden[f] = Math.max(0, ffnHidden[f] + b1[f]); // ReLU
  }

  const ffnOut = new Array(DIM).fill(0);
  for (let f = 0; f < FFN_HIDDEN; f++) {
    const a = ffnHidden[f];
    if (a === 0) continue;
    for (let d = 0; d < DIM; d++) ffnOut[d] += a * W2[f][d];
  }

  const hOut = h.map((val, d) => val + b2[d] + ffnOut[d]);

  const logits = vecMatMul(hOut, Wout);
  const probs = softmax(logits);
  const loss = -Math.log(probs[targetId] + 1e-9);

  // Backpropagation
  const dLogits = [...probs];
  dLogits[targetId] -= 1;

  // Backprop through Wout (now uses hOut, the output of the FFN)
  const dhOut = new Array(DIM).fill(0);
  for (let d = 0; d < DIM; d++) {
    for (let v = 0; v < dLogits.length; v++) {
      dhOut[d] += dLogits[v] * Wout[d][v];
      Wout[d][v] -= lr * hOut[d] * dLogits[v];
    }
  }

  // Backprop through the FFN: hOut = h + b2 + W2(relu(W1 * h + b1))
  const dh = dhOut.slice(); // residual path carries gradient straight back to h
  const dFfnHidden = new Array(FFN_HIDDEN).fill(0);
  for (let f = 0; f < FFN_HIDDEN; f++) {
    if (ffnHidden[f] <= 0) continue; // ReLU killed this unit
    let grad = 0;
    for (let d = 0; d < DIM; d++) {
      grad += W2[f][d] * dhOut[d];
      W2[f][d] -= lr * ffnHidden[f] * dhOut[d];
    }
    dFfnHidden[f] = grad;
    b1[f] -= lr * grad;
  }
  for (let d = 0; d < DIM; d++) {
    b2[d] -= lr * dhOut[d];
    for (let f = 0; f < FFN_HIDDEN; f++) {
      dh[d] += W1[d][f] * dFfnHidden[f];
      W1[d][f] -= lr * h[d] * dFfnHidden[f];
    }
  }

  const dz = dh;
  const dAttn = new Array(T).fill(0);
  for (let j = 0; j < T; j++) {
    dAttn[j] = dot(dz, V[j]);
    for (let r = 0; r < DIM; r++) {
      for (let c = 0; c < DIM; c++) {
        Wv[r][c] -= lr * X[j][r] * (attn[j] * dz[c]);
      }
    }
  }

  const weightedSum = dot(attn, dAttn);
  const dScores = attn.map((a, j) => a * (dAttn[j] - weightedSum) * scale);

  const dQ = new Array(DIM).fill(0);
  for (let j = 0; j < T; j++) {
    for (let d = 0; d < DIM; d++) {
      dQ[d] += dScores[j] * K[j][d];
      const dK_jd = dScores[j] * Q_last[d];
      for (let r = 0; r < DIM; r++) {
        Wk[r][d] -= lr * X[j][r] * dK_jd;
      }
    }
  }

  for (let r = 0; r < DIM; r++) {
    for (let c = 0; c < DIM; c++) {
      Wq[r][c] -= lr * X[T - 1][r] * dQ[c];
    }
  }

  return loss;
}

// --- 7. TRAINING LOOP ---
for (let epoch = 0; epoch < EPOCHS; epoch++) {
  // Shuffle pairs each epoch
  for (let i = pairs.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [pairs[i], pairs[j]] = [pairs[j], pairs[i]];
  }

  let totalLoss = 0;
  for (const pair of pairs) {
    const X = embedIds(pair.inputIds);
    totalLoss += trainStep(X, pair.targetId, LEARNING_RATE);
  }

  console.log(`Epoch ${epoch + 1}/${EPOCHS} | Avg Loss: ${(totalLoss / pairs.length).toFixed(4)}`);
}

// --- 8. SAVE TRAINED WEIGHTS ---
fs.writeFileSync(
  MODEL_FILE,
  JSON.stringify({
    vocab,
    maxLen: MAX_LEN,
    dim: DIM,
    Wq,
    Wk,
    Wv,
    Wout,
    W1,
    b1,
    W2,
    b2,
    ffnHidden: FFN_HIDDEN,
  })
);
console.log(`Saved Transformer weights to ${MODEL_FILE}`);
