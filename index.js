// index.js: query / search using the saved index from train.js
//
const fs = require("fs");

const INDEX_FILE = "/home/webdev4/projects/ai/search_index.json";
// argv[2] is kept as a placeholder so the CLI shape stays the same as before:
//   node index.js corpus.txt --query="your words here"
const queries = process.argv.slice(3);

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

function tokenize(text) {
  return (text.toLowerCase().match(/[a-z]+/g) ?? []).filter(
    (w) => w.length > 1 && !STOP.has(w),
  );
}

const dot = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};

function cosineDense(a, b) {
  return dot(a, b) / (Math.sqrt(dot(a, a)) * Math.sqrt(dot(b, b)) || 1);
}

function nearestDense(W, word, topN = 5) {
  const target = W.get(word);
  if (!target) return [];
  const scores = [];
  for (const [other, vec] of W) {
    if (other !== word && counts.get(other) > 5)
      scores.push([other, cosineDense(target, vec)]);
  }
  return scores.sort((x, y) => y[1] - x[1]).slice(0, topN);
}

function nearestDenseSentence(queryVec, topN = 5) {
  const scores = [];
  for (let sentenceVec of sentenceVecs) {
    scores.push([sentenceVec, cosineDense(sentenceVec[1], queryVec)]);
  }
  return scores.sort((x, y) => y[1] - x[1]).slice(0, topN);
}

// ---------- Load the index (no training here) ----------
const data = loadIndex();
const W = new Map(Object.entries(data.wordVectors));
const sentenceVecs = data.sentenceData;

// rebuild the same helper state train.js had, but from the saved sentences
const sentences = sentenceVecs.map(([sen]) => sen);

const wordCountSentence = new Map();
for (const w of W.keys()) {
  for (const sen of sentences) {
    if (sen.includes(w)) {
      const sentencesPerWord = wordCountSentence.get(w) ?? [];
      sentencesPerWord.push(sen);
      wordCountSentence.set(w, sentencesPerWord);
    }
  }
}

const counts = new Map();
for (const sen of sentences) {
  for (const w of tokenize(sen)) counts.set(w, (counts.get(w) ?? 0) + 1);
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

// ---------- Query ----------

let userQuery = queries.filter((query) => {
  return query.includes("--query");
});

userQuery = userQuery[0].replace("--query=", "").replace(/\s+/g, " ") // turn \n, \r, and multiple spaces into a single space
  .replace(/^["'\s]+|["'\s]+$/g, "") // trim quotes and whitespace from start/end
  .toLowerCase();
const queryVec = tfIDF(userQuery, 100);

const show = (list) =>
  list.map(([w, s]) => `${w} (${s.toFixed(2)})`).join(", ");
console.log("sentance:", nearestDenseSentence(queryVec));

// // --------------------- Match Sentence with whole query -------------------------
// (kept from the original file as-is; kept commented out just like before)
//
// for (const q of queries) {
//   if (!table.has(q)) {
//     console.log(`\n"${q}" not found in the text`);
//     continue;
//   }
//   const show = (list) =>
//     list.map(([w, s]) => `${w} (${s.toFixed(2)})`).join(", ");
//   console.log(`\n=== ${q} ===`);
//   console.log("counts :", show(nearest(table, q, 8)));
//   console.log("PPMI   :", show(nearest(ppmi, q, 8)));
//   console.log("trained:", show(nearestDense(vectors, q, 8)));
// }

function loadIndex() {
  if (!fs.existsSync(INDEX_FILE)) return null;
  const raw = fs.readFileSync(INDEX_FILE, "utf-8");
  return JSON.parse(raw);
}
