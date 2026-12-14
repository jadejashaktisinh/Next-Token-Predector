const softmax = (xs) => {
  const m = Math.max(...xs);
  const e = xs.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
};
const dotp = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

function attend(vectors, i) {
  const weights = softmax(vectors.map((v) => dotp(vectors[i], v)));
  const out = vectors[0].map(() => 0);
  vectors.forEach((v, j) => v.forEach((x, k) => { out[k] += weights[j] * x; }));
  return out;
}

const river = [1, 0], bank = [0.9, 0.1], money = [0, 1];
console.log(attend([river, bank], 1)); // expect [0.75, 0.25]
console.log(attend([money, bank], 1)); // expect [0.25, 0.75]
