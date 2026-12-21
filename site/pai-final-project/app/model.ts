export interface Params {
  c: number;
  s: number;
}

export interface Draws {
  abs_diff_bin_start: number[];
  draw_rate: number[];
}

export const LN10 = Math.log(10);

export function expectedScore(d: number, p: Params): number {
  return 1 / (1 + Math.pow(10, -(d + p.c) / (400 * p.s)));
}

export function logisticForm(p: Params): {w: number; b: number} {
  const w = LN10 / (400 * p.s);
  return {w, b: w * p.c};
}


export function drawRate(absD: number, draws: Draws): number {
  let rate = draws.draw_rate[0];
  for (let i = 0; i < draws.abs_diff_bin_start.length; i++) {
    if (absD >= draws.abs_diff_bin_start[i]) rate = draws.draw_rate[i];
  }
  return rate;
}

export function outcomeProbs(d: number, p: Params, draws: Draws): {win: number; draw: number; loss: number} {
  const e = expectedScore(d, p);
  const dr = Math.min(drawRate(Math.abs(d), draws), 2 * Math.min(e, 1 - e));
  return {win: e - dr / 2, draw: dr, loss: 1 - e - dr / 2};
}

export function matchDistribution(ratingA: number, ratingB: number, games: number, p: Params, draws: Draws): number[] {
  let dist: number[] = new Array(2 * games + 1).fill(0);
  dist[0] = 1;
  for (let g = 0; g < games; g++) {
    const aHasWhite = g % 2 === 0;
    const d = aHasWhite ? ratingA - ratingB : ratingB - ratingA;
    const o = outcomeProbs(d, p, draws);
    const aWin = aHasWhite ? o.win : o.loss;
    const aLoss = aHasWhite ? o.loss : o.win;
    const next: number[] = new Array(2 * games + 1).fill(0);
    for (let k = 0; k <= 2 * games; k++) {
      const m = dist[k];
      if (m === 0) continue;
      if (k + 2 <= 2 * games) next[k + 2] += m * aWin;
      if (k + 1 <= 2 * games) next[k + 1] += m * o.draw;
      next[k] += m * aLoss;
    }
    dist = next;
  }
  return dist;
}
export function matchResult(dist: number[], games: number): {aWins: number; tie: number; bWins: number} {
  let aWins = 0;
  let tie = 0;
  let bWins = 0;
  dist.forEach((m, k) => {
    if (k > games) aWins += m;
    else if (k === games) tie += m;
    else bWins += m;
  });
  return {aWins, tie, bWins};
}

export function log10Score(meanNaturalLogLikelihood: number): number {
  return meanNaturalLogLikelihood / LN10;
}

export const pct = (x: number, digits = 1): string => `${(100 * x).toFixed(digits)}%`;
export const points = (x: number, digits = 2): string => `${x >= 0 ? '+' : '\u2212'}${Math.abs(x).toFixed(digits)}`;
export const plain = (x: number, digits = 2): string => x.toFixed(digits).replace('-', '\u2212');
export const withCommas = (n: number): string => n.toLocaleString('en-US');