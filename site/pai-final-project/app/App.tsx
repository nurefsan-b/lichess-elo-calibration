import {useMemo, useState} from 'react';
import type {ReactElement} from 'react';
import {Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis} from 'recharts';
import './App.css';
import raw from './chess_summary.json';
import {
  type Draws,
  type Params,
  expectedScore,
  log10Score,
  logisticForm,
  matchDistribution,
  matchResult,
  pct,
  plain,
  points,
  withCommas,
} from './model';

// ---------- the shape of chess_summary.json ----------
interface Bin {
  bin_start: number;
  games: number;
  observed: number;
  se: number;
  expected_M1: number;
  expected_M2: number;
  expected_M3: number;
}
interface Fit {
  params: Params;
  calibration_error_pp: number;
  mean_loglik: number;
  favorite_gap_pp: number;
  c_ci95?: number[];
  s_ci95?: number[];
}
interface TestFit extends Fit {
  train_calibration_error_pp: number;
  train_mean_loglik: number;
}
interface NoiseSim {
  s_obs: number;
  tau_star: number;
  lam: number;
  grid: {tau: number; lam: number; c_hat: number; s_hat: number}[];
  curves: {
    tau0: {bin_start: number[]; gap_sim: number[]; gap_real: number[]};
    tau_star: {bin_start: number[]; gap_sim: number[]; gap_real: number[]};
  };
}
interface Summary {
  meta: {extraction: {games_read: number; dropped_abandoned: number; kept: number}};
  overall: {games: number; white_win: number; draw: number; black_win: number};
  calibration: {all: Bin[]; no1500: Bin[]; by_speed: Record<string, Bin[]>};
  models: {all: Record<'M1' | 'M2' | 'M3', Fit>};
  draws: Draws;
  predictions: {
    t1: {white_score: number; ci95: number[]; n: number; verdict: string};
    t2: {favorite_gap: number; ci95: number[]; verdict: string};
    t3: {games_both_ge_2400: number; verdict: string};
    t4: {draw_rate: number; verdict: string};
  };
  noise_sim: {all: NoiseSim};
  test: null | {
    games: number;
    models: Record<'M1' | 'M2' | 'M3', TestFit>;
    t1: {white_score: number};
    t2: {favorite_gap: number};
    t5: {train_calibration_error_pp: number; test_calibration_error_pp: number; abs_diff_pp: number; verdict: string};
  };
}
const data = raw as unknown as Summary;

// ---------- small helpers ----------
const BLUE = '#1a5fb4';
const ORANGE = '#b35900';
const DARK = '#1b1b1b';
const TICK = {fontSize: 16, fill: '#333333'};
const TIP = {fontSize: 16};
const LEGEND = {fontSize: 16};

function ChartBox({label, height = 340, children}: {label: string; height?: number; children: ReactElement}) {
  return (
    <div role="img" aria-label={label} className="chart" style={{height}}>
      <ResponsiveContainer width="100%" height="100%">
        {children}
      </ResponsiveContainer>
    </div>
  );
}

function Scroll({label, children}: {label: string; children: ReactElement}) {
  return (
    <div className="scroll" role="region" aria-label={label} tabIndex={0}>
      {children}
    </div>
  );
}

/** Average gap: games-weighted average of |what happened - what the model said| over the bins. */
function averageGap(bins: Bin[], key: 'expected_M1' | 'expected_M2' | 'expected_M3'): number {
  const total = bins.reduce((a, b) => a + b.games, 0);
  return (bins.reduce((a, b) => a + b.games * Math.abs(b.observed - b[key]), 0) / total) * 100;
}

const VERDICT_TEXT: Record<string, string> = {held: 'Held', missed: 'Missed', inconclusive: 'Unclear', pending: 'Not opened yet'};
function Verdict({v}: {v: string}) {
  return <span className={`verdict verdict-${v}`}>{VERDICT_TEXT[v] ?? v}</span>;
}

const MODEL_NAMES = {
  M1: 'Model 1: plain Elo',
  M2: 'Model 2: Elo plus a White advantage',
  M3: 'Model 3: Model 2 plus a flatter curve',
} as const;

// ---------- section 1: guesses ----------
function Guesses() {
  const p = data.predictions;
  const test = data.test;
  const rows = [
    {
      text: 'When the rating gap is near zero (under 25 points), White scores between 52% and 55%.',
      sure: 80,
      result: `${pct(p.t1.white_score, 2)} in April (range ${pct(p.t1.ci95[0], 2)} to ${pct(p.t1.ci95[1], 2)})${
        test ? `, ${pct(test.t1.white_score, 2)} in May` : ''
      }`,
      verdict: p.t1.verdict,
    },
    {
      text: 'When the gap is 200 points or more, the favorite wins less often than Elo says, by more than 2 points.',
      sure: 60,
      result: `${points(100 * p.t2.favorite_gap, 2)} points in April${
        test ? `, ${points(100 * test.t2.favorite_gap, 2)} in May` : ''
      }`,
      verdict: p.t2.verdict,
    },
    {
      text: 'In April, fewer than 2,000 games have two players who are both rated 2400 or more.',
      sure: 70,
      result: `${withCommas(p.t3.games_both_ge_2400)} games`,
      verdict: p.t3.verdict,
    },
    {
      text: 'Fewer than 5% of games end in a draw.',
      sure: 70,
      result: pct(p.t4.draw_rate, 2),
      verdict: p.t4.verdict,
    },
    {
      text: "Elo's average gap in May (the locked test month) is within 1 point of its average gap in April.",
      sure: 80,
      result: test
        ? `${plain(test.t5.train_calibration_error_pp)} in April, ${plain(test.t5.test_calibration_error_pp)} in May`
        : 'The test month is still locked',
      verdict: test ? test.t5.verdict : 'pending',
    },
  ];
  return (
    <>
      <ol className="guesses">
        {rows.map((r, i) => (
          <li key={i} className="guess">
            <p className="guess-head">
              Guess {i + 1}: <Verdict v={r.verdict} />
            </p>
            <p>
              {r.text} <span className="note">I was {r.sure}% sure.</span>
            </p>
            <p className="note">
              <strong>What I found:</strong> {r.result}
            </p>
          </li>
        ))}
      </ol>
      <p className="note">
        I wrote guesses 2 and 5 before I saw any results. I settled guesses 1, 3 and 4 after I had seen the number of
        games and how many games White won, drew and lost, so those three are informed guesses, not clean ones. Guess 1
        was still wrong: White's first-move advantage is smaller than I expected.
      </p>
    </>
  );
}

// ---------- section 3: the models ----------
function Models() {
  const m = data.models.all;
  const test = data.test;
  const names = ['M1', 'M2', 'M3'] as const;
  const bins = data.calibration.all;
  const m3 = m.M3;
  const f3 = logisticForm(m3.params);
  return (
    <>
      <Scroll label="Table of the three models with their parameters, score and average gap">
        <table>
          <caption className="sr-only">The three models with their parameters, score and average gap</caption>
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Parameters found on April</th>
              <th scope="col">Score per game, April</th>
              <th scope="col">Average gap, April</th>
              {test && <th scope="col">Score per game, May</th>}
              {test && <th scope="col">Average gap, May</th>}
            </tr>
          </thead>
          <tbody>
            {names.map(n => (
              <tr key={n}>
                <th scope="row">{MODEL_NAMES[n]}</th>
                <td>
                  {n === 'M1' && 'none to find'}
                  {n === 'M2' && `c = ${plain(m.M2.params.c, 1)}`}
                  {n === 'M3' && `c = ${plain(m.M3.params.c, 1)}, s = ${plain(m.M3.params.s, 3)}`}
                </td>
                <td>{plain(log10Score(m[n].mean_loglik), 4)}</td>
                <td>{plain(averageGap(bins, `expected_${n}`))} points</td>
                {test && <td>{plain(log10Score(test.models[n].mean_loglik), 4)}</td>}
                {test && <td>{plain(test.models[n].calibration_error_pp)} points</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </Scroll>
      <p className="note">
        Score is log10 of the chance the model gave to what happened, averaged over games, so higher is better. A draw
        counts as half a win. Scores can only be compared inside one month, because the months differ in how many draws
        and how many close games they have. Model 3 beats plain Elo by about{' '}
        {plain(log10Score(m.M3.mean_loglik) - log10Score(m.M1.mean_loglik), 4)} per game in April
        {test
          ? ` and by about ${plain(log10Score(test.models.M3.mean_loglik) - log10Score(test.models.M1.mean_loglik), 4)} in May`
          : ''}
        .
      </p>
      <p>
        Model 3 written as logistic regression is <strong>σ(w·d + b)</strong> with weight w = {plain(f3.w, 5)} and bias b ={' '}
        {plain(f3.b, 4)}. Plain Elo is the same formula with w = ln(10)/400 = {plain(Math.LN10 / 400, 5)} and b = 0. The
        flatness s makes the weight smaller: s = {plain(m3.params.s, 3)} means each extra rating point is worth{' '}
        {pct(1 / m3.params.s, 0)} of what Elo says.
      </p>
      {m3.c_ci95 && m3.s_ci95 && (
        <p className="note">
          Ranges for the parameters from 200 re-draws of the April games: c from {plain(m3.c_ci95[0], 1)} to{' '}
          {plain(m3.c_ci95[1], 1)}, s from {plain(m3.s_ci95[0], 3)} to {plain(m3.s_ci95[1], 3)}. These ranges are too
          narrow, because I treated games as independent and the same players appear in many games.
        </p>
      )}
    </>
  );
}

// ---------- section 4: the gap charts ----------
const SUBSETS: {key: string; label: string}[] = [
  {key: 'all', label: 'All games'},
  {key: 'no1500', label: 'Without players rated exactly 1500 (new accounts)'},
  {key: 'blitz', label: 'Blitz games only'},
  {key: 'bullet', label: 'Bullet games only'},
  {key: 'classical', label: 'Classical games only'},
];

function binsFor(key: string): Bin[] {
  if (key === 'all') return data.calibration.all;
  if (key === 'no1500') return data.calibration.no1500;
  return data.calibration.by_speed[key] ?? data.calibration.all;
}

function GapCharts() {
  const [subset, setSubset] = useState('all');
  const available = SUBSETS.filter(s => s.key === 'all' || s.key === 'no1500' || data.calibration.by_speed[s.key]);
  const bins = binsFor(subset);
  const rows = useMemo(
    () =>
      bins.map(b => ({
        d: b.bin_start + 25,
        observed: 100 * b.observed,
        elo: 100 * b.expected_M1,
        mine: 100 * b.expected_M3,
        gapElo: 100 * (b.observed - b.expected_M1),
        gapMine: 100 * (b.observed - b.expected_M3),
      })),
    [bins],
  );
  const games = bins.reduce((a, b) => a + b.games, 0);
  return (
    <>
      <div className="controls">
        <label htmlFor="subset">Which April games to look at</label>
        <select id="subset" value={subset} onChange={e => setSubset(e.target.value)}>
          {available.map(s => (
            <option key={s.key} value={s.key}>
              {s.label}
            </option>
          ))}
        </select>
        <p aria-live="polite" className="note">
          {withCommas(games)} games in 50-point groups of the rating gap. Average gap here: Elo{' '}
          <strong>{plain(averageGap(bins, 'expected_M1'))} points</strong>, Model 3{' '}
          <strong>{plain(averageGap(bins, 'expected_M3'))} points</strong>.
        </p>
      </div>

      <h3>How often White scores, for each rating gap</h3>
      <ChartBox label="Line chart of White's score against the rating gap. Black dots show what happened. The Elo curve is steeper than the dots, and the Model 3 curve follows them.">
        <LineChart data={rows} margin={{top: 8, right: 24, bottom: 40, left: 16}}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis
            dataKey="d"
            type="number"
            domain={[-600, 600]}
            ticks={[-600, -400, -200, 0, 200, 400, 600]}
            tick={TICK}
            label={{value: 'Rating gap d (White minus Black)', position: 'insideBottom', offset: -28, fontSize: 16}}
          />
          <YAxis domain={[0, 100]} tick={TICK} width={64} label={{value: "White's score (%)", angle: -90, position: 'insideLeft', fontSize: 16}} />
          <Tooltip formatter={value => `${Number(value).toFixed(1)}%`} contentStyle={TIP} />
          <Legend verticalAlign="top" wrapperStyle={LEGEND} />
          <Line dataKey="observed" name="What happened" stroke={DARK} strokeWidth={0} legendType="circle" dot={{r: 4, fill: DARK, stroke: DARK}} isAnimationActive={false} />
          <Line dataKey="elo" name="Elo says" stroke={BLUE} strokeWidth={3} strokeDasharray="7 4" dot={false} isAnimationActive={false} />
          <Line dataKey="mine" name="Model 3 says" stroke={ORANGE} strokeWidth={3} dot={false} isAnimationActive={false} />
        </LineChart>
      </ChartBox>

      <h3>The gap: what happened minus what the model said</h3>
      <ChartBox label="Line chart of the gap in percentage points against the rating gap. The Elo line is S-shaped, positive for underdogs and negative for favorites. The Model 3 line stays close to zero.">
        <LineChart data={rows} margin={{top: 8, right: 24, bottom: 40, left: 16}}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis
            dataKey="d"
            type="number"
            domain={[-600, 600]}
            ticks={[-600, -400, -200, 0, 200, 400, 600]}
            tick={TICK}
            label={{value: 'Rating gap d (White minus Black)', position: 'insideBottom', offset: -28, fontSize: 16}}
          />
          <YAxis tick={TICK} width={64} label={{value: 'Gap (points)', angle: -90, position: 'insideLeft', fontSize: 16}} />
          <Tooltip formatter={value => `${Number(value).toFixed(1)} points`} contentStyle={TIP} />
          <Legend verticalAlign="top" wrapperStyle={LEGEND} />
          <ReferenceLine y={0} stroke="#555555" />
          <Line dataKey="gapElo" name="Elo" stroke={BLUE} strokeWidth={3} dot={{r: 3}} isAnimationActive={false} />
          <Line dataKey="gapMine" name="Model 3" stroke={ORANGE} strokeWidth={3} dot={{r: 3}} isAnimationActive={false} />
        </LineChart>
      </ChartBox>
      <p>
        Read the Elo line from left to right. On the left, White is the underdog and scores <em>more</em> than Elo
        says. On the right, White is the favorite and scores <em>less</em> than Elo says. Elo is{' '}
        <strong>overconfident</strong>: the stronger player wins less often than the formula claims. The effect
        shows up in every kind of game I checked, and with or without the new accounts, though it is smaller in bullet.
      </p>
    </>
  );
}

// ---------- section 6: rating noise (simulated) ----------
function NoiseStory() {
  const sim = data.noise_sim.all;
  const star = sim.grid.reduce((best, g, i) => (Math.abs(g.tau - sim.tau_star) < Math.abs(sim.grid[best].tau - sim.tau_star) ? i : best), 0);
  const [idx, setIdx] = useState(star);
  const g = sim.grid[idx];
  const sRows = sim.grid.map(x => ({tau: x.tau, s: x.s_hat}));
  const sMax = Math.ceil(Math.max(...sim.grid.map(x => x.s_hat)));
  const sTicks = Array.from({length: sMax}, (_, i) => i + 1);
  const tauTicks = sim.grid.filter((_, i) => i % 2 === 0).map(x => x.tau);
  const cur = sim.curves;
  const gapRows = cur.tau_star.bin_start.map((b, i) => ({
    d: b + 25,
    real: 100 * cur.tau_star.gap_real[i],
    noise: 100 * cur.tau_star.gap_sim[i],
    whiteOnly: 100 * cur.tau0.gap_sim[i],
  }));
  return (
    <>
      <p>
        <span className="tag">Simulated</span> Here is a story that could explain the flat curve. Every player has a true
        strength. Their rating is the true strength plus a random error from a Normal distribution with standard
        deviation τ (tau). Games are decided by the Elo formula applied to the <em>true</em> strengths. The players
        who meet are the real pairs of ratings from the April games, so who plays whom is not made up. If τ is zero,
        ratings are exact. When τ is bigger, a large rating gap often overstates the real gap, so favorites win less
        often than the rating says.
      </p>
      <div className="controls">
        <label htmlFor="tau">
          Rating error τ: <strong>{g.tau} rating points</strong>
        </label>
        <input id="tau" type="range" min={0} max={sim.grid.length - 1} step={1} value={idx} onChange={e => setIdx(Number(e.target.value))} />
        <p aria-live="polite">
          With this τ, the simulated games need a flatness of <strong>s = {plain(g.s_hat, 3)}</strong>. The real games
          needed <strong>s = {plain(sim.s_obs, 3)}</strong>.
        </p>
      </div>
      <ChartBox
        label="Line chart of the flatness s the simulation produces for each rating error tau. It rises from 1 at tau 0. A dashed line marks the real value of s."
        height={300}
      >
        <LineChart data={sRows} margin={{top: 8, right: 24, bottom: 40, left: 16}}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="tau" type="number" domain={[0, sim.grid[sim.grid.length - 1].tau]} ticks={tauTicks} tick={TICK} label={{value: 'Rating error τ (points)', position: 'insideBottom', offset: -28, fontSize: 16}} />
          <YAxis domain={[1, sMax]} ticks={sTicks} tick={TICK} width={64} label={{value: 'Simulated s', angle: -90, position: 'insideLeft', fontSize: 16}} />
          <Tooltip formatter={value => Number(value).toFixed(3)} contentStyle={TIP} />
          <ReferenceLine y={sim.s_obs} stroke={DARK} strokeDasharray="6 4" />
          <ReferenceLine x={g.tau} stroke={ORANGE} strokeWidth={2} />
          <Line dataKey="s" name="Simulated s" stroke={BLUE} strokeWidth={3} dot={{r: 4}} isAnimationActive={false} />
        </LineChart>
      </ChartBox>
      <p>
        A rating error of about <strong>{plain(sim.tau_star, 0)} points</strong> per player gives the same flatness as
        the real games. I could not check whether that is realistic, because the game files do not contain Lichess's
        own uncertainty values.
      </p>
      <h3>Does the simulated gap have the same shape as the real one?</h3>
      <ChartBox
        label="Line chart of the gap in percentage points against the rating gap. The real gap is S-shaped and levels off at the ends. The simulation with rating error follows it in the middle but fades toward zero at the ends. The simulation with only a White advantage is nearly flat."
      >
        <LineChart data={gapRows} margin={{top: 8, right: 24, bottom: 40, left: 16}}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="d" type="number" domain={[-600, 600]} ticks={[-600, -400, -200, 0, 200, 400, 600]} tick={TICK} label={{value: 'Rating gap d (White minus Black)', position: 'insideBottom', offset: -28, fontSize: 16}} />
          <YAxis tick={TICK} width={64} label={{value: 'Gap (points)', angle: -90, position: 'insideLeft', fontSize: 16}} />
          <Tooltip formatter={value => `${Number(value).toFixed(1)} points`} contentStyle={TIP} />
          <Legend verticalAlign="top" wrapperStyle={LEGEND} />
          <ReferenceLine y={0} stroke="#555555" />
          <Line dataKey="real" name="Real games" stroke={DARK} strokeWidth={3} dot={{r: 3}} isAnimationActive={false} />
          <Line dataKey="noise" name={`Simulated, error τ = ${plain(sim.tau_star, 0)}`} stroke={ORANGE} strokeWidth={3} strokeDasharray="7 4" dot={false} isAnimationActive={false} />
          <Line dataKey="whiteOnly" name="Simulated, no rating error" stroke={BLUE} strokeWidth={3} strokeDasharray="2 4" dot={false} isAnimationActive={false} />
        </LineChart>
      </ChartBox>
      <p>
        Rating error alone gets the slope and the middle of the curve right. It does <strong>not</strong> get the ends
        right: in the real games the gap stays near 5 points for the biggest rating gaps, while in the simulation it
        fades toward zero. So rating error is one reasonable part of the answer, not the whole answer. I did not test
        other explanations, such as Lichess using the Glicko-2 system and not Elo, or a few players whose ratings are
        far off.
      </p>
    </>
  );
}

// ---------- section 7: match calculator ----------
function MatchCalculator() {
  const [ratingA, setRatingA] = useState(1800);
  const [ratingB, setRatingB] = useState(1600);
  const [games, setGames] = useState(10);
  const m3 = data.models.all.M3.params;
  const elo: Params = {c: 0, s: 1};
  const result = useMemo(() => {
    const dEloDist = matchDistribution(ratingA, ratingB, games, elo, data.draws);
    const dMineDist = matchDistribution(ratingA, ratingB, games, m3, data.draws);
    return {
      elo: matchResult(dEloDist, games),
      mine: matchResult(dMineDist, games),
      rows: dEloDist.map((p, k) => ({points: k / 2, elo: 100 * p, mine: 100 * dMineDist[k]})),
    };
  }, [ratingA, ratingB, games]);
  const gameElo = expectedScore(ratingA - ratingB, elo);
  const gameMine = expectedScore(ratingA - ratingB, m3);
  return (
    <>
      <p>
        Pick two players and a number of games. The players swap colors every game, and Player A has White in the first
        game. This is exact arithmetic, not a simulation: it adds up the chances of every possible match score, using
        the win, draw and loss chances of each game.
      </p>
      <div className="controls">
        <label htmlFor="ra">
          Player A rating: <strong>{ratingA}</strong>
        </label>
        <input id="ra" type="range" min={800} max={2600} step={25} value={ratingA} onChange={e => setRatingA(Number(e.target.value))} />
        <label htmlFor="rb">
          Player B rating: <strong>{ratingB}</strong>
        </label>
        <input id="rb" type="range" min={800} max={2600} step={25} value={ratingB} onChange={e => setRatingB(Number(e.target.value))} />
        <label htmlFor="ng">
          Games in the match: <strong>{games}</strong>
        </label>
        <input id="ng" type="range" min={2} max={40} step={2} value={games} onChange={e => setGames(Number(e.target.value))} />
      </div>
      <div aria-live="polite">
        <p>
          Chance that A gets more points than B in the match:{' '}
          <strong>Elo {pct(result.elo.aWins)}</strong>, <strong>Model 3 {pct(result.mine.aWins)}</strong>.
        </p>
        <p className="note">
          Tie: Elo {pct(result.elo.tie)}, Model 3 {pct(result.mine.tie)}. B gets more points: Elo {pct(result.elo.bWins)}, Model 3{' '}
          {pct(result.mine.bWins)}. In one game with A as White, A scores {pct(gameElo)} by Elo and {pct(gameMine)} by Model 3.
        </p>
      </div>
      <ChartBox
        label={`Bar chart of the chance of each possible number of points for player A in a ${games}-game match. Each point total has one blue bar for Elo and one orange bar for Model 3.`}
      >
        <BarChart data={result.rows} margin={{top: 8, right: 24, bottom: 40, left: 16}}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="points" tick={TICK} interval={Math.max(0, Math.ceil((2 * games + 1) / 12) - 1)} label={{value: "Player A's points", position: 'insideBottom', offset: -28, fontSize: 16}} />
          <YAxis tick={TICK} width={64} label={{value: 'Chance (%)', angle: -90, position: 'insideLeft', fontSize: 16}} />
          <Tooltip formatter={value => `${Number(value).toFixed(1)}%`} contentStyle={TIP} />
          <Legend verticalAlign="top" wrapperStyle={LEGEND} />
          <Bar dataKey="elo" name="Elo" fill={BLUE} isAnimationActive={false} />
          <Bar dataKey="mine" name="Model 3" fill={ORANGE} isAnimationActive={false} />
        </BarChart>
      </ChartBox>
      <p>
        Try Player A at 2000 and Player B at 1600, with 2 games, and then add games. In a short match, Model 3 gives the
        weaker player clearly more of a chance than Elo does, because it believes a 400-point gap is worth less. In a
        long match both models say the stronger player almost surely wins, but Model 3 needs more games to get there.
      </p>
    </>
  );
}

// ---------- the page ----------
export default function App() {
  const total = data.overall.games + (data.test?.games ?? 0);
  const t2 = data.predictions.t2;
  const test = data.test;
  const ex = data.meta.extraction;
  return (
    <main className="page">
      <h1>Does a chess rating tell you who will win?</h1>
      <p className="lead">
        I checked the Elo formula on {withCommas(total)} Lichess games. The formula is{' '}
        <strong>overconfident</strong>: when the rating gap is 200 points or more, the stronger player wins about{' '}
        {Math.abs(100 * t2.favorite_gap).toFixed(1)} points less often than the formula says. Making the curve flatter, with one
        extra parameter, fixes most of the problem
        {test ? ', and it still worked on a month that I locked away and opened only once' : ''}.
      </p>

      <section aria-labelledby="s-question">
        <h2 id="s-question">1. The question, and my guesses</h2>
        <p>
          A chess rating is a number. The Elo formula turns the gap between two ratings into a chance of winning, so
          players can guess who will win before a game starts. Lichess does not
          use Elo exactly (it uses a system called Glicko-2), so it is fair to ask: <strong>are the chances calibrated?</strong>{' '}
          When the formula says 75%, does the player win 75% of the time?
        </p>
        <p>I wrote down five guesses, and how sure I was, before I looked at the calibration results:</p>
        <Guesses />
      </section>

      <section aria-labelledby="s-data">
        <h2 id="s-data">2. The data</h2>
        <p>
          The games are from the Lichess open database: rated standard games, all speeds. I used two months. <strong>April
          2015</strong> is the month I used to look at the data and to find parameters. It has {withCommas(ex.games_read)}{' '}
          games, and I removed {withCommas(ex.dropped_abandoned)} that were abandoned, which leaves {withCommas(ex.kept)}.{' '}
          <strong>May 2015</strong>
          {test ? ` (${withCommas(test.games)} games)` : ''} was my <strong>locked test set</strong>: I did not open it until all the
          code and every choice were final.
        </p>
        <p>
          For each game I kept the two ratings, the result and the speed. The rating gap <strong>d</strong> is White's rating minus
          Black's rating. White's <em>score</em> in a game is 1 for a win, 0.5 for a draw and 0 for a loss. In April, White won{' '}
          {pct(data.overall.white_win)} of games, {pct(data.overall.draw)} were draws, and Black won {pct(data.overall.black_win)}.
        </p>
      </section>

      <section aria-labelledby="s-model">
        <h2 id="s-model">3. The models</h2>
        <p>
          <strong>The story.</strong> In each game, the chance that White wins depends only on the rating gap d. Games are
          independent. If the gap is zero, White's expected score is a little above one half, because White moves first. The
          bigger the gap, the closer the expected score gets to 0 or 1, along an S-shaped curve called the sigmoid σ.
        </p>
        <p>
          I compared three versions of this story. Each one has parameters, and I found them by searching for the values with the
          highest score on the April games only.
        </p>
        <Models />
        <p>
          <strong>Average gap</strong> is my one measure of calibration. I put games in groups of 50 rating points, and in each
          group I compare how often White scored with what the model said. The average gap is the average of those differences,
          ignoring the sign, counting each group by its number of games. Smaller is better, and zero would be perfect.
        </p>
      </section>

      <section aria-labelledby="s-gap">
        <h2 id="s-gap">4. Where Elo goes wrong</h2>
        <GapCharts />
      </section>

      <section aria-labelledby="s-test">
        <h2 id="s-test">5. The locked test month</h2>
        {test ? (
          <>
            <p>
              I fixed c and s at their April values and ran them on May, which the models had never seen. I did not change
              anything afterward. Elo's average gap was {plain(test.t5.train_calibration_error_pp)} points in April and{' '}
              {plain(test.t5.test_calibration_error_pp)} in May, so guess 5 <Verdict v={test.t5.verdict} />. Model 3, whose two
              parameters were found on April, kept an average gap of {plain(test.models.M3.calibration_error_pp)} points in May
              (April: {plain(data.models.all.M3.calibration_error_pp)}). The idea that the real curve is flatter than Elo's held
              up on a new month.
            </p>
          </>
        ) : (
          <p>The test month has not been opened in this version of the project.</p>
        )}
      </section>

      <section aria-labelledby="s-why">
        <h2 id="s-why">6. Why is Elo overconfident?</h2>
        <NoiseStory />
      </section>

      <section aria-labelledby="s-play">
        <h2 id="s-play">7. Try it: how likely is a match upset?</h2>
        <MatchCalculator />
      </section>

      <section aria-labelledby="s-sure">
        <h2 id="s-sure">8. How sure am I?</h2>
        <ul>
          <li>
            <strong>Quite sure that Elo was overconfident on Lichess in these two months.</strong> The gap is large, about 5 points for big rating
            differences, and it appeared again in May.
          </li>
          <li>
            <strong>Not sure why.</strong> Rating error explains the slope and the middle of the curve but not the ends. I did not
            separate it from other explanations, such as Glicko-2 versus Elo.
          </li>
          <li>
            <strong>April and May are close.</strong> The same players play in both months, so the test shows that the fit holds
            for the next month. It does not show that it holds for other years or other websites.
          </li>
          <li>
            <strong>The parameter ranges are too narrow</strong>, because games from the same player are not independent.
          </li>
          <li>
            <strong>A draw counts as half a win</strong> in the score, which is a simplification. Draws are only about 4% of games.
          </li>
          <li>
            <strong>What would change my mind:</strong> a month, a year or a website where Elo's chances turn out calibrated, or a
            way to see each player's rating uncertainty, which the game files do not have.
          </li>
        </ul>
      </section>

      <footer>
        <p className="note">
          Data: Lichess open database, rated standard games for April 2015 and May 2015, CC0 license,{' '}
          <a href="https://database.lichess.org/">database.lichess.org</a>. Rating system details:{' '}
          <a href="https://lichess.org/faq">lichess.org/faq</a>.
        </p>
      </footer>
    </main>
  );
}