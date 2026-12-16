import type {
  Compound,
  GpData,
  RaceData,
  Segment,
  SimLap,
  SimResult,
  StintSummary,
  Strategy,
  Stop,
} from "./types";

const DRY: Compound[] = ["SOFT", "MEDIUM", "HARD"];

const KIND: Record<string, SimLap["kind"]> = {
  c: "continuity",
  p: "persistence",
  i: "in",
  o: "out",
  n: "postpit",
};

export function strategyKey(s: Strategy): string {
  if (!s.stops.length) return "stay";
  return s.stops.map((x) => `${x.lap}${x.compound[0]}`).join("-");
}

export function sameStrategy(a: Strategy, b: Strategy): boolean {
  return strategyKey(a) === strategyKey(b);
}

const WET: Compound[] = ["INTERMEDIATE", "WET"];
export const MAX_STOPS = 3;

const k = (x: Stop) => `${x.lap}|${x.compound}`;

/** Nó exportado com os segmentos possíveis para a parada `index`, dadas as anteriores. */
export function stopNode(data: GpData, prev: Stop[], index: number): Record<string, Record<string, Segment>> | undefined {
  if (index === 0) return data.one;
  if (index === 1) return data.two[k(prev[0]!)];
  if (index === 2) return data.three?.[`${k(prev[0]!)}|${k(prev[1]!)}`];
  return undefined;
}

/** Segmentos na ordem em que cobrem a corrida após a volta de decisão. */
function segmentsFor(data: GpData, s: Strategy): { seg: Segment; from: number; to: number }[] | string {
  const D = data.meta.decisionLap;
  const N = data.meta.totalLaps;
  const stops = [...s.stops].sort((a, b) => a.lap - b.lap);
  if (stops.length > MAX_STOPS) return "O modelo só calculou cenários com até três paradas a partir da decisão.";
  const parts: { seg: Segment; from: number; to: number }[] = [{ seg: data.stay, from: D + 1, to: (stops[0]?.lap ?? N + 1) - 1 }];
  for (let i = 0; i < stops.length; i++) {
    const seg = stopNode(data, stops, i)?.[String(stops[i]!.lap)]?.[stops[i]!.compound];
    if (!seg) return `Parada ${i + 1} na volta ${stops[i]!.lap} com ${stops[i]!.compound} não foi calculada pelo modelo.`;
    parts.push({ seg, from: stops[i]!.lap, to: (stops[i + 1]?.lap ?? N + 1) - 1 });
  }
  return parts;
}

export function compoundRuleViolation(data: GpData, s: Strategy): string | null {
  if (data.meta.rainfall === true) return null;
  const used = new Set<Compound>([...data.usedBefore, data.start.compound, ...s.stops.map((x) => x.compound)]);
  const dry = [...used].filter((c) => DRY.includes(c));
  const wet = [...used].some((c) => c === "INTERMEDIATE" || c === "WET");
  if (!wet && dry.length < 2) return "Regulamento: em pista seca é obrigatório usar dois compostos secos diferentes.";
  return null;
}

/** Compõe a corrida volta a volta. Voltas até a decisão são observadas; depois, previsões do modelo. */
export function simulate(data: GpData, strategy: Strategy): SimResult {
  const D = data.meta.decisionLap;
  const N = data.meta.totalLaps;
  const fuel = data.meta.fuelGain;
  const stops = [...strategy.stops].sort((a, b) => a.lap - b.lap);
  const st: Strategy = { stops };
  const sequence: Compound[] = [data.start.compound, ...stops.map((x) => x.compound)];
  const parts = segmentsFor(data, st);
  const empty: SimResult = {
    strategy: st,
    laps: [],
    stints: [],
    totalSeconds: NaN,
    predictedSeconds: NaN,
    sequence,
    valid: false,
  };
  if (typeof parts === "string") return { ...empty, invalidReason: parts };

  const laps: SimLap[] = [];
  let cumulative: number | null = 0;
  // Prefixo observado
  for (const o of data.observed) {
    if (o.lap > D) break;
    cumulative = cumulative != null && o.t != null ? cumulative + o.t : null;
    laps.push({
      lap: o.lap,
      t: o.t,
      band: null,
      compound: o.c,
      age: o.age,
      stint: o.stint,
      kind: "observed",
      provenance: "observed",
      histRate: null,
      degradation: null,
      cumulative,
      clean: o.elig && o.c != null && o.stint != null && !o.pitIn && !o.pitOut,
    });
  }
  cumulative = data.prefixObservedSeconds;

  let predicted = 0;
  let stint = data.start.stint;
  let missing: number | null = null;
  parts.forEach((p, idx) => {
    if (idx > 0) stint += 1;
    const compound = idx === 0 ? data.start.compound : stops[idx - 1]!.compound;
    for (let lap = p.from; lap <= p.to; lap++) {
      const i = lap - p.seg.start;
      const t = p.seg.t[i];
      if (t == null || i < 0 || i >= p.seg.t.length) {
        missing ??= lap;
        continue;
      }
      predicted += t;
      if (cumulative != null) cumulative += t;
      const kind = KIND[p.seg.m[i] ?? ""] ?? "continuity";
      laps.push({
        lap,
        t,
        band: p.seg.b[i] ?? null,
        compound: kind === "in" ? sequence[idx - 1] ?? compound : compound,
        age: p.seg.age[i] ?? null,
        stint: kind === "in" ? stint - 1 : stint,
        kind,
        provenance: stops.length || idx > 0 ? "hypothetical" : "model",
        histRate: p.seg.h[i] ?? null,
        degradation: null,
        cumulative,
      });
    }
  });
  if (missing != null) return { ...empty, invalidReason: `O modelo não forneceu tempo para a volta ${missing}.` };

  // Proxy de degradação por stint: ritmo corrigido pelo combustível menos a referência do início do stint.
  const byStint = new Map<number, SimLap[]>();
  for (const l of laps) {
    if (l.stint == null) continue;
    const group = byStint.get(l.stint) ?? [];
    group.push(l);
    byStint.set(l.stint, group);
  }
  for (const group of byStint.values()) {
    const clean = group.filter((l) => l.kind !== "in" && l.kind !== "out" && l.clean !== false && l.t != null);
    const ref = median(clean.slice(0, 3).map((l) => l.t! + fuel * (l.lap - 1)));
    if (ref == null) continue;
    for (const l of clean) l.degradation = round3(l.t! + fuel * (l.lap - 1) - ref);
  }

  const stints: StintSummary[] = [...byStint.entries()].map(([n, g]) => {
    const pred = g.filter((l) => l.provenance !== "observed");
    const clean = pred.filter((l) => l.kind !== "in" && l.kind !== "out");
    const rates = pred.map((l) => l.histRate).filter((x): x is number => x != null);
    const lastDeg = [...g].reverse().find((l) => l.degradation != null)?.degradation ?? null;
    return {
      stint: n,
      compound: g[g.length - 1]!.compound,
      startLap: g[0]!.lap,
      endLap: g[g.length - 1]!.lap,
      laps: g.length,
      avgPace: clean.length ? round3(clean.reduce((a, l) => a + l.t!, 0) / clean.length) : null,
      degradationEnd: lastDeg,
      histRateAvg: rates.length ? round3(rates.reduce((a, b) => a + b, 0) / rates.length) : null,
      provenance: pred.length ? pred[0]!.provenance : "observed",
    };
  });

  const rule = compoundRuleViolation(data, st);
  return {
    strategy: st,
    laps,
    stints,
    totalSeconds: cumulative == null ? null : round3(cumulative),
    predictedSeconds: round3(predicted),
    sequence,
    valid: rule == null,
    invalidReason: rule ?? undefined,
    stopDetails: stops.map((_, i) => data.pit[stops.slice(0, i + 1).map(k).join("|")] ?? null),
  };
}

export function usesWet(s: Strategy): boolean {
  return s.stops.some((x) => WET.includes(x.compound));
}

/** Todas as estratégias que o pacote efetivamente calculou (grade exportada). */
export function enumerateStrategies(data: GpData): Strategy[] {
  const out: Strategy[] = [];
  const walk = (prev: Stop[]) => {
    out.push({ stops: prev });
    if (prev.length >= MAX_STOPS) return;
    const node = stopNode(data, prev, prev.length);
    if (!node) return;
    for (const lap of Object.keys(node).map(Number).sort((a, b) => a - b))
      for (const c of data.available) if (node[String(lap)]?.[c]) walk([...prev, { lap, compound: c }]);
  };
  walk([]);
  return out;
}

export interface Ranking {
  results: SimResult[]; // válidos, ordenados pelo tempo total estimado
  invalid: SimResult[];
  best: SimResult | null;
  bestByStops: Record<number, SimResult | undefined>;
  bestBySequence: SimResult[];
  evaluated: number;
}

export function rankStrategies(data: GpData): Ranking {
  // Em corrida seca, Inter/Wet ficam só no editor: o modelo tem pouca chuva no treino e não entram na recomendação.
  const dry = data.meta.rainfall !== true;
  const all = enumerateStrategies(data)
    .filter((s) => !dry || !usesWet(s))
    .map((s) => simulate(data, s));
  return rankResults(all);
}

/** O prefixo observado é compartilhado por todos os planos de um GP. */
export function raceDelta(other: SimResult, reference: SimResult): number {
  return round3(other.predictedSeconds - reference.predictedSeconds);
}

export function rankResults(all: SimResult[]): Ranking {
  const ok = all.filter((r) => r.valid && Number.isFinite(r.predictedSeconds));
  ok.sort((a, b) => a.predictedSeconds - b.predictedSeconds);
  const bestByStops: Record<number, SimResult | undefined> = {};
  const seq = new Map<string, SimResult>();
  for (const r of ok) {
    const n = r.strategy.stops.length;
    bestByStops[n] ??= r;
    const k = `${n}:${r.sequence.join(">")}`;
    if (!seq.has(k)) seq.set(k, r);
  }
  return {
    results: ok,
    invalid: all.filter((r) => !r.valid),
    best: ok[0] ?? null,
    bestByStops,
    bestBySequence: [...seq.values()],
    evaluated: all.length,
  };
}

/** Voltas calculadas para a parada `index`, dado o número total de paradas e as anteriores. */
export function allowedLaps(data: RaceData, stops: Stop[], index: number): number[] {
  if (data.schema === "pitwall-live-1") {
    const { firstPitLap, lastPitLap, minStint } = data.limits;
    const previous = stops[index - 1];
    const first = previous ? previous.lap + minStint : firstPitLap;
    const last = lastPitLap - (stops.length - index - 1) * minStint;
    return Array.from({ length: Math.max(0, last - first + 1) }, (_, i) => first + i);
  }
  const n = stops.length;
  if (index === 0) {
    if (n <= 1) return data.grid.one;
    if (n === 2) return data.grid.twoP1;
    return [...new Set(Object.keys(data.three ?? {}).map((x) => Number(x.split("|")[0])))].sort((a, b) => a - b);
  }
  const node = stopNode(data, stops, index);
  if (!node) return [];
  let laps = Object.keys(node).map(Number);
  if (index === 1 && n >= 3) {
    const pre = `${k(stops[0]!)}|`;
    const ok = new Set(Object.keys(data.three ?? {}).filter((x) => x.startsWith(pre)).map((x) => Number(x.split("|")[2])));
    laps = laps.filter((l) => ok.has(l));
  }
  return laps.sort((a, b) => a - b);
}

export function nearest(values: number[], target: number): number | null {
  if (!values.length) return null;
  return values.reduce((best, v) => (Math.abs(v - target) < Math.abs(best - target) ? v : best), values[0]!);
}

/** Ajusta uma estratégia editada para o cenário calculado mais próximo. */
export function snapStrategy(data: RaceData, s: Strategy): Strategy {
  const stops = [...s.stops];
  if (data.schema === "pitwall-sim-1") stops.sort((a, b) => a.lap - b.lap);
  const maxStops = data.schema === "pitwall-live-1" ? data.limits.maxStops : MAX_STOPS;
  if (stops.length > maxStops) stops.length = maxStops;
  const out: Stop[] = [];
  for (let i = 0; i < stops.length; i++) {
    const want = stops[i]!;
    const cand = allowedLaps(data, [...out, ...stops.slice(i)], i).filter(
      (l) => data.schema === "pitwall-live-1" || !!stopNode(data, out, i)?.[String(l)]?.[want.compound],
    );
    const lap = nearest(cand, want.lap);
    if (lap == null) break;
    out.push({ lap, compound: want.compound });
  }
  return { stops: out };
}

export interface Comparison {
  deltaTotal: number;
  deltaAvgPace: number | null;
  deltaDegradation: number | null;
  sequenceChanged: boolean;
  stopsChanged: number;
}

export function compare(base: SimResult, other: SimResult): Comparison {
  const avg = (r: SimResult) => {
    const v = r.laps.filter((l) => l.provenance !== "observed" && l.kind !== "in" && l.kind !== "out");
    return v.length ? v.reduce((a, l) => a + l.t!, 0) / v.length : null;
  };
  const maxDeg = (r: SimResult) => {
    const v = r.stints.map((s) => s.degradationEnd).filter((x): x is number => x != null);
    return v.length ? Math.max(...v) : null;
  };
  const a1 = avg(base);
  const a2 = avg(other);
  const d1 = maxDeg(base);
  const d2 = maxDeg(other);
  return {
    deltaTotal: raceDelta(other, base),
    deltaAvgPace: a1 != null && a2 != null ? round3(a2 - a1) : null,
    deltaDegradation: d1 != null && d2 != null ? round3(d2 - d1) : null,
    sequenceChanged: base.sequence.join(">") !== other.sequence.join(">"),
    stopsChanged: other.strategy.stops.length - base.strategy.stops.length,
  };
}

export function median(v: number[]): number | null {
  const s = v.filter(Number.isFinite).sort((a, b) => a - b);
  if (!s.length) return null;
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
}

export function round3(x: number): number {
  return Math.round(x * 1000) / 1000;
}
