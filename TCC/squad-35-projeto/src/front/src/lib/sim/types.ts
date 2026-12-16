export type Compound = "SOFT" | "MEDIUM" | "HARD" | "INTERMEDIATE" | "WET";

/** Origem de cada valor exibido. Nunca misturar sem rótulo. */
export type Provenance = "observed" | "model" | "hypothetical";

/**
 * Segmento de voltas previstas pelo modelo (colunar, para manter o JSON pequeno).
 * m: um caractere por volta —
 *   c = modelo de continuidade (ritmo no stint), p = persistência escolhida em 2024,
 *   i = in-lap (ritmo + excesso de entrada previsto), o = out-lap (referência + excesso de saída),
 *   n = volta pós-parada (modelo pós-pit), u = indisponível
 */
export interface Segment {
  start: number; // primeira volta do segmento
  t: (number | null)[]; // tempo de volta previsto (s)
  b: (number | null)[]; // meia-largura da banda diagnóstica (s), quando existe
  h: (number | null)[]; // taxa histórica de degradação (s/volta) do perfil do pacote
  age: number[]; // idade do pneu na volta
  m: string;
}

export interface PitInfo {
  penalty: number | null; // penalidade conjunta prevista da transição (s)
  inExcess: number | null;
  outExcess: number | null;
  totalBand: [number, number] | null; // banda do total na janela do motor (diagnóstica)
  trainingPairs: number | null;
  trainingGps: number | null;
  family: string | null;
}

export interface ObservedLap {
  lap: number;
  t: number | null;
  c: Compound | string | null;
  age: number | null;
  stint: number | null;
  pitIn: boolean;
  pitOut: boolean;
  elig: boolean;
  ts: string | null; // status de pista
}

export interface GpMeta {
  id: string;
  round: number;
  year: number;
  circuit: string;
  name: string;
  winner: { code: string; name: string; team: string; number: string };
  totalLaps: number;
  decisionLap: number;
  decisionReason: string;
  weather: Record<string, number | boolean | null>;
  rainfall: boolean | null;
  fuelGain: number;
  warnings: string[];
  calls?: number;
}

export interface RaceContext {
  run: Pick<RunInfo, "runId" | "trainingYears" | "engineSha">;
  meta: GpMeta;
  observed: ObservedLap[];
  observedStints: { stint: number; compound: string; start: number; end: number }[];
  prefixObservedSeconds: number | null;
  start: { compound: Compound; age: number; stint: number; stintStart: number };
  available: Compound[];
  usedBefore: Compound[];
}

export interface GpData extends RaceContext {
  schema: "pitwall-sim-1";
  run: RunInfo;
  stay: Segment;
  one: Record<string, Record<string, Segment>>; // [pitLap][compound]
  two: Record<string, Record<string, Record<string, Segment>>>; // [`${p1}|${X1}`][p2][X2]
  /** 3 paradas: [`${p1}|${X1}|${p2}|${X2}`][p3][X3]; ausente em exportações antigas. */
  three?: Record<string, Record<string, Record<string, Segment>>>;
  pit: Record<string, PitInfo>; // `${p}|${X}` ou `${p1}|${X1}|${p2}|${X2}`
  grid: { one: number[]; twoP1: number[]; twoP2: Record<string, number[]>; threeP3?: Record<string, number[]>; step3?: number; minStint: number };
}

export interface LiveGpData extends RaceContext {
  schema: "pitwall-live-1";
  limits: {
    firstPitLap: number;
    lastPitLap: number;
    minStint: number;
    maxStops: number;
    maxHorizon: number;
  };
}

export type RaceData = GpData | LiveGpData;

export interface RunInfo {
  runId: string;
  trainingYears: number[];
  generatedAt: string;
  telemetry: boolean;
  engineSha: string;
  notes: string[];
  metrics?: { method: string; n: number; mae_s: number; rmse_s: number }[];
}

export interface GpIndexEntry {
  id: string;
  round: number;
  name: string;
  circuit: string;
  totalLaps: number;
  decisionLap: number | null;
  winner: string;
  available: boolean;
  reason?: string;
}

export interface WeatherForecastEntry {
  circuit: string;
  seasons: number[];
  trackTempC: number | null;
  trackTempMinC: number | null;
  trackTempMaxC: number | null;
  airTempC: number | null;
  airTempMinC: number | null;
  airTempMaxC: number | null;
  humidityPct: number | null;
  windMps: number | null;
  rainProbPct: number;
  wetRaces: number;
  totalRaces: number;
  condition: "dry" | "rain_risk" | "rain_likely";
}

export interface WeatherForecastFile {
  schema: "pitwall-weather-forecast-1";
  trainingYears: number[];
  uses2025Data: boolean;
  method: string;
  gps: Record<string, WeatherForecastEntry>;
}

export interface Stop {
  lap: number; // volta de entrada nos boxes (in-lap)
  compound: Compound;
}

export interface Strategy {
  stops: Stop[];
}

export interface SimLap {
  lap: number;
  t: number | null;
  band: number | null;
  compound: string | null;
  age: number | null;
  stint: number | null;
  kind: "observed" | "continuity" | "persistence" | "in" | "out" | "postpit";
  provenance: Provenance;
  histRate: number | null;
  degradation: number | null; // proxy acumulado no stint (s), corrigido por combustível
  cumulative: number | null; // tempo acumulado desde a largada, quando o histórico é completo
  /** Volta observada limpa (bandeira verde, sem lacuna de composto) — só estas entram na referência de degradação. */
  clean?: boolean;
}

export interface StintSummary {
  stint: number;
  compound: string | null;
  startLap: number;
  endLap: number;
  laps: number;
  avgPace: number | null; // média das voltas limpas previstas (sem in/out)
  degradationEnd: number | null;
  histRateAvg: number | null;
  provenance: Provenance;
}

export interface SimResult {
  strategy: Strategy;
  laps: SimLap[];
  stints: StintSummary[];
  totalSeconds: number | null; // tempo total estimado, se o prefixo observado estiver completo
  predictedSeconds: number; // somente voltas após a decisão
  sequence: Compound[];
  valid: boolean;
  invalidReason?: string | null | undefined;
  stopDetails?: (PitInfo | null)[];
  agesOutsideSupport?: number;
}
