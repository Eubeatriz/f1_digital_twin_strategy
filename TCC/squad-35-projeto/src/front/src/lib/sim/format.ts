import type { Compound } from "./types";

export function fmtLap(sec: number | null | undefined): string {
  if (sec == null || !Number.isFinite(sec)) return "—";
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return m > 0 ? `${m}:${s.toFixed(3).padStart(6, "0")}` : s.toFixed(3);
}

export function fmtRace(sec: number | null | undefined): string {
  if (sec == null || !Number.isFinite(sec)) return "—";
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  const ss = s.toFixed(1).padStart(4, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

export function fmtDelta(sec: number | null | undefined, digits = 1): string {
  if (sec == null || !Number.isFinite(sec)) return "—";
  if (Math.abs(sec) < 0.05 && digits <= 1) return "±0.0 s";
  return `${sec > 0 ? "+" : "−"}${Math.abs(sec).toFixed(digits)} s`;
}

export const COMPOUND_LABEL: Record<string, string> = {
  SOFT: "Macio",
  MEDIUM: "Médio",
  HARD: "Duro",
  INTERMEDIATE: "Intermediário",
  WET: "Chuva",
};

export const COMPOUND_SHORT: Record<string, string> = {
  SOFT: "S",
  MEDIUM: "M",
  HARD: "H",
  INTERMEDIATE: "I",
  WET: "W",
};

/** Classes utilitárias ligadas aos tokens de composto do design system. */
export const COMPOUND_BG: Record<string, string> = {
  SOFT: "bg-tyre-soft",
  MEDIUM: "bg-tyre-medium",
  HARD: "bg-tyre-hard",
  INTERMEDIATE: "bg-tyre-inter",
  WET: "bg-tyre-wet",
};

export const COMPOUND_TEXT: Record<string, string> = {
  SOFT: "text-tyre-soft",
  MEDIUM: "text-tyre-medium",
  HARD: "text-tyre-hard",
  INTERMEDIATE: "text-tyre-inter",
  WET: "text-tyre-wet",
};

export const COMPOUND_VAR: Record<string, string> = {
  SOFT: "var(--tyre-soft)",
  MEDIUM: "var(--tyre-medium)",
  HARD: "var(--tyre-hard)",
  INTERMEDIATE: "var(--tyre-inter)",
  WET: "var(--tyre-wet)",
};

export function sequenceLabel(seq: Compound[] | string[]): string {
  return seq.map((c) => COMPOUND_SHORT[c] ?? c).join(" → ");
}

export const KIND_LABEL: Record<string, string> = {
  observed: "Volta observada",
  continuity: "Modelo de continuidade",
  persistence: "Persistência (escolhida em 2024)",
  in: "In-lap (entrada nos boxes)",
  out: "Out-lap (saída dos boxes)",
  postpit: "Modelo pós-parada",
};
