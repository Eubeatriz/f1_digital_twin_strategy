import { COMPOUND_LABEL, fmtDelta, sequenceLabel } from "./format";
import type { Comparison } from "./compose";
import { compare, raceDelta } from "./compose";
import type { Ranking } from "./compose";
import type { RaceData, SimResult } from "./types";

export function pitPenalties(r: SimResult): number[] {
  return (r.stopDetails ?? []).flatMap((stop) => stop?.penalty == null ? [] : [stop.penalty]);
}

/** Meia-largura da banda diagnóstica do total na janela do motor para a 1ª parada (quando calibrada). */
export function transitionBandHalf(r: SimResult): number | null {
  const band = r.stopDetails?.[0]?.totalBand;
  return band ? (band[1] - band[0]) / 2 : null;
}

export interface Verdict {
  conclusive: boolean;
  margin: number | null; // vantagem sobre a melhor alternativa com sequência/paradas diferentes
  runnerUp: SimResult | null;
  band: number | null;
  text: string;
}

export function verdict(ranking: Ranking): Verdict {
  const best = ranking.best;
  if (!best) return { conclusive: false, margin: null, runnerUp: null, band: null, text: "Nenhum cenário válido foi calculado." };
  const key = (r: SimResult) => `${r.strategy.stops.length}:${r.sequence.join(">")}`;
  const runnerUp = ranking.results.find((r) => key(r) !== key(best)) ?? null;
  const margin = runnerUp ? raceDelta(runnerUp, best) : null;
  const band = transitionBandHalf(best);
  const conclusive = margin != null && band != null && margin > band;
  let text: string;
  if (margin == null) text = "Só um tipo de estratégia válida foi calculado; não há alternativa para comparar.";
  else if (band == null)
    text = `Vantagem estimada de ${margin.toFixed(1)} s sobre a melhor alternativa diferente. Não há banda calibrada para este contexto, então a diferença não pode ser qualificada como significativa.`;
  else if (conclusive)
    text = `Vantagem estimada de ${margin.toFixed(1)} s, maior que a banda diagnóstica da transição (±${band.toFixed(1)} s).`;
  else
    text = `Vantagem estimada de ${margin.toFixed(1)} s, menor que a banda diagnóstica da transição (±${band.toFixed(1)} s): pela incerteza do modelo, as duas opções são praticamente equivalentes.`;
  return { conclusive, margin, runnerUp, band, text };
}

export function prosCons(base: SimResult, other: SimResult): { pros: string[]; cons: string[]; cmp: Comparison } {
  const cmp = compare(other, base); // positivo => base mais lenta que other
  const pros: string[] = [];
  const cons: string[] = [];
  const penB = pitPenalties(base).reduce((a, b) => a + b, 0);
  const penO = pitPenalties(other).reduce((a, b) => a + b, 0);
  const tot = () => `Tempo total ${fmtDelta(cmp.deltaTotal)} em relação a ${sequenceLabel(other.sequence)}.`;
  if (cmp.deltaTotal < -0.05) pros.push(tot());
  if (cmp.deltaTotal > 0.05) cons.push(tot());
  if (base.strategy.stops.length < other.strategy.stops.length)
    pros.push(`Uma parada a menos: economiza ~${(penO - penB).toFixed(1)} s de transição prevista e reduz exposição a erros nos boxes.`);
  if (base.strategy.stops.length > other.strategy.stops.length)
    cons.push(`Uma parada a mais: ~${(penB - penO).toFixed(1)} s de transição prevista adicional.`);
  if (cmp.deltaAvgPace != null && cmp.deltaAvgPace < -0.03) pros.push(`Ritmo médio previsto ${Math.abs(cmp.deltaAvgPace).toFixed(2)} s/volta mais rápido.`);
  if (cmp.deltaAvgPace != null && cmp.deltaAvgPace > 0.03) cons.push(`Ritmo médio previsto ${cmp.deltaAvgPace.toFixed(2)} s/volta mais lento.`);
  if (cmp.deltaDegradation != null && cmp.deltaDegradation < -0.1) pros.push(`Pico de perda de ritmo no stint ${Math.abs(cmp.deltaDegradation).toFixed(2)} s menor.`);
  if (cmp.deltaDegradation != null && cmp.deltaDegradation > 0.1) cons.push(`Pico de perda de ritmo no stint ${cmp.deltaDegradation.toFixed(2)} s maior.`);
  const longest = Math.max(...base.stints.map((s) => s.laps));
  const longestO = Math.max(...other.stints.map((s) => s.laps));
  if (longest > longestO + 5) cons.push(`Stint mais longo (${longest} voltas): maior parte prevista fora das idades mais frequentes no treino.`);
  return { pros, cons, cmp };
}

export function justification(data: RaceData, ranking: Ranking): string[] {
  const best = ranking.best;
  if (!best) return [];
  const one = ranking.results.filter((r) => r.strategy.stops.length === 1).length;
  const two = ranking.results.filter((r) => r.strategy.stops.length === 2).length;
  const live = data.schema === "pitwall-live-1";
  const lines = [
    live
      ? `A API simulou ${ranking.evaluated} planos iniciais a partir da volta ${data.meta.decisionLap}. O editor permite comparar outras voltas e compostos.`
      : `Foram compostos ${ranking.evaluated} cenários de corrida completa a partir da volta ${data.meta.decisionLap} (${one} de uma parada e ${two} de duas paradas válidos; ${ranking.invalid.length} descartados pelo regulamento ou por falta de previsão).`,
  ];
  const sequence = best.sequence.map((compound) => COMPOUND_LABEL[compound] ?? compound).join(" → ");
  const stops = best.strategy.stops;
  if (stops.length === 0) {
    lines.push(`Manter o composto ${sequence} teve o menor tempo estimado.`);
  } else {
    const timing = stops.length === 1 ? "com parada na volta" : "com paradas nas voltas";
    const laps = stops.map((stop) => stop.lap).join(" e ");
    lines.push(`A sequência ${sequence} ${timing} ${laps} teve o menor tempo total estimado entre eles.`);
  }
  const b1 = ranking.bestByStops[1];
  const b2 = ranking.bestByStops[2];
  if (b1 && b2) {
    const other = best.strategy.stops.length === 1 ? b2 : b1;
    const count = other.strategy.stops.length;
    const word = count > 1 ? "paradas" : "parada";
    const laps = other.strategy.stops.map((stop) => stop.lap).join(", ");
    const delta = fmtDelta(raceDelta(other, best));
    lines.push(
      `Melhor alternativa com ${count} ${word}: ${sequenceLabel(other.sequence)} (voltas ${laps}), ${delta}.`,
    );
  }
  const pens = pitPenalties(best);
  if (pens.length) lines.push(`Custo de transição previsto pelo modelo conjunto de pit: ${pens.map((p) => `${p.toFixed(1)} s`).join(" + ")}.`);
  lines.push(live ? "A classificação usa a soma das voltas previstas após a decisão, incluindo entrada, saída e ritmo pós-parada." : "Critério: menor soma dos tempos de volta previstos (ritmo no stint + in/out-lap + pós-parada). Não há otimização global no modelo; a busca percorre a grade de cenários exportada.");
  return lines;
}
