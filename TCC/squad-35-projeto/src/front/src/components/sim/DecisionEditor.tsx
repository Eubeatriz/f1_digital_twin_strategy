import { ChevronLeft, ChevronRight, Minus, Plus, Sparkles } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { allowedLaps, compare, MAX_STOPS, sameStrategy, snapStrategy, stopNode, usesWet, type Ranking } from "@/lib/sim/compose";
import { prosCons } from "@/lib/sim/explain";
import { COMPOUND_LABEL, sequenceLabel } from "@/lib/sim/format";
import type { Compound, RaceData, SimResult, Stop, Strategy } from "@/lib/sim/types";
import { DeltaText, Panel, ProvTag, Stat, Tyre } from "./primitives";

export function observedStrategy(data: RaceData): { strategy: Strategy; exact: boolean } | null {
  const D = data.meta.decisionLap;
  const after = data.observedStints.filter((s) => s.start > D);
  if (!after.length || after.length > MAX_STOPS) return null;
  if (after.some((s) => !data.available.includes(s.compound as Compound))) return null;
  const raw: Strategy = { stops: after.map((s) => ({ lap: s.start - 1, compound: s.compound as Compound })) };
  const snapped = snapStrategy(data, raw);
  if (snapped.stops.length !== raw.stops.length) return null;
  const exact = snapped.stops.every((s, i) => s.lap === raw.stops[i]?.lap);
  return { strategy: snapped, exact };
}

function StopEditor({
  data,
  stops,
  index,
  onChange,
}: {
  data: RaceData;
  stops: Stop[];
  index: number;
  onChange: (stops: Stop[]) => void;
}) {
  const stop = stops[index]!;
  const laps = allowedLaps(data, stops, index).filter(
    (l) => data.schema === "pitwall-live-1" || !!stopNode(data, stops, index)?.[String(l)]?.[stop.compound],
  );
  const pos = laps.indexOf(stop.lap);
  const set = (patch: Partial<Stop>) => {
    const next = stops.map((s, i) => (i === index ? { ...s, ...patch } : s));
    onChange(snapStrategy(data, { stops: next }).stops);
  };
  return (
    <div className="space-y-3 rounded-md border bg-surface p-3">
      <div className="flex items-center justify-between">
        <div className="panel-title">{`${index + 1}ª parada`}</div>
        <div className="num text-sm">
          entrada na volta <span className="text-lg font-bold text-foreground">{stop.lap}</span>
        </div>
      </div>
      <div className="flex items-center gap-2">
        <Button variant="chip" size="sm" disabled={pos <= 0} onClick={() => set({ lap: laps[pos - 1]! })}>
          <ChevronLeft /> Antecipar
        </Button>
        <Slider
          className="flex-1"
          min={0}
          max={Math.max(0, laps.length - 1)}
          step={1}
          value={[Math.max(0, pos)]}
          onValueChange={([i]) => laps[i ?? 0] != null && set({ lap: laps[i ?? 0]! })}
          aria-label={`Volta da ${index + 1}ª parada`}
        />
        <Button variant="chip" size="sm" disabled={pos < 0 || pos >= laps.length - 1} onClick={() => set({ lap: laps[pos + 1]! })}>
          Adiar <ChevronRight />
        </Button>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs text-muted-foreground">Composto montado:</span>
        {data.available.map((c) => (
          <Button
            key={c}
            type="button"
            variant="chip"
            size="sm"
            data-active={c === stop.compound}
            aria-pressed={c === stop.compound}
            aria-label={COMPOUND_LABEL[c] ?? c}
            onClick={() => set({ compound: c })}
          >
            <Tyre compound={c} size="sm" /> {COMPOUND_LABEL[c] ?? c}
          </Button>
        ))}
      </div>
      {laps.length > 0 && (
        <div className="num text-[11px] text-muted-foreground">
          {data.schema === "pitwall-live-1" ? "Voltas disponíveis para esta parada" : "Voltas calculadas pelo modelo para esta parada"}
          {`: ${laps[0]!}–${laps[laps.length - 1]!}`}
          {laps.length > 1 && laps[1]! - laps[0]! > 1 ? ` (a cada ${laps[1]! - laps[0]!} voltas)` : ""}
        </div>
      )}
    </div>
  );
}

export function DecisionEditor({
  data,
  ranking,
  recommended,
  current,
  draft,
  onChange,
  onRun,
  pending,
}: {
  data: RaceData;
  ranking: Ranking;
  recommended: SimResult;
  current: SimResult;
  draft: Strategy;
  onChange: (s: Strategy) => void;
  onRun: () => void;
  pending: boolean;
}) {
  const live = data.schema === "pitwall-live-1";
  const stops = draft.stops;
  const setCount = (n: number) => {
    if (n === stops.length) return;
    const N = data.meta.totalLaps;
    const next = stops.slice(0, n).map((stop) => ({ ...stop }));
    while (next.length < n) {
      const prevLap = next[next.length - 1]?.lap ?? data.meta.decisionLap;
      const prevC = next[next.length - 1]?.compound ?? data.start.compound;
      next.push({ lap: Math.round((prevLap + N) / 2), compound: prevC === "HARD" ? "MEDIUM" : "HARD" });
    }
    // Espalha as paradas pela corrida antes de ajustar à grade calculada.
    if (n > stops.length) {
      const D = data.meta.decisionLap;
      next.forEach((s, i) => (s.lap = Math.round(D + ((N - D) * (i + 1)) / (n + 1))));
    }
    const snapped = snapStrategy(data, { stops: next });
    if (snapped.stops.length === n) onChange(snapped);
    else if (ranking.bestByStops[n]) onChange(ranking.bestByStops[n]!.strategy);
  };
  const maxStops = live ? data.limits.maxStops : Object.keys(data.three ?? {}).length > 0 ? 3 : 2;
  const counts = Array.from({ length: maxStops + 1 }, (_, i) => i);
  const obs = observedStrategy(data);
  const cmp = compare(recommended, current);
  const pc = prosCons(current, recommended);
  const isRec = sameStrategy(current.strategy, recommended.strategy);

  return (
    <Panel
      title="Simular decisões alternativas"
      right={<ProvTag kind={isRec ? "model" : "hypothetical"}>{isRec ? "Igual à recomendação" : "Cenário hipotético do usuário"}</ProvTag>}
    >
      <div className="grid gap-5 xl:grid-cols-[1fr_1fr]">
        <div className="space-y-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="panel-title mr-1">Paradas</span>
            {counts.map((n) => (
              <Button key={n} variant="chip" size="sm" data-active={stops.length === n} aria-pressed={stops.length === n} onClick={() => setCount(n)}>
                {n <= 1 ? <Minus /> : <Plus />} {n === 0 ? "Sem parada" : (n > 1 ? `${n} paradas` : `${n} parada`)}
              </Button>
            ))}
            <span className="mx-1 h-5 w-px bg-border" />
            <Button variant="chip" size="sm" onClick={() => onChange(recommended.strategy)}>
              <Sparkles /> Recomendada
            </Button>
            {ranking.bestByStops[1] && (
              <Button variant="chip" size="sm" onClick={() => onChange(ranking.bestByStops[1]!.strategy)}>
                Melhor 1 parada
              </Button>
            )}
            {ranking.bestByStops[2] && (
              <Button variant="chip" size="sm" onClick={() => onChange(ranking.bestByStops[2]!.strategy)}>
                Melhor 2 paradas
              </Button>
            )}
            {ranking.bestByStops[3] && (
              <Button variant="chip" size="sm" onClick={() => onChange(ranking.bestByStops[3]!.strategy)}>
                Melhor 3 paradas
              </Button>
            )}
            {obs && (
              <Button variant="chip" size="sm" onClick={() => onChange(obs.strategy)} title={obs.exact ? "Paradas reais do vencedor" : "Paradas reais ajustadas à grade calculada mais próxima"}>
                Plano real do vencedor{obs.exact ? "" : " (≈)"}
              </Button>
            )}
          </div>
          {stops.map((_, i) => (
            <StopEditor key={i} data={data} stops={stops} index={i} onChange={(s) => onChange({ stops: s })} />
          ))}
          {usesWet(draft) && data.meta.rainfall !== true && (
            <div className="rounded-md border border-warn/50 bg-warn/10 p-2 text-sm">
              Pneu de chuva em corrida seca: o modelo calcula o tempo, mas teve poucas voltas com chuva no treino. Trate como cenário exploratório; a recomendação automática não usa Inter/Wet em pista seca.
            </div>
          )}
          {!current.valid && current.invalidReason && <div className="rounded-md border border-loss/50 bg-loss/10 p-2 text-sm text-loss">{current.invalidReason}</div>}
          {live && (
            <div className="flex flex-wrap items-center gap-3">
              <Button type="button" variant="race" onClick={onRun} disabled={pending}>
                {pending ? "Calculando simulação…" : "Executar simulação"}
              </Button>
              {!sameStrategy(draft, current.strategy) && (
                <span className="text-xs text-muted-foreground">Alterações aguardando simulação.</span>
              )}
            </div>
          )}
        </div>

        <div className="space-y-3">
          <div className="panel-title">Impacto em relação à recomendação</div>
          <div className="grid grid-cols-2 gap-2">
            <Stat label="Δ tempo total" value={<DeltaText value={cmp.deltaTotal} />} sub={isRec ? "mesmo cenário" : "simulada − recomendada"} />
            <Stat label="Δ ritmo médio" value={<DeltaText value={cmp.deltaAvgPace} digits={3} />} sub="por volta, sem in/out-lap" />
            <Stat label="Δ pico de degradação" value={<DeltaText value={cmp.deltaDegradation} digits={2} />} sub="perda de ritmo no fim do stint" />
            <Stat
              label="Sequência"
              value={<span className="text-base">{sequenceLabel(current.sequence)}</span>}
              sub={cmp.sequenceChanged ? `antes: ${sequenceLabel(recommended.sequence)}` : "sem mudança"}
              tone={cmp.sequenceChanged ? "warn" : undefined}
            />
          </div>
          {!isRec && (
            <div className="grid gap-2 sm:grid-cols-2">
              <div className="rounded-md border border-gain/40 bg-gain/5 p-3 text-sm">
                <div className="panel-title mb-1 text-gain">A favor da simulada</div>
                {pc.pros.length ? <ul className="list-disc space-y-1 pl-4">{pc.pros.map((p) => <li key={p}>{p}</li>)}</ul> : <div className="text-muted-foreground">Nenhuma vantagem estimada.</div>}
              </div>
              <div className="rounded-md border border-loss/40 bg-loss/5 p-3 text-sm">
                <div className="panel-title mb-1 text-loss">Contra a simulada</div>
                {pc.cons.length ? <ul className="list-disc space-y-1 pl-4">{pc.cons.map((p) => <li key={p}>{p}</li>)}</ul> : <div className="text-muted-foreground">Nenhuma desvantagem estimada.</div>}
              </div>
            </div>
          )}
          <p className="text-xs text-muted-foreground">
            {live ? "O resultado aplicado usa o clima observado na decisão durante toda a projeção." : "Cada alteração recompõe a corrida com segmentos já calculados pelo pacote treinado até 2024. Não há interpolação: só aparecem voltas e compostos que o modelo efetivamente avaliou."}
          </p>
        </div>
      </div>
    </Panel>
  );
}
