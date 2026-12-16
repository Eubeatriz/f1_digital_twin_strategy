import { useState } from "react";
import { CheckCircle2, AlertTriangle, ChevronDown, PlayCircle } from "lucide-react";
import { Bar, BarChart, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis, CartesianGrid } from "recharts";
import { Button } from "@/components/ui/button";
import { raceDelta, type Ranking } from "@/lib/sim/compose";
import { justification, verdict } from "@/lib/sim/explain";
import { COMPOUND_LABEL, COMPOUND_VAR, fmtLap, fmtRace, sequenceLabel } from "@/lib/sim/format";
import type { RaceData, SimResult, Strategy } from "@/lib/sim/types";
import { DeltaText, Panel, ProvTag, Stat, Tyre } from "./primitives";

export function StintTable({ r }: { r: SimResult }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-[11px] uppercase tracking-wider text-muted-foreground">
            <th className="py-1.5 pr-3 font-medium">Stint</th>
            <th className="py-1.5 pr-3 font-medium">Composto</th>
            <th className="py-1.5 pr-3 font-medium">Voltas</th>
            <th className="py-1.5 pr-3 font-medium">Ritmo médio prev.</th>
            <th className="py-1.5 pr-3 font-medium">Perda de ritmo no fim</th>
            <th className="py-1.5 pr-3 font-medium">Taxa histórica</th>
            <th className="py-1.5 font-medium">Origem</th>
          </tr>
        </thead>
        <tbody className="num">
          {r.stints.map((s) => (
            <tr key={s.stint} className="border-t">
              <td className="py-1.5 pr-3">{s.stint}</td>
              <td className="py-1.5 pr-3">
                <span className="flex items-center gap-2 font-sans">
                  <Tyre compound={s.compound} size="sm" /> {s.compound ? COMPOUND_LABEL[s.compound] ?? s.compound : "—"}
                </span>
              </td>
              <td className="py-1.5 pr-3">
                {s.startLap}–{s.endLap} <span className="text-muted-foreground">({s.laps})</span>
              </td>
              <td className="py-1.5 pr-3">{fmtLap(s.avgPace)}</td>
              <td className="py-1.5 pr-3">{s.degradationEnd != null ? `${s.degradationEnd >= 0 ? "+" : ""}${s.degradationEnd.toFixed(2)} s` : "—"}</td>
              <td className="py-1.5 pr-3">{s.histRateAvg != null ? `${s.histRateAvg >= 0 ? "+" : ""}${s.histRateAvg.toFixed(3)} s/v` : "—"}</td>
              <td className="py-1.5">
                <ProvTag kind={s.provenance} className="text-[9px]" />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Recommendation({ data, ranking, onSimulate, pending }: { data: RaceData; ranking: Ranking; onSimulate: (s: Strategy) => void; pending: boolean }) {
  const [open, setOpen] = useState(false);
  const best = ranking.best;
  if (!best) return <Panel title="Recomendação">Nenhum cenário válido calculado para este GP.</Panel>;
  const live = data.schema === "pitwall-live-1";
  const v = verdict(ranking);
  const lines = justification(data, ranking);
  const alts = ranking.bestBySequence.slice(0, 10);
  const chart = alts.map((r) => ({
    name: `${sequenceLabel(r.sequence)} · ${r.strategy.stops.map((s) => s.lap).join("/")}`,
    delta: +raceDelta(r, best).toFixed(2),
    color: COMPOUND_VAR[r.sequence[r.sequence.length - 1] ?? "HARD"],
    r,
  }));

  return (
    <Panel
      title={live ? "Melhor estratégia entre os planos iniciais" : "Estratégia recomendada pelo modelo"}
      right={
        <div className="flex flex-wrap items-center gap-2">
          <ProvTag kind="model">Previsão encadeada do modelo</ProvTag>
          {v.conclusive ? (
            <span className="inline-flex items-center gap-1 text-xs text-gain"><CheckCircle2 className="size-4" /> vantagem acima da incerteza</span>
          ) : (
            <span className="inline-flex items-center gap-1 text-xs text-warn"><AlertTriangle className="size-4" /> {v.band == null ? "sem banda para o tempo total" : "vantagem dentro da incerteza"}</span>
          )}
        </div>
      }
    >
      <div className={open ? "grid gap-5 xl:grid-cols-[1.1fr_1fr]" : "space-y-4"}>
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-3">
            {best.sequence.map((c, i) => (
              <div key={i} className="flex items-center gap-3">
                <div className="flex items-center gap-2">
                  <Tyre compound={c} size="lg" />
                  <div className="text-xs leading-tight">
                    <div className="font-semibold">{COMPOUND_LABEL[c] ?? c}</div>
                    <div className="num text-muted-foreground">{`${best.stints.find((s) => s.stint === data.start.stint + i)?.laps ?? "—"} voltas`}</div>
                  </div>
                </div>
                {i < best.sequence.length - 1 && (
                  <div className="num rounded-sm border border-foreground/30 px-1.5 py-0.5 text-[11px]">{`BOX V${best.strategy.stops[i]?.lap ?? ""}`}</div>
                )}
              </div>
            ))}
          </div>
          <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
            <Stat label="Paradas" value={best.strategy.stops.length} sub={best.strategy.stops.map((s) => `volta ${s.lap}`).join(" · ")} tone="primary" />
            <Stat label="Composto inicial" value={COMPOUND_LABEL[best.sequence[0] ?? ""] ?? ""} sub={`idade ${data.start.age} v na decisão`} />
            <Stat label={best.totalSeconds == null ? "Tempo após a decisão" : "Tempo total est."} value={fmtRace(best.totalSeconds ?? best.predictedSeconds)} sub={`${fmtRace(best.predictedSeconds)} previstos após V${data.meta.decisionLap}`} />
            <Stat label="Vs. 2ª opção" value={<DeltaText value={v.margin != null ? -v.margin : null} />} sub={v.runnerUp ? sequenceLabel(v.runnerUp.sequence) : "—"} />
          </div>
          <button
            type="button"
            onClick={() => setOpen((o) => !o)}
            aria-expanded={open}
            className="inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-sm hover:bg-accent"
          >
            <ChevronDown className={open ? "size-4 rotate-180 transition-transform" : "size-4 transition-transform"} />
            {open ? "Esconder detalhes" : "Ver detalhes, justificativa e alternativas"}
          </button>
          {open && <StintTable r={best} />}
          {open && <div className="rounded-md border border-l-4 border-l-primary bg-surface p-3 text-sm">
            <div className="panel-title mb-1.5">Justificativa técnica</div>
            <ul className="list-disc space-y-1 pl-4 text-muted-foreground">
              {lines.map((l) => (
                <li key={l}>{l}</li>
              ))}
              <li className={v.conclusive ? "text-gain" : "text-warn"}>{v.text}</li>
            </ul>
          </div>}
        </div>
        {open && <div className="space-y-2">
          <div className="flex items-center justify-between">
            <div className="panel-title">Comparação com alternativas (melhor de cada sequência)</div>
            <ProvTag kind="hypothetical" className="text-[9px]" />
          </div>
          <ResponsiveContainer width="100%" height={Math.max(220, chart.length * 30)}>
            <BarChart data={chart} layout="vertical" margin={{ left: 0, right: 16, top: 4, bottom: 4 }}>
              <CartesianGrid horizontal={false} stroke="var(--color-border)" strokeDasharray="3 4" />
              <XAxis type="number" stroke="var(--color-muted-foreground)" fontSize={11} tickFormatter={(v) => `+${v}`} />
              <YAxis type="category" dataKey="name" width={130} stroke="var(--color-muted-foreground)" fontSize={11} tickLine={false} />
              <Tooltip
                cursor={{ fill: "var(--color-accent)" }}
                content={({ active, payload }) =>
                  active && payload?.[0] ? (
                    <div className="rounded-md border bg-popover px-3 py-2 text-xs">
                      <div className="font-semibold">{payload[0].payload.name}</div>
                      <div className="num">{`+${payload[0].payload.delta.toFixed(2)} s vs. recomendada`}</div>
                      <div className="num text-muted-foreground">{(best.totalSeconds == null ? `Após a decisão · ${fmtRace(payload[0].payload.r.totalSeconds ?? payload[0].payload.r.predictedSeconds)}` : `total ${fmtRace(payload[0].payload.r.totalSeconds ?? payload[0].payload.r.predictedSeconds)}`)}</div>
                    </div>
                  ) : null
                }
              />
              <Bar dataKey="delta" radius={[0, 3, 3, 0]} isAnimationActive={false}>
                {chart.map((c, i) => (
                  <Cell key={i} fill={i === 0 ? "var(--color-primary)" : c.color} fillOpacity={i === 0 ? 1 : 0.7} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <div className="max-h-64 overflow-y-auto rounded-md border">
            <table className="w-full text-xs">
              <thead className="sticky top-0 bg-surface-raised text-left uppercase tracking-wider text-muted-foreground">
                <tr>
                  <th className="px-2 py-1.5 font-medium">#</th>
                  <th className="px-2 py-1.5 font-medium">Sequência</th>
                  <th className="px-2 py-1.5 font-medium">Paradas</th>
                  <th className="px-2 py-1.5 font-medium">{best.totalSeconds == null ? "Tempo após a decisão" : "Total"}</th>
                  <th className="px-2 py-1.5 font-medium">Δ</th>
                  <th />
                </tr>
              </thead>
              <tbody className="num">
                {alts.map((r, i) => (
                  <tr key={i} className="border-t">
                    <td className="px-2 py-1">{i + 1}</td>
                    <td className="px-2 py-1">
                      <span className="flex gap-0.5">{r.sequence.map((c, j) => <Tyre key={j} compound={c} size="sm" />)}</span>
                    </td>
                    <td className="px-2 py-1">{r.strategy.stops.map((s) => `V${s.lap}`).join(" · ")}</td>
                    <td className="px-2 py-1">{fmtRace(r.totalSeconds ?? r.predictedSeconds)}</td>
                    <td className="px-2 py-1">{i === 0 ? "—" : <DeltaText value={raceDelta(r, best)} />}</td>
                    <td className="px-1 py-1 text-right">
                      <Button size="sm" variant="ghost" className="h-6 px-1.5" disabled={pending} onClick={() => onSimulate(r.strategy)} title="Simular este cenário">
                        <PlayCircle />
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>}
      </div>
    </Panel>
  );
}
