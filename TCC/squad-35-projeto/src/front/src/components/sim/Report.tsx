import { Flag } from "lucide-react";
import { Button } from "@/components/ui/button";
import { raceDelta, sameStrategy, type Ranking } from "@/lib/sim/compose";
import { justification, prosCons, verdict } from "@/lib/sim/explain";
import { fmtRace, sequenceLabel } from "@/lib/sim/format";
import type { RaceData, SimResult } from "@/lib/sim/types";
import { DeltaText, Panel, ProvTag, Tyre } from "./primitives";

function Row({ label, kind, r, best, b1, b2 }: { label: string; kind: "model" | "hypothetical"; r: SimResult; best: SimResult; b1?: SimResult | undefined; b2?: SimResult | undefined }) {
  return (
    <tr className="border-t align-top">
      <td className="py-2 pr-3">
        <div className="font-semibold">{label}</div>
        <ProvTag kind={kind} className="mt-1 text-[9px]" />
      </td>
      <td className="num py-2 pr-3">{r.strategy.stops.length}</td>
      <td className="py-2 pr-3">
        <span className="flex gap-0.5">{r.sequence.map((c, i) => <Tyre key={i} compound={c} size="sm" />)}</span>
      </td>
      <td className="num py-2 pr-3">{r.strategy.stops.map((s) => `V${s.lap}`).join(" · ") || "—"}</td>
      <td className="num py-2 pr-3">{fmtRace(r.totalSeconds ?? r.predictedSeconds)}</td>
      <td className="py-2 pr-3"><DeltaText value={raceDelta(r, best)} /></td>
      <td className="py-2 pr-3">{b1 ? <DeltaText value={raceDelta(r, b1)} /> : "—"}</td>
      <td className="py-2">{b2 ? <DeltaText value={raceDelta(r, b2)} /> : "—"}</td>
    </tr>
  );
}

export function Report({ data, ranking, sim, finished, onFinish }: { data: RaceData; ranking: Ranking; sim: SimResult; finished: boolean; onFinish: () => void }) {
  const best = ranking.best;
  if (!best) return null;
  if (!finished)
    return (
      <Panel title="Painel de decisão estratégica">
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-dashed p-6">
          <p className="text-sm text-muted-foreground">O relatório final aparece quando a simulação chega à bandeirada.</p>
          <Button variant="race" onClick={onFinish}>
            <Flag /> Ir para a bandeirada
          </Button>
        </div>
      </Panel>
    );
  const b1 = ranking.bestByStops[1];
  const b2 = ranking.bestByStops[2];
  const same = sameStrategy(sim.strategy, best.strategy);
  const pcSim = prosCons(sim, same ? (ranking.results.find((r) => r !== best && sequenceLabel(r.sequence) !== sequenceLabel(best.sequence)) ?? best) : best);
  const v = verdict(ranking);
  const realTotal = data.observed.length === data.meta.totalLaps && data.observed.every((o) => o.t != null)
    ? data.observed.reduce((a, o) => a + o.t!, 0)
    : null;

  return (
    <Panel title="Painel de decisão estratégica" right={<span className="text-xs text-muted-foreground">{`bandeirada · volta ${data.meta.totalLaps}`}</span>}>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left text-[11px] uppercase tracking-wider text-muted-foreground">
              <th className="py-1.5 pr-3 font-medium">Estratégia</th>
              <th className="py-1.5 pr-3 font-medium">Paradas</th>
              <th className="py-1.5 pr-3 font-medium">Compostos</th>
              <th className="py-1.5 pr-3 font-medium">Voltas de box</th>
              <th className="py-1.5 pr-3 font-medium">{best.totalSeconds == null ? "Tempo após a decisão" : "Tempo total est."}</th>
              <th className="py-1.5 pr-3 font-medium">Δ recomendada</th>
              <th className="py-1.5 pr-3 font-medium">Δ melhor 1 parada</th>
              <th className="py-1.5 font-medium">Δ melhor 2 paradas</th>
            </tr>
          </thead>
          <tbody>
            <Row label="Originalmente recomendada" kind="model" r={best} best={best} b1={b1} b2={b2} />
            {!same && <Row label="Efetivamente simulada" kind="hypothetical" r={sim} best={best} b1={b1} b2={b2} />}
            {b1 && b1 !== best && <Row label="Melhor com 1 parada" kind="hypothetical" r={b1} best={best} b1={b1} b2={b2} />}
            {b2 && b2 !== best && <Row label="Melhor com 2 paradas" kind="hypothetical" r={b2} best={best} b1={b1} b2={b2} />}
          </tbody>
        </table>
      </div>
      {realTotal != null && (
        <div className="mt-3 flex flex-wrap items-center gap-2 rounded-md border border-src-observed/40 bg-src-observed/5 p-3 text-sm">
          <ProvTag kind="observed" />
          <span>
            {`Corrida real de ${data.meta.winner.code}:`} <span className="num font-semibold">{fmtRace(realTotal)}</span>{" "}
            {`com ${data.observedStints.length - 1} parada(s) (${data.observedStints.map((s) => s.compound[0]).join(" → ")}). Inclui Safety Car, tráfego e eventos que o modelo não simula — não é um teste do cenário recomendado.`}
          </span>
        </div>
      )}
      <div className="mt-4 grid gap-3 md:grid-cols-3">
        <div className="rounded-md border border-gain/40 bg-gain/5 p-3 text-sm">
          <div className="panel-title mb-1 text-gain">Vantagens da simulada</div>
          {pcSim.pros.length ? <ul className="list-disc space-y-1 pl-4">{pcSim.pros.map((p) => <li key={p}>{p}</li>)}</ul> : <div className="text-muted-foreground">—</div>}
        </div>
        <div className="rounded-md border border-loss/40 bg-loss/5 p-3 text-sm">
          <div className="panel-title mb-1 text-loss">Desvantagens da simulada</div>
          {pcSim.cons.length ? <ul className="list-disc space-y-1 pl-4">{pcSim.cons.map((p) => <li key={p}>{p}</li>)}</ul> : <div className="text-muted-foreground">—</div>}
        </div>
        <div className="rounded-md border border-l-4 border-l-primary bg-surface p-3 text-sm">
          <div className="panel-title mb-1">Justificativa do modelo</div>
          <ul className="list-disc space-y-1 pl-4 text-muted-foreground">
            {justification(data, ranking).slice(1, 3).map((l) => <li key={l}>{l}</li>)}
            <li className={v.conclusive ? "text-gain" : "text-warn"}>{v.text}</li>
          </ul>
        </div>
      </div>
    </Panel>
  );
}
