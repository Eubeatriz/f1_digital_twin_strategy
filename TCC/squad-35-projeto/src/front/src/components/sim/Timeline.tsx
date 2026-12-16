import { cn } from "@/lib/utils";
import { COMPOUND_BG, COMPOUND_LABEL } from "@/lib/sim/format";
import type { RaceData, SimResult } from "@/lib/sim/types";
import { ProvTag } from "./primitives";

interface Row {
  label: string;
  kind: "observed" | "model" | "hypothetical";
  stints: { compound: string | null; start: number; end: number }[];
  pits: number[];
}

function rowFromSim(label: string, r: SimResult, kind: Row["kind"]): Row {
  return {
    label,
    kind,
    stints: r.stints.map((s) => ({ compound: s.compound, start: s.startLap, end: s.endLap })),
    pits: r.strategy.stops.map((s) => s.lap),
  };
}

export function Timeline({
  data,
  sim,
  recommended,
  currentLap,
  onSelectLap,
}: {
  data: RaceData;
  sim: SimResult;
  recommended: SimResult | null;
  currentLap: number;
  onSelectLap: (lap: number) => void;
}) {
  const N = data.meta.totalLaps;
  const D = data.meta.decisionLap;
  const same = recommended && recommended.strategy.stops.map((s) => `${s.lap}${s.compound}`).join() === sim.strategy.stops.map((s) => `${s.lap}${s.compound}`).join();
  const rows: Row[] = [rowFromSim(same ? "Simulada = recomendada" : "Simulada", sim, same ? "model" : "hypothetical")];
  if (recommended && !same) rows.push(rowFromSim("Recomendada", recommended, "model"));
  rows.push({
    label: `Real · ${data.meta.winner.code}`,
    kind: "observed",
    stints: data.observedStints.map((s) => ({ compound: s.compound, start: s.start, end: s.end })),
    pits: data.observedStints.slice(1).map((s) => s.start - 1),
  });
  const pct = (lap: number) => ((lap - 1) / N) * 100;

  return (
    <div className="space-y-2">
      <div className="relative ml-28 h-5 text-[10px] text-muted-foreground md:ml-36">
        {Array.from({ length: Math.floor(N / 5) + 1 }, (_, i) => i * 5)
          .filter((l) => l >= 1 || l === 0)
          .map((l) => (
            <span key={l} className="num absolute -translate-x-1/2" style={{ left: `${pct(Math.max(1, l))}%` }}>
              {Math.max(1, l)}
            </span>
          ))}
      </div>
      {rows.map((row) => (
        <div key={row.label} className="flex items-center gap-2">
          <div className="w-26 shrink-0 md:w-34">
            <div className="truncate text-xs font-semibold">{row.label}</div>
            <ProvTag kind={row.kind} className="mt-0.5 px-1 py-0 text-[9px]" />
          </div>
          <div className="relative h-9 flex-1 overflow-hidden rounded-sm bg-surface">
            {row.stints.map((s, i) => (
              <div
                key={i}
                title={`${s.compound ? COMPOUND_LABEL[s.compound] ?? s.compound : "sem registro"}: voltas ${s.start}–${s.end}`}
                className={cn(
                  "absolute inset-y-1 rounded-[3px] border border-tyre-ink/40",
                  COMPOUND_BG[s.compound ?? ""] ?? "bg-muted",
                  row.kind === "hypothetical" && "stripe-hypo",
                  row.kind === "observed" && "opacity-75",
                )}
                style={{ left: `${pct(s.start)}%`, width: `${((s.end - s.start + 1) / N) * 100}%` }}
              >
                <span className="num absolute left-1.5 top-1/2 -translate-y-1/2 text-[10px] font-bold text-tyre-ink">
                  {s.compound && s.end - s.start + 1 >= 4 ? `${COMPOUND_LABEL[s.compound] ?? s.compound} · ${s.end - s.start + 1}v` : ""}
                </span>
              </div>
            ))}
            {row.pits.map((p) => (
              <div key={p} className="absolute inset-y-0 w-0.5 bg-foreground" style={{ left: `${pct(p + 1)}%` }} title={`Parada na volta ${p}`} />
            ))}
            {/* clique em qualquer volta */}
            <div className="absolute inset-0 flex">
              {Array.from({ length: N }, (_, i) => (
                <button
                  key={i}
                  type="button"
                  aria-label={`Detalhes da volta ${i + 1}`}
                  className="h-full flex-1 hover:bg-foreground/15"
                  onClick={() => onSelectLap(i + 1)}
                />
              ))}
            </div>
          </div>
        </div>
      ))}
      {/* trilha de progresso com decisão e cursor */}
      <div className="relative ml-28 h-6 md:ml-36">
        <div className="absolute inset-x-0 top-2.5 h-1 rounded-full bg-surface-raised" />
        <div className="absolute top-2.5 h-1 rounded-full bg-src-observed" style={{ width: `${pct(D + 1)}%` }} />
        <div className="absolute top-2.5 h-1 rounded-full bg-primary" style={{ left: `${pct(D + 1)}%`, width: `${Math.max(0, pct(currentLap + 1) - pct(D + 1))}%` }} />
        <div className="absolute -top-0.5 h-6 w-px border-l border-dashed border-src-observed" style={{ left: `${pct(D + 1)}%` }} />
        <span className="absolute top-4 -translate-x-1/2 whitespace-nowrap text-[10px] text-src-observed" style={{ left: `${pct(D + 1)}%` }}>
          {`decisão · volta ${D}`}
        </span>
        <div
          className="absolute top-1 size-4 -translate-x-1/2 rounded-full border-2 border-background bg-primary animate-pulse-ring transition-[left] duration-300"
          style={{ left: `${pct(Math.min(currentLap, N) + 0.5)}%` }}
        />
      </div>
    </div>
  );
}
