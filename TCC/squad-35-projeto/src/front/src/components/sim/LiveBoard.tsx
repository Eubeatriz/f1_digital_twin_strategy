import { cn } from "@/lib/utils";
import { COMPOUND_LABEL, KIND_LABEL, fmtDelta, fmtLap, fmtRace } from "@/lib/sim/format";
import type { RaceData, SimLap, SimResult } from "@/lib/sim/types";
import { ProvTag, Stat, Tyre } from "./primitives";

export function strategyState(sim: SimResult, lap: SimLap | undefined, N: number) {
  if (!lap) return { label: "Pré-largada", tone: "muted" as const };
  if (lap.lap >= N) return { label: "Bandeirada", tone: "primary" as const };
  if (lap.kind === "observed") return { label: "Histórico até a decisão", tone: "observed" as const };
  if (lap.kind === "in") return { label: "Entrando nos boxes", tone: "warn" as const };
  if (lap.kind === "out") return { label: "Saindo dos boxes", tone: "warn" as const };
  const next = sim.strategy.stops.find((s) => s.lap > lap.lap);
  if (next && next.lap - lap.lap <= 3) return { label: "Janela de parada", tone: "warn" as const };
  return { label: next ? "Em stint · plano mantido" : "Stint final", tone: "gain" as const };
}

export function PitProximity({ sim, lap, N }: { sim: SimResult; lap: SimLap | undefined; N: number }) {
  const current = lap?.lap ?? 0;
  const next = sim.strategy.stops.find((s) => s.lap >= current && !(lap?.kind === "in" && s.lap === current));
  const stint = sim.stints.find((s) => current >= s.startLap && current <= s.endLap);
  const start = stint?.startLap ?? 1;
  const end = next ? next.lap : N;
  const frac = Math.min(1, Math.max(0, (current - start + 1) / Math.max(1, end - start + 1)));
  const left = next ? next.lap - current : N - current;
  const R = 46;
  const C = 2 * Math.PI * R;
  const color = !next ? "var(--color-muted-foreground)" : left <= 1 ? "var(--color-loss)" : left <= 3 ? "var(--color-warn)" : "var(--color-gain)";
  return (
    <div className="flex items-center gap-4 rounded-md border bg-surface p-3">
      <svg viewBox="0 0 110 110" className="size-24 shrink-0 -rotate-90" aria-hidden>
        <circle cx="55" cy="55" r={R} fill="none" stroke="var(--color-surface-raised)" strokeWidth="10" />
        <circle
          cx="55"
          cy="55"
          r={R}
          fill="none"
          stroke={color}
          strokeWidth="10"
          strokeLinecap="round"
          strokeDasharray={C}
          strokeDashoffset={C * (1 - frac)}
          className="transition-[stroke-dashoffset] duration-300"
        />
      </svg>
      <div className="min-w-0">
        <div className="panel-title">Proximidade da parada</div>
        {next ? (
          <>
            <div className="num text-3xl font-bold" style={{ color }}>
              {left <= 0 ? "BOX" : `${left}`}
              {left > 0 && <span className="ml-1 text-sm font-medium text-muted-foreground">{left === 1 ? "volta" : "voltas"}</span>}
            </div>
            <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
              {`entrada na volta ${next.lap} →`} <Tyre compound={next.compound} size="sm" /> {COMPOUND_LABEL[next.compound] ?? next.compound}
            </div>
          </>
        ) : (
          <div className="text-sm text-muted-foreground">{`Sem novas paradas: ${Math.max(0, N - current)} voltas até a bandeirada.`}</div>
        )}
      </div>
    </div>
  );
}

export function LiveBoard({ data, sim, currentLap }: { data: RaceData; sim: SimResult; currentLap: number }) {
  const N = data.meta.totalLaps;
  const lap = sim.laps.find((l) => l.lap === currentLap);
  const next = sim.strategy.stops.find((s) => s.lap > currentLap || (s.lap === currentLap && lap?.kind !== "in"));
  const stint = sim.stints.find((s) => currentLap >= s.startLap && currentLap <= s.endLap);
  const state = strategyState(sim, lap, N);
  const stateCls = {
    muted: "text-muted-foreground border-border",
    primary: "text-primary border-primary/60",
    observed: "text-src-observed border-src-observed/60",
    warn: "text-warn border-warn/60",
    gain: "text-gain border-gain/60",
  }[state.tone];

  return (
    <div className="grid gap-3 lg:grid-cols-[auto_1fr]">
      <div className="flex items-center gap-4 rounded-md border bg-surface px-4 py-3">
        <div>
          <div className="panel-title">Volta</div>
          <div className="num text-5xl font-bold leading-none">
            {currentLap}
            <span className="text-xl text-muted-foreground">/{N}</span>
          </div>
        </div>
        <div className="space-y-1.5">
          <div className={cn("rounded-sm border px-2 py-1 text-xs font-semibold uppercase tracking-wider", stateCls)}>{state.label}</div>
          {lap && <ProvTag kind={lap.provenance} />}
        </div>
      </div>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat
          label="Composto · idade"
          value={
            lap ? (
              <span className="flex items-center gap-2">
                <Tyre compound={lap.compound} size="sm" /> {lap.age != null ? `${lap.age} v` : "—"}
              </span>
            ) : (
              "—"
            )
          }
          sub={lap?.compound ? COMPOUND_LABEL[lap.compound] ?? lap.compound : undefined}
        />
        <Stat
          label={lap?.kind === "observed" ? "Tempo da volta" : "Ritmo previsto"}
          value={fmtLap(lap?.t)}
          sub={lap?.band != null ? `banda diag. ±${lap.band.toFixed(2)} s` : lap ? KIND_LABEL[lap.kind] ?? lap.kind : undefined}
        />
        <Stat
          label="Degradação estimada"
          value={lap?.degradation != null ? fmtDelta(lap.degradation, 2) : "—"}
          sub={lap?.histRate != null ? `perfil histórico ${lap.histRate >= 0 ? "+" : ""}${lap.histRate.toFixed(3)} s/v` : "proxy de ritmo no stint"}
          tone={lap?.degradation != null && lap.degradation > 0.6 ? "warn" : undefined}
        />
        <Stat label="Tempo acumulado" value={fmtRace(lap?.cumulative)} sub={lap?.provenance === "observed" ? "observado" : "observado + previsto"} />
        <Stat
          label="Próxima parada"
          value={next ? `Volta ${next.lap}` : "—"}
          sub={next ? `para ${COMPOUND_LABEL[next.compound] ?? next.compound}` : "nenhuma planejada"}
          tone={next && next.lap - currentLap <= 3 ? "warn" : undefined}
        />
        <Stat label="Restam no stint" value={stint ? `${Math.max(0, stint.endLap - currentLap)} v` : "—"} sub={stint ? `stint ${stint.stint}: voltas ${stint.startLap}–${stint.endLap}` : undefined} />
        <Stat label="Paradas" value={`${sim.strategy.stops.filter((s) => s.lap <= currentLap).length}/${sim.strategy.stops.length}`} sub="feitas / planejadas" />
        <Stat label="Restam na corrida" value={`${Math.max(0, N - currentLap)} v`} sub={`tempo total est. ${fmtRace(sim.totalSeconds)}`} />
      </div>
    </div>
  );
}
