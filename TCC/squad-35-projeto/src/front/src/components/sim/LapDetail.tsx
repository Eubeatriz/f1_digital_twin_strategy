import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { COMPOUND_LABEL, KIND_LABEL, fmtDelta, fmtLap, fmtRace } from "@/lib/sim/format";
import type { RaceData, SimLap, SimResult } from "@/lib/sim/types";
import { ProvTag, Tyre } from "./primitives";

const TRACK: Record<string, string> = { "1": "Verde", "2": "Amarela", "4": "Safety Car", "5": "Vermelha", "6": "VSC", "7": "Fim de VSC" };

function LapBlock({ title, l }: { title: string; l: SimLap | undefined }) {
  if (!l) return null;
  return (
    <div className="rounded-md border bg-surface p-3">
      <div className="mb-2 flex items-center justify-between">
        <div className="panel-title">{title}</div>
        <ProvTag kind={l.provenance} className="text-[9px]" />
      </div>
      <dl className="grid grid-cols-2 gap-x-3 gap-y-1 text-sm">
        <dt className="text-muted-foreground">Tempo</dt>
        <dd className="num">{fmtLap(l.t)}{l.band != null && <span className="text-muted-foreground"> ±{l.band.toFixed(2)}</span>}</dd>
        <dt className="text-muted-foreground">Composto</dt>
        <dd className="flex items-center gap-1.5"><Tyre compound={l.compound} size="sm" /> {l.compound ? COMPOUND_LABEL[l.compound] ?? l.compound : "sem registro"} · {l.age == null ? "—" : `${l.age} v`}</dd>
        <dt className="text-muted-foreground">Origem do valor</dt>
        <dd>{KIND_LABEL[l.kind] ?? l.kind}</dd>
        <dt className="text-muted-foreground">Perda de ritmo</dt>
        <dd className="num">{l.degradation != null ? fmtDelta(l.degradation, 2) : "—"}</dd>
        <dt className="text-muted-foreground">Taxa histórica</dt>
        <dd className="num">{l.histRate != null ? `${l.histRate.toFixed(3)} s/v` : "—"}</dd>
        <dt className="text-muted-foreground">Acumulado</dt>
        <dd className="num">{fmtRace(l.cumulative)}</dd>
      </dl>
    </div>
  );
}

export function LapDetail({ data, sim, rec, lap, onClose }: { data: RaceData; sim: SimResult; rec: SimResult | null; lap: number | null; onClose: () => void }) {
  const o = lap != null ? data.observed.find((x) => x.lap === lap) : undefined;
  const s = lap != null ? sim.laps.find((l) => l.lap === lap) : undefined;
  const r = lap != null && rec && rec !== sim ? rec.laps.find((l) => l.lap === lap) : undefined;
  return (
    <Dialog open={lap != null} onOpenChange={(v) => !v && onClose()}>
      <DialogContent className="max-w-2xl">
        <DialogHeader>
          <DialogTitle className="font-display text-2xl uppercase">{`Volta ${lap ?? ""}`}</DialogTitle>
          <DialogDescription>Previsão, cenário e dado real lado a lado.</DialogDescription>
        </DialogHeader>
        <div className="grid gap-3 sm:grid-cols-2">
          <LapBlock title="Simulada" l={s} />
          {r ? <LapBlock title="Recomendada" l={r} /> : null}
          {o && (
            <div className="rounded-md border border-src-observed/40 bg-surface p-3">
              <div className="mb-2 flex items-center justify-between">
                <div className="panel-title">{`Real · ${data.meta.winner.code}`}</div>
                <ProvTag kind="observed" className="text-[9px]" />
              </div>
              <dl className="grid grid-cols-2 gap-x-3 gap-y-1 text-sm">
                <dt className="text-muted-foreground">Tempo</dt>
                <dd className="num">{fmtLap(o.t)}</dd>
                <dt className="text-muted-foreground">Composto</dt>
                <dd className="flex items-center gap-1.5">{o.c ? <Tyre compound={o.c} size="sm" /> : <span className="text-muted-foreground">sem registro</span>} {`${o.age ?? "—"} v`}</dd>
                <dt className="text-muted-foreground">Pista</dt>
                <dd>{o.ts ? TRACK[o.ts.charAt(0)] ?? o.ts : "—"}{o.pitIn ? " · in-lap" : ""}{o.pitOut ? " · out-lap" : ""}</dd>
                <dt className="text-muted-foreground">Volta elegível</dt>
                <dd>{o.elig ? "sim (limpa)" : "não"}</dd>
                {s?.t != null && s.provenance !== "observed" && o.t != null && (
                  <>
                    <dt className="text-muted-foreground">Real − simulada</dt>
                    <dd className="num">{fmtDelta(o.t - s.t, 3)}</dd>
                  </>
                )}
              </dl>
            </div>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
