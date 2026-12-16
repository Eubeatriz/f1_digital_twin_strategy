import { useMemo } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
  Bar,
} from "recharts";
import type { RaceData, SimResult } from "@/lib/sim/types";
import { fmtLap } from "@/lib/sim/format";

const AXIS = { stroke: "var(--color-muted-foreground)", fontSize: 11, tickLine: false } as const;
const GRID = { stroke: "var(--color-border)", strokeDasharray: "3 4" } as const;

function TooltipBox({ active, payload, label, unit }: { active?: boolean; payload?: { name: string; value: number | number[]; color: string }[]; label?: number; unit: "lap" | "s" | "delta" }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-md border bg-popover px-3 py-2 text-xs shadow-lg">
      <div className="mb-1 font-semibold">{`Volta ${label ?? ""}`}</div>
      {payload
        .filter((p) => p.value != null && !Array.isArray(p.value))
        .map((p) => (
          <div key={p.name} className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-1.5">
              <span className="size-2 rounded-full" style={{ background: p.color }} />
              {p.name}
            </span>
            <span className="num">
              {unit === "lap" ? fmtLap(p.value as number) : `${(p.value as number) > 0 && unit === "delta" ? "+" : ""}${(p.value as number).toFixed(unit === "delta" ? 1 : 3)} s`}
            </span>
          </div>
        ))}
    </div>
  );
}

export function useChartRows(data: RaceData, sim: SimResult | null, rec: SimResult | null, currentLap: number) {
  return useMemo(() => {
    const N = data.meta.totalLaps;
    const simBy = new Map((sim?.laps ?? []).map((l) => [l.lap, l]));
    const recBy = new Map((rec?.laps ?? []).map((l) => [l.lap, l]));
    const obsBy = new Map(data.observed.map((o) => [o.lap, o]));
    let obsCum: number | null = 0;
    let simCum: number | null = 0;
    let recCum: number | null = 0;
    const rows = [];
    for (let lap = 1; lap <= N; lap++) {
      const s = simBy.get(lap);
      const r = recBy.get(lap);
      const o = obsBy.get(lap);
      if (lap > data.meta.decisionLap) {
        obsCum = obsCum != null && o?.t != null ? obsCum + o.t : null;
        simCum = simCum != null && s?.t != null ? simCum + s.t : null;
        recCum = recCum != null && r?.t != null ? recCum + r.t : null;
      }
      const shown = lap <= currentLap;
      const pred = s && s.provenance !== "observed";
      rows.push({
        lap,
        simPlan: pred ? s.t : null,
        sim: pred && shown ? s.t : null,
        band: pred && shown && s.t != null && s.band != null ? [s.t - s.band, s.t + s.band] : null,
        rec: r && r.provenance !== "observed" && rec !== sim ? r.t : null,
        obs: o?.t ?? null,
        obsClean: o?.elig ? o.t : null,
        deg: pred && shown ? s.degradation : null,
        degPlan: pred ? s.degradation : null,
        degRec: r && r.provenance !== "observed" && rec !== sim ? r.degradation : null,
        hist: pred && shown ? s.histRate : null,
        gapSim: s && r && shown && simCum != null && recCum != null ? +(simCum - recCum).toFixed(3) : null,
        gapObs: r && o?.t != null && obsCum != null && recCum != null ? +(obsCum - recCum).toFixed(3) : null,
      });
    }
    return rows;
  }, [data, sim, rec, currentLap]);
}

type Rows = ReturnType<typeof useChartRows>;

export function PaceChart({ rows, decisionLap, currentLap, showObserved, pits }: { rows: Rows; decisionLap: number; currentLap: number; showObserved: boolean; pits: number[] }) {
  const vals = rows.flatMap((r) => [r.simPlan, r.rec, showObserved ? r.obsClean : null]).filter((v): v is number => v != null);
  const sorted = [...vals].sort((a, b) => a - b);
  const lo = sorted[Math.floor(sorted.length * 0.02)] ?? 0;
  const hi = sorted[Math.floor(sorted.length * 0.9)] ?? 1;
  return (
    <ResponsiveContainer width="100%" height={280}>
      <ComposedChart data={rows} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
        <CartesianGrid {...GRID} />
        <XAxis dataKey="lap" {...AXIS} />
        <YAxis {...AXIS} domain={[Math.floor(lo - 0.6), Math.ceil(hi + 1.2)]} allowDataOverflow tickFormatter={(v) => v.toFixed(0)} width={40} />
        <Tooltip content={<TooltipBox unit="lap" />} />
        <ReferenceLine x={decisionLap} stroke="var(--color-src-observed)" strokeDasharray="4 3" />
        {pits.map((p) => (
          <ReferenceLine key={p} x={p} stroke="var(--color-foreground)" strokeOpacity={0.35} />
        ))}
        <ReferenceLine x={currentLap} stroke="var(--color-primary)" />
        <Area dataKey="band" name="Banda diagnóstica" stroke="none" fill="var(--color-primary)" fillOpacity={0.14} isAnimationActive={false} />
        <Line dataKey="simPlan" name="Plano (previsto)" stroke="var(--color-primary)" strokeOpacity={0.3} strokeDasharray="3 3" dot={false} isAnimationActive={false} connectNulls={false} />
        <Line dataKey="rec" name="Recomendada" stroke="var(--color-src-hypo)" strokeWidth={1.5} strokeDasharray="6 3" dot={false} isAnimationActive={false} />
        <Line dataKey="sim" name="Simulada" stroke="var(--color-primary)" strokeWidth={2.2} dot={false} isAnimationActive={false} />
        {showObserved && <Scatter dataKey="obs" name="Real (observado)" fill="var(--color-src-observed)" shape="circle" isAnimationActive={false} />}
      </ComposedChart>
    </ResponsiveContainer>
  );
}

export function DegradationChart({ rows, currentLap, pits }: { rows: Rows; currentLap: number; pits: number[] }) {
  return (
    <ResponsiveContainer width="100%" height={240}>
      <ComposedChart data={rows} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
        <CartesianGrid {...GRID} />
        <XAxis dataKey="lap" {...AXIS} />
        <YAxis yAxisId="d" {...AXIS} width={40} tickFormatter={(v) => v.toFixed(1)} />
        <YAxis yAxisId="h" orientation="right" {...AXIS} width={44} tickFormatter={(v) => v.toFixed(2)} />
        <Tooltip content={<TooltipBox unit="s" />} />
        {pits.map((p) => (
          <ReferenceLine key={p} yAxisId="d" x={p} stroke="var(--color-foreground)" strokeOpacity={0.35} />
        ))}
        <ReferenceLine yAxisId="d" x={currentLap} stroke="var(--color-primary)" />
        <ReferenceLine yAxisId="d" y={0} stroke="var(--color-border)" />
        <Bar yAxisId="h" dataKey="hist" name="Taxa histórica (s/volta)" fill="var(--color-src-observed)" fillOpacity={0.35} isAnimationActive={false} />
        <Line yAxisId="d" dataKey="degPlan" name="Plano" stroke="var(--color-warn)" strokeOpacity={0.3} strokeDasharray="3 3" dot={false} isAnimationActive={false} />
        <Line yAxisId="d" dataKey="degRec" name="Recomendada" stroke="var(--color-src-hypo)" strokeDasharray="6 3" dot={false} isAnimationActive={false} />
        <Line yAxisId="d" dataKey="deg" name="Perda de ritmo no stint" stroke="var(--color-warn)" strokeWidth={2.2} dot={false} isAnimationActive={false} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

export function GapChart({ rows, currentLap, showObserved }: { rows: Rows; currentLap: number; showObserved: boolean }) {
  return (
    <ResponsiveContainer width="100%" height={240}>
      <ComposedChart data={rows} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
        <CartesianGrid {...GRID} />
        <XAxis dataKey="lap" {...AXIS} />
        <YAxis {...AXIS} width={44} tickFormatter={(v) => v.toFixed(0)} />
        <Tooltip content={<TooltipBox unit="delta" />} />
        <ReferenceLine y={0} stroke="var(--color-src-hypo)" strokeDasharray="6 3" />
        <ReferenceLine x={currentLap} stroke="var(--color-primary)" />
        <Line dataKey="gapSim" name="Simulada − recomendada" stroke="var(--color-primary)" strokeWidth={2.2} dot={false} isAnimationActive={false} />
        {showObserved && <Line dataKey="gapObs" name="Real − recomendada" stroke="var(--color-src-observed)" strokeWidth={1.5} dot={false} isAnimationActive={false} />}
      </ComposedChart>
    </ResponsiveContainer>
  );
}
