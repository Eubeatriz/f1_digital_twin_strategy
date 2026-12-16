import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import { COMPOUND_BG, COMPOUND_LABEL, COMPOUND_SHORT } from "@/lib/sim/format";
import type { Provenance } from "@/lib/sim/types";
import softImg from "@/assets/tyres/pneu-macio.png";
import mediumImg from "@/assets/tyres/pneu-medio.png";
import hardImg from "@/assets/tyres/pneu-duro.png";
import interImg from "@/assets/tyres/pneu-intermediario.png";
import wetImg from "@/assets/tyres/pneuwet.webp.asset.json";

const TYRE_IMG: Partial<Record<string, string>> = {
  SOFT: softImg,
  MEDIUM: mediumImg,
  HARD: hardImg,
  INTERMEDIATE: interImg,
  ...(import.meta.env["VITE_LOVABLE_TYRE_ASSETS"] === "true" ? { WET: wetImg.url } : {}),
};

export function Tyre({ compound, size = "md", className }: { compound: string | null; size?: "sm" | "md" | "lg"; className?: string }) {
  const dims = size === "sm" ? "size-5 text-[10px]" : size === "lg" ? "size-10 text-base" : "size-7 text-xs";
  const key = compound ?? "";
  const img = TYRE_IMG[key];
  if (img) {
    const label = COMPOUND_LABEL[key] ?? key;
    return <img src={img} alt={label} title={label} className={cn("inline-block shrink-0 rounded-full object-contain", dims, className)} />;
  }
  return (
    <span
      title={COMPOUND_LABEL[key] ?? compound ?? "sem registro"}
      className={cn(
        "inline-flex shrink-0 items-center justify-center rounded-full font-display font-bold ring-[3px] ring-inset ring-tyre-ink/80 text-tyre-ink",
        COMPOUND_BG[key] ?? "bg-muted",
        dims,
        className,
      )}
    >
      {COMPOUND_SHORT[key] ?? "?"}
    </span>
  );
}

const PROV: Record<Provenance, { label: string; cls: string }> = {
  observed: { label: "Histórico observado", cls: "border-src-observed/50 text-src-observed bg-src-observed/10" },
  model: { label: "Previsão do modelo", cls: "border-src-model/50 text-src-model bg-src-model/10" },
  hypothetical: { label: "Cenário hipotético", cls: "border-src-hypo/50 text-src-hypo bg-src-hypo/10" },
};

export function ProvTag({ kind, className, children }: { kind: Provenance; className?: string; children?: ReactNode }) {
  const p = PROV[kind];
  return (
    <span className={cn("inline-flex items-center gap-1.5 rounded-sm border px-1.5 py-0.5 text-[11px] font-medium uppercase tracking-wider", p.cls, className)}>
      <span className="size-1.5 rounded-full bg-current" />
      {children ?? p.label}
    </span>
  );
}

export function Stat({
  label,
  value,
  sub,
  tone,
  className,
}: {
  label: string;
  value: ReactNode;
  sub?: ReactNode | undefined;
  tone?: "gain" | "loss" | "warn" | "primary" | undefined;
  className?: string | undefined;
}) {
  const toneCls =
    tone === "gain" ? "text-gain" : tone === "loss" ? "text-loss" : tone === "warn" ? "text-warn" : tone === "primary" ? "text-primary" : "text-foreground";
  return (
    <div className={cn("min-w-0 rounded-md border bg-surface px-3 py-2.5", className)}>
      <div className="panel-title truncate">{label}</div>
      <div className={cn("num mt-1 truncate text-lg font-semibold leading-tight", toneCls)}>{value}</div>
      {sub != null && <div className="mt-0.5 truncate text-xs text-muted-foreground">{sub}</div>}
    </div>
  );
}

export function Panel({ title, right, children, className }: { title: ReactNode; right?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={cn("panel p-4 md:p-5", className)}>
      <header className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-lg font-semibold uppercase tracking-wide md:text-xl">{title}</h2>
        {right}
      </header>
      {children}
    </section>
  );
}

export function DeltaText({ value, digits = 1, invert = false }: { value: number | null | undefined; digits?: number; invert?: boolean }) {
  if (value == null || !Number.isFinite(value)) return <span className="num text-muted-foreground">—</span>;
  const good = invert ? value > 0 : value < 0;
  const cls = Math.abs(value) < 0.05 ? "text-muted-foreground" : good ? "text-gain" : "text-loss";
  const s = Math.abs(value) < 0.05 && digits <= 1 ? "±0.0 s" : `${value > 0 ? "+" : "−"}${Math.abs(value).toFixed(digits)} s`;
  return <span className={cn("num font-semibold", cls)}>{s}</span>;
}
