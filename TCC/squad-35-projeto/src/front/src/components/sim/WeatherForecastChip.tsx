import { CloudRain, CloudSun, Info } from "lucide-react";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { getWeatherForecast } from "@/lib/sim/data";
import type { RaceData } from "@/lib/sim/types";
import { ProvTag } from "./primitives";

function formatSeasons(seasons: number[]): string {
  if (seasons.length <= 1) return String(seasons[0] ?? "2022–2024");
  return `${seasons[0]}–${seasons[seasons.length - 1]}`;
}

export function WeatherForecastChip({ data }: { data: RaceData }) {
  const m = data.meta;
  const fc = getWeatherForecast(m.id);
  const obs = m.weather ?? {};
  const obsTrack = obs["track_temp_c"];
  const obsAir = obs["air_temp_c"];

  if (!fc) return null;

  const seasonsLabel = formatSeasons(fc.seasons);
  const Icon = fc.rainProbPct >= 30 ? CloudRain : CloudSun;
  const rainLabel =
    fc.condition === "dry"
      ? `seco (${fc.rainProbPct}% chuva)`
      : fc.condition === "rain_likely"
        ? `chuva provável (${fc.rainProbPct}%)`
        : `risco de chuva (${fc.rainProbPct}%)`;

  return (
    <Popover>
      <PopoverTrigger asChild>
        <button
          type="button"
          className="inline-flex max-w-full flex-wrap items-center gap-1.5 rounded-md border border-src-model/50 bg-src-model/10 px-2.5 py-1 text-left text-xs transition-colors hover:bg-src-model/15"
          aria-label="Detalhes da previsão climática"
        >
          <span className="size-1.5 shrink-0 rounded-full bg-src-model" />
          <Icon className="size-3.5 shrink-0 text-src-model" />
          <span className="font-display text-[10px] font-bold uppercase tracking-wider text-src-model">
            Previsão climática
          </span>
          <span className="num text-foreground">
            {`pista ${fc.trackTempC != null ? `${fc.trackTempC.toFixed(0)}°C` : "—"} · ar ${fc.airTempC != null ? `${fc.airTempC.toFixed(0)}°C` : "—"} · ${rainLabel}`}
          </span>
          <span className="num text-[11px] text-muted-foreground">({`est. ${seasonsLabel}`})</span>
          <Info className="size-3.5 shrink-0 text-src-model/80" />
        </button>
      </PopoverTrigger>
      <PopoverContent align="start" className="w-80 space-y-3 text-xs">
        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <ProvTag kind="model" />
            <span className="num text-[11px] text-muted-foreground">{`Base ${seasonsLabel}`}</span>
          </div>
          <p className="font-semibold text-foreground">{`Previsão climática para ${fc.circuit}`}</p>
          <dl className="grid grid-cols-2 gap-x-3 gap-y-1 pt-1">
            <dt className="text-muted-foreground">Pista prevista</dt>
            <dd className="num text-right font-medium text-foreground">
              {fc.trackTempC != null ? `${fc.trackTempC.toFixed(1)}°C` : "—"}
              {fc.totalRaces > 1 && fc.trackTempMinC != null && fc.trackTempMaxC != null
                ? ` (${fc.trackTempMinC.toFixed(0)}–${fc.trackTempMaxC.toFixed(0)}°C)`
                : ""}
            </dd>
            <dt className="text-muted-foreground">Ar previsto</dt>
            <dd className="num text-right font-medium text-foreground">
              {fc.airTempC != null ? `${fc.airTempC.toFixed(1)}°C` : "—"}
            </dd>
            <dt className="text-muted-foreground">Umidade · vento</dt>
            <dd className="num text-right font-medium text-foreground">
              {fc.humidityPct != null ? `${fc.humidityPct}%` : "—"} · {fc.windMps != null ? `${fc.windMps.toFixed(1)} m/s` : "—"}
            </dd>
            <dt className="text-muted-foreground">Chance de chuva</dt>
            <dd className="num text-right font-medium text-foreground">
              {`${fc.rainProbPct}% (${fc.wetRaces} de ${fc.totalRaces})`}
            </dd>
          </dl>
          <p className="pt-1 leading-relaxed text-muted-foreground">
            {`Estimativa calculada só com as corridas de ${seasonsLabel} neste circuito — não copia o clima real de 2025. É independente do modelo de pneus.`}
          </p>
        </div>
        <div className="space-y-1 border-t pt-2.5">
          <ProvTag kind="observed" />
          <p className="num text-foreground">
            {`Clima real na volta ${m.decisionLap} (2025): pista ${typeof obsTrack === "number" ? `${obsTrack.toFixed(0)}°C` : "—"} · ar ${typeof obsAir === "number" ? `${obsAir.toFixed(0)}°C` : "—"} · ${m.rainfall === false ? "seco" : m.rainfall ? "chuva" : "chuva desconhecida"}`}
          </p>
          <p className="leading-relaxed text-muted-foreground">
            Usado como entrada fixa pelo modelo de tempos de volta.
          </p>
        </div>
      </PopoverContent>
    </Popover>
  );
}
