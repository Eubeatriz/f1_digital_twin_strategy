import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { forecastPace } from "@/lib/sim/api";
import { fmtLap } from "@/lib/sim/format";
import type { LiveGpData } from "@/lib/sim/types";
import { Panel, ProvTag } from "./primitives";

export function ForecastPanel({ data }: { data: LiveGpData }) {
  const max = data.limits.maxHorizon;
  const [horizon, setHorizon] = useState(String(Math.min(max, 10)));
  const prediction = useMutation({
    mutationFn: (laps: number) => forecastPace(data.meta.id, laps),
  });
  const result = prediction.data;

  return (
    <Panel title="Previsão de ritmo no stint atual" right={<ProvTag kind="model" />}>
      <form
        className="flex flex-wrap items-end gap-3"
        onSubmit={(event) => {
          event.preventDefault();
          prediction.mutate(Number(horizon));
        }}
      >
        <label className="space-y-1 text-sm" htmlFor="forecast-horizon">
          <span>Voltas após a decisão</span>
          <Input
            id="forecast-horizon"
            type="number"
            required
            min={1}
            max={max}
            step={1}
            value={horizon}
            onChange={(event) => setHorizon(event.target.value)}
            className="w-24 bg-background"
          />
        </label>
        <Button type="submit" variant="race" disabled={prediction.isPending}>
          {prediction.isPending ? "Calculando previsão…" : "Prever ritmo"}
        </Button>
      </form>
      {prediction.error && <p role="alert" className="mt-3 text-sm text-loss">{prediction.error.message}</p>}
      {result && (
        <div className="mt-4 space-y-2 overflow-x-auto">
          <table className="w-full text-sm">
            <caption className="mb-2 text-left text-muted-foreground">
              {`${result.horizon} voltas projetadas a partir da volta ${result.decisionLap}, mantendo o composto atual.`}
            </caption>
            <thead>
              <tr className="text-left text-xs uppercase tracking-wider text-muted-foreground">
                {["Volta", "Idade do pneu", "Ritmo previsto", "Banda diagnóstica", "Setores (s)", "Origem do valor"].map((label) => (
                  <th key={label} scope="col" className="px-2 py-1.5 font-medium">{label}</th>
                ))}
              </tr>
            </thead>
            <tbody className="num">
              {result.laps.map((lap) => {
                const interval = lap.prediction_interval_seconds;
                const sectors = lap.sectors_seconds;
                return (
                  <tr key={lap.lap} className="border-t">
                    <td className="p-2">{lap.lap}</td>
                    <td className="p-2">{lap.tyre_life}</td>
                    <td className="p-2">{fmtLap(lap.lap_time_seconds)}</td>
                    <td className="p-2">{interval ? interval.map(fmtLap).join(" – ") : "—"}</td>
                    <td className="p-2">{sectors ? [sectors.s1, sectors.s2, sectors.s3].map(fmtLap).join(" / ") : "—"}</td>
                    <td className="p-2 font-sans">
                      {lap.method === "model" ? "Modelo de continuidade" : lap.method === "persistence" ? "Persistência (escolhida em 2024)" : "Indisponível"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {result.warnings.length > 0 && (
            <ul className="list-disc space-y-1 pl-5 text-xs text-muted-foreground">
              {result.warnings.map((warning) => <li key={warning}>{warning}</li>)}
            </ul>
          )}
        </div>
      )}
    </Panel>
  );
}
