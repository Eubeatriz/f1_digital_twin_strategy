import { queryOptions } from "@tanstack/react-query";
import type { Compound, GpIndexEntry, LiveGpData, SimResult, Strategy } from "./types";

interface RaceDetails {
  race: LiveGpData;
  initialResults: SimResult[];
}

export interface Forecast {
  decisionLap: number;
  horizon: number;
  laps: {
    lap: number;
    compound: Compound;
    tyre_life: number;
    lap_time_seconds: number | null;
    prediction_interval_seconds: [number, number] | null;
    sectors_seconds: { s1: number; s2: number; s3: number } | null;
    method: "model" | "persistence" | "unavailable";
    age_extrapolation: boolean;
  }[];
  warnings: string[];
}

const base = (import.meta.env["VITE_PITWALL_API_URL"] || "/api").replace(/\/$/, "");
const route = (id: string) => `/grands-prix/${encodeURIComponent(id)}`;
const CONNECTION_ERROR = "Conexão com a API indisponível. Verifique se o backend está rodando.";

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${base}${path}`, options);
  } catch (error) {
    if (options?.signal?.aborted) throw error;
    throw new Error(CONNECTION_ERROR);
  }
  if (!response.headers.get("content-type")?.includes("application/json")) {
    throw new Error(CONNECTION_ERROR);
  }
  const body = await response.json();
  if (!response.ok) {
    throw new Error(typeof body.detail === "string" ? body.detail : "O servidor não conseguiu calcular o resultado.");
  }
  return body as T;
}

export const calendarQuery = () => queryOptions({
  queryKey: ["pitwall", "calendar"],
  queryFn: ({ signal }) => request<{ gps: GpIndexEntry[] }>("/grands-prix", { signal }),
  staleTime: Infinity,
  retry: false,
});

export const liveRaceQuery = (id: string) => queryOptions({
  queryKey: ["pitwall", "race", id],
  queryFn: ({ signal }) => request<RaceDetails>(route(id), { signal }),
  staleTime: Infinity,
  retry: false,
});

const post = <T,>(path: string, body: unknown) => request<T>(path, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const simulateRace = (id: string, strategy: Strategy) => post<SimResult>(`${route(id)}/simulations`, strategy);
export const forecastPace = (id: string, horizon: number) => post<Forecast>(`${route(id)}/predictions`, { horizon });
