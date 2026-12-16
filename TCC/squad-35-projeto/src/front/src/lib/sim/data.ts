import { queryOptions } from "@tanstack/react-query";
import index from "@/data/index.json";
import forecastRaw from "@/data/weather-forecast.json";
import type { GpData, GpIndexEntry, RunInfo, Segment, WeatherForecastEntry, WeatherForecastFile } from "./types";

const files = import.meta.glob<{ default: RawGp }>("../../data/gp/*.json");

export const gpIndex = index as unknown as { run: RunInfo; gps: GpIndexEntry[] };
export const weatherForecast = forecastRaw as unknown as WeatherForecastFile;

export function getWeatherForecast(gpId: string): WeatherForecastEntry | undefined {
  return weatherForecast.gps[gpId];
}

/** Segmento como gravado por scripts/model/sim_export.py (formato compacto). */
export interface RawSegment {
  start: number;
  t: (number | null)[];
  m: string;
  z: string; // horizonte do bloco encadeado (1–9, 0 = 10, '-' sem banda)
  a0: number;
  a1: number;
}

type RawPitBranches = Record<string, Record<string, Record<string, RawSegment>>>;

type RawGp = Omit<GpData, "stay" | "one" | "two" | "three" | "run"> & {
  stay: RawSegment;
  one: Record<string, Record<string, RawSegment>>;
  two: RawPitBranches;
  three?: RawPitBranches;
  bands: Record<string, number>;
  histRate: Record<string, Record<string, number>>;
};

/** Expande o formato compacto: idade sequencial, banda pelo horizonte e taxa histórica por composto/idade. */
export function decodeSegment(raw: RawSegment, compounds: [string, string], bands: Record<string, number>, hist: Record<string, Record<string, number>>): Segment {
  const n = raw.t.length;
  const age: number[] = [];
  const b: (number | null)[] = [];
  const h: (number | null)[] = [];
  for (let i = 0; i < n; i++) {
    const a = i === 0 ? raw.a0 : raw.a1 + (i - 1);
    age.push(a);
    const zc = raw.z.charAt(i);
    b.push(zc === "-" || zc === "" ? null : (bands[zc === "0" ? "10" : zc] ?? null));
    const kind = raw.m.charAt(i);
    const comp = kind === "i" ? compounds[0] : compounds[1];
    h.push(hist[comp]?.[String(a)] ?? null);
  }
  return { start: raw.start, t: raw.t, b, h, age, m: raw.m };
}

export function decodeGp(raw: RawGp, run: RunInfo): GpData {
  const { three, ...base } = raw;
  const c0 = raw.start.compound;
  const dec = (s: RawSegment, prev: string, next: string) => decodeSegment(s, [prev, next], raw.bands, raw.histRate);
  const decodeStops = (stops: RawGp["one"], prev: string): GpData["one"] =>
    Object.fromEntries(Object.entries(stops).map(([lap, compounds]) => [lap,
      Object.fromEntries(Object.entries(compounds).map(([next, segment]) => [next, dec(segment, prev, next)])),
    ]));
  const decodeBranches = (branches: RawPitBranches): GpData["two"] =>
    Object.fromEntries(Object.entries(branches).map(([prefix, stops]) => [prefix,
      decodeStops(stops, prefix.split("|").at(-1) ?? c0),
    ]));
  return {
    ...base, run, stay: dec(raw.stay, c0, c0),
    one: decodeStops(raw.one, c0), two: decodeBranches(raw.two),
    ...(three ? { three: decodeBranches(three) } : {}),
  };
}

export function gpQuery(id: string) {
  return queryOptions({
    queryKey: ["gp", id],
    staleTime: Infinity,
    queryFn: async (): Promise<GpData> => {
      const loader = files[`../../data/gp/${id}.json`];
      if (!loader) throw new Error(`Os cenários do GP ${id} ainda não estão disponíveis nesta versão. Recarregue a página.`);
      const mod = await loader();
      return decodeGp(mod.default, gpIndex.run);
    },
  });
}
