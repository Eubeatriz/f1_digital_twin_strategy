import { QueryClient } from "@tanstack/react-query";
import { describe, expect, it } from "vitest";
import { compoundRuleViolation, rankStrategies, simulate, snapStrategy } from "./compose";
import { gpIndex, gpQuery } from "./data";
import type { GpData, Segment } from "./types";

// Fixture sintética mínima (só para testar a composição; não é dado do app).
function seg(start: number, end: number, t: number, m = "c", startAge = 1): Segment {
  const n = end - start + 1;
  return { start, t: Array(n).fill(t), b: Array(n).fill(null), h: Array(n).fill(null), age: Array.from({ length: n }, (_, i) => startAge + i), m: m.repeat(n) };
}

const data: GpData = {
  schema: "pitwall-sim-1",
  run: { runId: "x", trainingYears: [2022, 2023, 2024], generatedAt: "", telemetry: false, engineSha: "", notes: [] },
  meta: {
    id: "gp_99", round: 99, year: 2025, circuit: "Test", name: "GP 99 · Test",
    winner: { code: "TST", name: "", team: "", number: "1" }, totalLaps: 20, decisionLap: 5,
    decisionReason: "", weather: {}, rainfall: false, fuelGain: 0, warnings: [], calls: 0,
  },
  observed: Array.from({ length: 20 }, (_, i) => ({ lap: i + 1, t: 90, c: "MEDIUM", age: i + 1, stint: 1, pitIn: false, pitOut: false, elig: true, ts: "1" })),
  observedStints: [{ stint: 1, compound: "MEDIUM", start: 1, end: 20 }],
  prefixObservedSeconds: 450,
  start: { compound: "MEDIUM", age: 5, stint: 1, stintStart: 1 },
  available: ["HARD", "MEDIUM", "SOFT"],
  usedBefore: [],
  stay: seg(6, 20, 91),
  one: {
    "10": { HARD: seg(10, 20, 89), MEDIUM: seg(10, 20, 88) },
    "12": { HARD: seg(12, 20, 88.5) },
  },
  two: { "10|HARD": { "16": { SOFT: seg(16, 20, 87) } } },
  pit: {},
  grid: { one: [10, 12], twoP1: [10], twoP2: { "10|HARD": [16] }, minStint: 3 },
};

describe("composição da estratégia", () => {
  it("soma prefixo observado + segmentos previstos na ordem das paradas", () => {
    const r = simulate(data, { stops: [{ lap: 10, compound: "HARD" }] });
    // 450 observados + voltas 6–9 a 91 s + voltas 10–20 a 89 s
    expect(r.totalSeconds).toBeCloseTo(450 + 4 * 91 + 11 * 89, 3);
    expect(r.laps).toHaveLength(20);
    expect(r.sequence).toEqual(["MEDIUM", "HARD"]);
  });

  it("duas paradas usam o segmento do 2º stint até a 2ª entrada", () => {
    const r = simulate(data, { stops: [{ lap: 10, compound: "HARD" }, { lap: 16, compound: "SOFT" }] });
    expect(r.totalSeconds).toBeCloseTo(450 + 4 * 91 + 6 * 89 + 5 * 87, 3);
    expect(r.stints.map((s) => s.laps)).toEqual([9, 6, 5]);
  });

  it("pista seca exige dois compostos secos diferentes", () => {
    expect(compoundRuleViolation(data, { stops: [{ lap: 10, compound: "MEDIUM" }] })).not.toBeNull();
    expect(compoundRuleViolation(data, { stops: [{ lap: 10, compound: "HARD" }] })).toBeNull();
    expect(simulate(data, { stops: [] }).valid).toBe(false);
  });

  it("recomenda o menor total entre os cenários válidos e ignora os inválidos", () => {
    const rk = rankStrategies(data);
    // MEDIUM→MEDIUM seria o mais rápido de 1 parada, mas viola o regulamento
    expect(rk.best?.strategy.stops).toEqual([{ lap: 10, compound: "HARD" }, { lap: 16, compound: "SOFT" }]);
    expect(rk.results.every((r) => r.valid)).toBe(true);
    expect(rk.invalid.some((r) => r.strategy.stops[0]?.compound === "MEDIUM")).toBe(true);
  });

  it("decisões fora da grade calculada são ajustadas para a volta calculada mais próxima", () => {
    expect(snapStrategy(data, { stops: [{ lap: 13, compound: "HARD" }] }).stops).toEqual([{ lap: 12, compound: "HARD" }]);
  });

  it("parada não calculada não gera tempo inventado", () => {
    const r = simulate(data, { stops: [{ lap: 11, compound: "HARD" }] });
    expect(r.valid).toBe(false);
    expect(Number.isNaN(r.totalSeconds)).toBe(true);
  });
});

describe("3 paradas e pneus de chuva", () => {
  const d3: GpData = {
    ...data,
    available: ["HARD", "MEDIUM", "SOFT", "INTERMEDIATE", "WET"],
    one: { ...data.one, "10": { ...data.one["10"]!, WET: seg(10, 20, 80) } },
    three: { "10|HARD|16|SOFT": { "18": { MEDIUM: seg(18, 20, 85) } } },
  };

  it("três paradas usam o segmento do 4º stint a partir da 3ª entrada", () => {
    const r = simulate(d3, { stops: [{ lap: 10, compound: "HARD" }, { lap: 16, compound: "SOFT" }, { lap: 18, compound: "MEDIUM" }] });
    expect(r.totalSeconds).toBeCloseTo(450 + 4 * 91 + 6 * 89 + 2 * 87 + 3 * 85, 3);
    expect(r.stints.map((s) => s.laps)).toEqual([9, 6, 2, 3]);
  });

  it("em corrida seca a recomendação nunca usa Inter/Wet, mesmo se mais rápido", () => {
    const rk = rankStrategies(d3);
    expect(rk.results.some((r) => r.sequence.includes("WET"))).toBe(false);
    expect(rk.best?.strategy.stops).toHaveLength(3);
  });

  it("o editor ainda consegue simular Wet em corrida seca", () => {
    expect(simulate(d3, { stops: [{ lap: 10, compound: "WET" }] }).totalSeconds).toBeCloseTo(450 + 4 * 91 + 11 * 80, 3);
  });
});

describe("previsões exportadas de 2025", () => {
  it("permitem simular três paradas com Inter e Wet e mostram tempos finitos", async () => {
    const client = new QueryClient();
    for (const gp of gpIndex.gps.filter((entry) => entry.available)) {
      const race = await client.fetchQuery(gpQuery(gp.id));
      expect(race.available, gp.id).toEqual(expect.arrayContaining(["INTERMEDIATE", "WET"]));
      const [path, laps] = Object.entries(race.three ?? {}).find(([prefix, options]) =>
        prefix.endsWith("|INTERMEDIATE") && Object.values(options).some((compounds) => compounds["WET"]),
      ) ?? [];
      if (!path || !laps) throw new Error(`Missing Inter/Wet three-stop strategy for ${gp.id}`);
      const [firstLap, firstCompound, secondLap] = path.split("|");
      const wet = Object.values(laps).find((options) => options["WET"])?.["WET"];
      if (!wet || !firstCompound) throw new Error(`Missing Wet segment for ${gp.id}`);
      const result = simulate(race, { stops: [
        { lap: Number(firstLap), compound: firstCompound as GpData["available"][number] },
        { lap: Number(secondLap), compound: "INTERMEDIATE" },
        { lap: wet.start, compound: "WET" },
      ] });
      expect(result.laps, gp.id).toHaveLength(race.meta.totalLaps);
      expect(Number.isFinite(result.predictedSeconds), gp.id).toBe(true);
      if (race.prefixObservedSeconds == null) {
        expect(result.totalSeconds, gp.id).toBeNull();
      } else {
        expect(result.totalSeconds, gp.id).toBeCloseTo(race.prefixObservedSeconds + result.predictedSeconds, 3);
      }
      expect(result.laps.find((lap) => lap.lap === wet.start + 1)?.age, gp.id).toBe(1);
      client.removeQueries({ queryKey: ["gp", gp.id] });
    }
  }, 30_000);
});
