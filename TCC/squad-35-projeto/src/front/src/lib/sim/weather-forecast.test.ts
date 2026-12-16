import { describe, expect, it } from "vitest";
import { getWeatherForecast, gpIndex, weatherForecast } from "./data";

describe("2022–2024 circuit weather forecast", () => {
  it("uses only 2022–2024 data and covers all 24 GPs", () => {
    expect(weatherForecast.uses2025Data).toBe(false);
    expect(weatherForecast.trainingYears).toEqual([2022, 2023, 2024]);
    expect(gpIndex.gps).toHaveLength(24);

    for (const gp of gpIndex.gps) {
      const fc = getWeatherForecast(gp.id);
      expect(fc, `missing forecast for ${gp.id}`).toBeDefined();
      expect(fc!.seasons.length).toBeGreaterThan(0);
      expect(fc!.seasons.every((y) => y >= 2022 && y <= 2024)).toBe(true);
      expect(Number.isFinite(fc!.trackTempC)).toBe(true);
      expect(Number.isFinite(fc!.airTempC)).toBe(true);
      expect(fc!.rainProbPct).toBeGreaterThanOrEqual(0);
      expect(fc!.rainProbPct).toBeLessThanOrEqual(100);
    }
  });
});