import hashlib
import math
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.backend.app import app

DEMO = "/api/grands-prix/gp_21"


class PitWallApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = cls.enterClassContext(TestClient(app))

    def test_catalog_and_original_model(self):
        model = Path(__file__).resolve().parents[1] / "src/notebook/modelo/modelo.joblib"
        health = self.client.get("/api/health").json()
        self.assertEqual(health["sha256"], hashlib.sha256(model.read_bytes()).hexdigest())
        self.assertEqual(health["model"]["trainingYears"], [2022, 2023, 2024])
        catalog = self.client.get("/api/grands-prix").json()["gps"]
        self.assertEqual(len(catalog), 24)
        self.assertTrue(next(gp for gp in catalog if gp["id"] == "gp_21")["available"])

    def test_pace_matches_the_first_block_of_the_simulation(self):
        simulated = self.client.post(f"{DEMO}/simulations", json={"stops": []}).json()
        forecast = self.client.post(f"{DEMO}/predictions", json={"horizon": 10}).json()
        decision = forecast["decisionLap"]
        future = simulated["laps"][decision:decision + 10]
        self.assertEqual(len(future), 10)
        self.assertEqual([row["t"] for row in future], [row["lap_time_seconds"] for row in forecast["laps"]])
        self.assertTrue(any(row["method"] == "model" for row in forecast["laps"]))

    def test_simulates_and_distinguishes_several_plans(self):
        details = self.client.get(DEMO).json()
        self.assertGreater(len(details["initialResults"]), 3)
        race = details["race"]
        times = []
        for stops in (
            [{"lap": 32, "compound": "HARD"}],
            [{"lap": 24, "compound": "SOFT"}, {"lap": 47, "compound": "HARD"}],
            [{"lap": 24, "compound": "HARD"}, {"lap": 36, "compound": "MEDIUM"}, {"lap": 50, "compound": "SOFT"}],
        ):
            with self.subTest(stops=stops):
                response = self.client.post(f"{DEMO}/simulations", json={"stops": stops})
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertTrue(result["valid"])
                self.assertEqual(result["strategy"]["stops"], stops)
                rows = result["laps"]
                self.assertEqual(len(rows), race["meta"]["totalLaps"])
                self.assertAlmostEqual(result["totalSeconds"], sum(row["t"] for row in rows), places=3)
                self.assertEqual(len(result["stopDetails"]), len(stops))
                self.assertTrue(all(row["provenance"] == "observed" for row in rows[:race["meta"]["decisionLap"]]))
                for stop in stops:
                    pit_in, pit_out = rows[stop["lap"] - 1:stop["lap"] + 1]
                    self.assertEqual((pit_in["kind"], pit_out["kind"]), ("in", "out"))
                    self.assertEqual((pit_out["compound"], pit_out["age"]), (stop["compound"], 1))
                    self.assertEqual(pit_in["stint"] + 1, pit_out["stint"])
                    self.assertEqual(pit_out["provenance"], "hypothetical")
                times.append(result["totalSeconds"])
        self.assertEqual(len(set(times)), 3)

    def test_missing_observation_leaves_total_unavailable(self):
        response = self.client.post("/api/grands-prix/gp_01/simulations", json={"stops": []})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertIsNone(result["totalSeconds"])
        self.assertTrue(math.isfinite(result["predictedSeconds"]))
        self.assertTrue(any(row["t"] is None for row in result["laps"]))

    def test_validates_inputs_and_cors(self):
        for body in (
            {"stops": [{"lap": True, "compound": "HARD"}]},
            {"stops": [{"lap": 32, "compound": "UNKNOWN"}]},
            {"stops": [{"lap": 10, "compound": "HARD"}]},
            {"stops": [{"lap": 32, "compound": "HARD"}, {"lap": 32, "compound": "SOFT"}]},
            {"stops": [{"lap": 50, "compound": "HARD"}, {"lap": 24, "compound": "SOFT"}]},
            {"stops": [], "weather": "rain"},
        ):
            with self.subTest(body=body):
                self.assertEqual(self.client.post(f"{DEMO}/simulations", json=body).status_code, 422)
        for horizon in (0, 21, "10", 3.5):
            self.assertEqual(self.client.post(f"{DEMO}/predictions", json={"horizon": horizon}).status_code, 422)
        self.assertEqual(self.client.get("/api/grands-prix/gp_99").status_code, 404)
        preflight = self.client.options(f"{DEMO}/simulations", headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        })
        self.assertEqual(preflight.headers["Access-Control-Allow-Origin"], "http://localhost:5173")
