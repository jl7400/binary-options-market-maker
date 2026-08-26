"""Validates the closed-form pricer against brute-force Monte Carlo."""

from __future__ import annotations

import math
import random
import unittest

from binmm import ALPHA, BETA, RATE, BinaryContract, Leg, Pricer, PricingModel, random_params, simulate

TRIALS = 6000
MC_TOLERANCE = 0.025  # ~4 standard errors at 6000 trials


def monte_carlo(params, contract, values, trials, rng):
    hits = 0.0
    for _ in range(trials):
        state = dict(values)
        for _ in range(contract.days_to_expiry):
            state = params.advance(state, rng)
        hits += contract.payoff(state)
    return hits / trials


def sample_contracts(rng, values, count=6):
    out = []
    for i in range(count):
        days = rng.randint(1, 6)
        roll = rng.random()
        if roll < 0.3:
            legs = (Leg(RATE, 1.0),)
            strike = round(values[RATE] + rng.choice([-2, -1, 0, 1, 2]) * 0.25, 2)
        elif roll < 0.75:
            asset = rng.choice([ALPHA, BETA])
            legs = (Leg(asset, 1.0),)
            strike = round(values[asset] * math.exp(rng.uniform(-0.12, 0.12)), 2)
        else:
            legs = (Leg(ALPHA, 1.0), Leg(BETA, -1.0))
            strike = 0.0
        out.append(BinaryContract(legs, strike, days, i + 1))
    return out


class TestPricerAgainstMonteCarlo(unittest.TestCase):
    def test_matches_simulation(self):
        rng = random.Random(7)
        pricer = Pricer()
        errors = []

        for case in range(4):
            params = random_params(rng)
            world_rng = random.Random(1000 + case)
            history = simulate(params, {RATE: 2.0, ALPHA: 500.0, BETA: 600.0}, 150, world_rng)
            values = {a: s[-1] for a, s in history.items()}
            model = PricingModel.from_world(params)

            for contract in sample_contracts(rng, values):
                analytic = pricer.price(model, contract, values)
                mc = monte_carlo(params, contract, values, TRIALS, random.Random(case * 97 + contract.contract_id))
                errors.append(abs(analytic - mc))
                self.assertLess(
                    abs(analytic - mc),
                    MC_TOLERANCE,
                    f"{contract}: analytic={analytic:.4f} mc={mc:.4f}",
                )

        mean_error = sum(errors) / len(errors)
        self.assertLess(mean_error, 0.01, f"mean |error| = {mean_error:.4f}")


class TestPricerEdgeCases(unittest.TestCase):
    def setUp(self):
        self.pricer = Pricer()
        self.model = PricingModel.from_world(random_params(random.Random(3)))
        self.values = {RATE: 2.0, ALPHA: 500.0, BETA: 600.0}

    def test_prices_are_probabilities(self):
        rng = random.Random(11)
        for _ in range(500):
            assets = rng.sample([RATE, ALPHA, BETA], rng.choice([1, 1, 2]))
            legs = tuple(Leg(a, rng.choice([1.0, -1.0, 2.5])) for a in assets)
            contract = BinaryContract(legs, rng.choice([0.0, 1e6, -5.0, 3.0]), rng.choice([0, 1, 5, 60]))
            p = self.pricer.price(self.model, contract, self.values)
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)
            self.assertEqual(p, p)  # not NaN

    def test_expired_contract_is_deterministic(self):
        contract = BinaryContract((Leg(ALPHA, 1.0),), 400.0, 0)
        self.assertEqual(self.pricer.price(self.model, contract, self.values), 1.0)
        contract = BinaryContract((Leg(ALPHA, 1.0),), 600.0, 0)
        self.assertEqual(self.pricer.price(self.model, contract, self.values), 0.0)

    def test_deep_contracts_saturate(self):
        cheap = BinaryContract((Leg(ALPHA, 1.0),), 5000.0, 1)
        rich = BinaryContract((Leg(ALPHA, 1.0),), 5.0, 1)
        self.assertLess(self.pricer.price(self.model, cheap, self.values), 0.01)
        self.assertGreater(self.pricer.price(self.model, rich, self.values), 0.99)

    def test_rate_distribution_is_a_distribution(self):
        dist = self.pricer.rate_distribution(self.model.rate, 2.0, 5)
        self.assertAlmostEqual(sum(dist.values()), 1.0, places=9)
        self.assertTrue(all(level >= 0.0 for level in dist))

    def test_monotone_in_strike(self):
        prices = [
            self.pricer.price(self.model, BinaryContract((Leg(ALPHA, 1.0),), k, 3), self.values)
            for k in (300.0, 450.0, 500.0, 550.0, 700.0)
        ]
        self.assertEqual(prices, sorted(prices, reverse=True))


if __name__ == "__main__":
    unittest.main()
