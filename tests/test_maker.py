"""Invariants the market maker must never violate, plus estimator accuracy."""

from __future__ import annotations

import math
import random
import unittest

from binmm import (
    ALPHA,
    BETA,
    RATE,
    BinaryContract,
    Estimator,
    FillOrKill,
    Leg,
    MarketMaker,
    Pricer,
    PricingModel,
    Side,
    random_params,
    simulate,
)


def warm_maker(cash=20.0, days=150, seed=5):
    params = random_params(random.Random(seed))
    history = simulate(params, {RATE: 2.0, ALPHA: 500.0, BETA: 600.0}, days, random.Random(seed + 1))
    values = {a: s[-1] for a, s in history.items()}
    maker = MarketMaker(cash)
    maker.warm_up(history)
    maker.observe(values, [])
    return maker, params, values


class TestEstimator(unittest.TestCase):
    def test_recovers_prices_not_parameters(self):
        """Estimated model prices closely despite unidentifiable structural parameters."""
        rng = random.Random(11)
        pricer = Pricer()
        errors = []
        for case in range(5):
            params = random_params(rng)
            history = simulate(
                params, {RATE: 2.0, ALPHA: 500.0, BETA: 600.0}, 250, random.Random(200 + case)
            )
            values = {a: s[-1] for a, s in history.items()}
            fitted = Estimator().fit(history)
            truth = PricingModel.from_world(params)
            for i in range(6):
                asset = rng.choice([ALPHA, BETA])
                contract = BinaryContract(
                    (Leg(asset, 1.0),),
                    round(values[asset] * math.exp(rng.uniform(-0.1, 0.1)), 2),
                    rng.randint(1, 5),
                    i,
                )
                errors.append(
                    abs(
                        pricer.price(fitted, contract, values)
                        - pricer.price(truth, contract, values)
                    )
                )
        self.assertLess(sum(errors) / len(errors), 0.06)

    def test_handles_empty_and_short_history(self):
        self.assertIsNotNone(Estimator().fit({}))
        self.assertIsNotNone(Estimator().fit({RATE: [2.0], ALPHA: [1.0], BETA: [1.0]}))


class TestQuoteInvariants(unittest.TestCase):
    def test_quotes_are_always_valid(self):
        maker, _, _ = warm_maker()
        rng = random.Random(5)
        for state in (
            {RATE: 0.0, ALPHA: 1e-6, BETA: 1e12},
            {RATE: 25.0, ALPHA: 1e12, BETA: 1e-6},
            {},
        ):
            maker._values = state
            maker._clear_caches()
            for _ in range(400):
                assets = rng.sample([RATE, ALPHA, BETA], rng.choice([1, 1, 2]))
                contract = BinaryContract(
                    tuple(Leg(a, rng.choice([1.0, -1.0, 2.5, -0.3])) for a in assets),
                    rng.choice([0.0, 1e9, -5.0, 3.0]),
                    rng.choice([0, 1, 5, 60, 400]),
                    rng.randint(1, 50),
                )
                q = maker.quote(contract)
                self.assertGreaterEqual(q.bid, 0.0)
                self.assertLess(q.bid, q.ask)
                self.assertLessEqual(q.ask, 1.0)
                self.assertGreaterEqual(q.bid_size, 1)
                self.assertGreaterEqual(q.ask_size, 1)
                for price in (q.bid, q.ask):
                    self.assertLess(abs(round(price * 100) - price * 100), 1e-6)
                maker.respond_to_fok(
                    contract,
                    FillOrKill(
                        contract.contract_id,
                        rng.choice([Side.BUY, Side.SELL]),
                        round(rng.random(), 2),
                        rng.randint(1, 50),
                    ),
                )


class TestRiskAccounting(unittest.TestCase):
    def test_riskless_quotes_consume_no_margin(self):
        """A 0.00 bid and a 1.00 offer both have max loss zero."""
        maker, _, values = warm_maker(cash=10.0)
        cheap = BinaryContract((Leg(ALPHA, 1.0),), values[ALPHA] * 4, 1, 1)
        maker._live = [cheap]
        q = maker.quote(cheap)
        self.assertEqual(q.bid, 0.0)
        before = maker.cash
        maker.on_fill(cheap, 0.0, 500)
        self.assertAlmostEqual(maker.cash, before, places=9)

    def test_riskless_fills_do_not_skew_inventory(self):
        maker, _, values = warm_maker(cash=10.0)
        cheap = BinaryContract((Leg(ALPHA, 1.0),), values[ALPHA] * 4, 1, 1)
        maker.on_fill(cheap, 0.0, 500)
        self.assertEqual(maker._skew(1), 0.0)

    def test_margin_is_reserved_and_refunded(self):
        maker, _, values = warm_maker(cash=100.0)
        contract = BinaryContract((Leg(ALPHA, 1.0),), values[ALPHA] * 0.5, 1, 1)
        maker._live = [contract]
        maker.on_fill(contract, 0.40, 10)
        self.assertAlmostEqual(maker.cash, 96.0, places=6)  # 10 * 0.40 reserved
        maker.observe(values, [])  # contract gone -> settles in the money
        self.assertAlmostEqual(maker.cash, 106.0, places=6)  # 10 * 1.0 credited

    def test_short_reserves_the_complement(self):
        maker, _, values = warm_maker(cash=100.0)
        contract = BinaryContract((Leg(ALPHA, 1.0),), values[ALPHA] * 0.5, 1, 1)
        maker.on_fill(contract, 0.40, -10)
        self.assertAlmostEqual(maker.cash, 94.0, places=6)  # 10 * (1 - 0.40)

    def test_drawdown_brake_is_convex(self):
        maker, _, _ = warm_maker(cash=40.0)
        maker._balance = 20.0
        self.assertAlmostEqual(maker._capital_scale(), 0.25, places=6)
        maker._balance = 8.0
        self.assertAlmostEqual(maker._capital_scale(), 0.04, places=6)


if __name__ == "__main__":
    unittest.main()
