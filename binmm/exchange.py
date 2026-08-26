"""RFQ / fill-or-kill exchange simulator with baseline market makers."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .contracts import ALPHA, BETA, RATE, BinaryContract, FillOrKill, Leg, Quote, Side, max_loss, expiry_credit
from .maker import MarketMaker
from .pricing import Pricer, PricingModel
from .world import WorldParams, simulate


class FixedWidthMaker:
    """Baseline: quotes a constant width around a known fair value."""

    def __init__(self, width: float, cash: float, clip: int = 25) -> None:
        self.name = f"FixedWidth {width:g}"
        self.width = width
        self.cash = cash
        self.start = cash
        self.clip = clip
        self.open: dict[int, list[tuple[int, float]]] = {}

    def quote(self, fair: float) -> Quote:
        bid = max(0.0, round(fair - self.width / 2, 2))
        ask = min(1.0, round(fair + self.width / 2, 2))
        if bid >= ask:
            bid, ask = max(0.0, ask - 0.01), min(1.0, bid + 0.01)
        return Quote(bid, self.clip, ask, self.clip)

    def accepts(self, fair: float, order: FillOrKill) -> bool:
        q = self.quote(fair)
        good = order.price >= q.ask if order.side is Side.BUY else order.price <= q.bid
        return good and order.size * max_loss(
            order.size if order.side is Side.SELL else -order.size, order.price
        ) <= max(self.cash, 0.0) * 0.5

    def fill(self, contract: BinaryContract, size: int, price: float) -> None:
        self.cash -= max_loss(size, price)
        self.open.setdefault(contract.contract_id, []).append((size, price))

    def settle(self, contract: BinaryContract, values: dict[int, float]) -> None:
        payoff = contract.payoff(values)
        for size, _ in self.open.pop(contract.contract_id, []):
            self.cash += expiry_credit(size, payoff)


@dataclass
class SessionResult:
    pnl: float
    bankrupt: bool
    rival_pnl: dict[str, float] = field(default_factory=dict)

    @property
    def rank(self) -> int:
        return 1 + sum(1 for v in self.rival_pnl.values() if v > self.pnl)


def random_contracts(
    rng: random.Random, values: dict[int, float], next_id: int, count: int
) -> tuple[list[BinaryContract], int]:
    out: list[BinaryContract] = []
    for _ in range(count):
        days = rng.randint(1, 5)
        roll = rng.random()
        if roll < 0.30:
            legs = (Leg(RATE, 1.0),)
            strike = round(values[RATE] + rng.choice([-1, 0, 1]) * 0.25, 2)
        elif roll < 0.80:
            asset = rng.choice([ALPHA, BETA])
            legs = (Leg(asset, 1.0),)
            strike = round(values[asset] * math.exp(rng.uniform(-0.10, 0.10)), 2)
        else:
            legs = (Leg(ALPHA, 1.0), Leg(BETA, -1.0))
            strike = 0.0
        out.append(BinaryContract(legs, strike, days, next_id))
        next_id += 1
    return out, next_id


def run_session(
    params: WorldParams,
    cash: float,
    rival_widths: list[float],
    seed: int,
    days: int = 40,
    warm_up_days: int = 90,
    informed_fraction: float = 0.35,
    start: dict[int, float] | None = None,
) -> SessionResult:
    """Run one trading session and return the maker's PnL and rank."""
    rng = random.Random(seed)
    world_rng = random.Random(seed + 1)
    values = dict(start or {RATE: 2.0, ALPHA: 500.0, BETA: 600.0})

    history = simulate(params, values, warm_up_days, world_rng)
    values = {a: s[-1] for a, s in history.items()}

    maker = MarketMaker(cash, name="MarketMaker")
    maker.warm_up(history)
    maker.observe(values, [])

    truth = PricingModel.from_world(params)
    oracle = Pricer()

    rivals = [FixedWidthMaker(w, cash) for w in rival_widths]
    cash_balance = cash
    realised = 0.0
    live: list[BinaryContract] = []
    open_positions: dict[int, list[tuple[int, float]]] = {}
    next_id = 1

    for _ in range(days):
        fresh, next_id = random_contracts(rng, values, next_id, rng.randint(3, 6))
        live.extend(fresh)
        maker.observe(values, live)

        for contract in live:
            fair = oracle.price(truth, contract, values)

            def book(size: int, price: float) -> None:
                nonlocal cash_balance, realised
                cash_balance -= max_loss(size, price)
                realised -= size * price
                open_positions.setdefault(contract.contract_id, []).append((size, price))
                maker.on_fill(contract, price, size)

            if rng.random() < 0.5:
                wanted = rng.randint(1, 20)
                buying = fair > 0.5 if rng.random() < informed_fraction else rng.random() < 0.5
                q = maker.quote(contract)
                book_entries: list[tuple[float, int, object]] = [
                    ((q.ask if buying else q.bid), (q.ask_size if buying else q.bid_size), None)
                ]
                for rival in rivals:
                    rq = rival.quote(fair)
                    book_entries.append(
                        ((rq.ask if buying else rq.bid), (rq.ask_size if buying else rq.bid_size), rival)
                    )
                book_entries.sort(key=lambda e: e[0] if buying else -e[0])
                for price, avail, who in book_entries:
                    if wanted <= 0:
                        break
                    take = min(wanted, avail)
                    wanted -= take
                    size = -take if buying else take
                    if who is None:
                        book(size, price)
                    else:
                        who.fill(contract, size, price)

            if rng.random() < 0.3:
                side = rng.choice([Side.BUY, Side.SELL])
                price = round(min(max(fair + rng.uniform(-0.08, 0.08), 0.01), 0.99), 2)
                order = FillOrKill(contract.contract_id, side, price, rng.randint(1, 15))
                takers = [None] if maker.respond_to_fok(contract, order) else []
                takers += [r for r in rivals if r.accepts(fair, order)]
                if takers:
                    share = max(1, order.size // len(takers))
                    for who in takers:
                        size = -share if side is Side.BUY else share
                        if who is None:
                            book(size, price)
                        else:
                            who.fill(contract, size, price)

        values = params.advance(values, world_rng)
        aged = [c.age_one_day() for c in live]
        expired = [c for c in aged if c.days_to_expiry == 0]
        live = [c for c in aged if c.days_to_expiry > 0]

        for contract in expired:
            payoff = contract.payoff(values)
            for size, _ in open_positions.pop(contract.contract_id, []):
                cash_balance += expiry_credit(size, payoff)
                realised += size * payoff
            for rival in rivals:
                rival.settle(contract, values)

        if cash_balance < 0:
            return SessionResult(realised, True, {r.name: r.cash - r.start for r in rivals})

    maker.observe(values, live)
    return SessionResult(realised, False, {r.name: r.cash - r.start for r in rivals})
