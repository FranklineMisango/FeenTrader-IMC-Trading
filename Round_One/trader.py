from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from dataclasses import dataclass, field
from math import ceil, floor
from typing import Dict, List, Tuple

try:
    from datamodel import Order, OrderDepth, TradingState  # type: ignore[import-not-found]
except Exception:
    # Local fallback so this file stays fully runnable by itself.
    @dataclass
    class Order:
        symbol: str
        price: int
        quantity: int

    @dataclass
    class OrderDepth:
        buy_orders: Dict[int, int] = field(default_factory=dict)
        sell_orders: Dict[int, int] = field(default_factory=dict)

    @dataclass
    class TradingState:
        traderData: str
        timestamp: int
        order_depths: Dict[str, OrderDepth]
        position: Dict[str, int]


class Trader:
    LIMITS = {
        "ASH_COATED_OSMIUM": 80,
        "INTARIAN_PEPPER_ROOT": 80,
    }

    PARAMS = {
        "ASH_COATED_OSMIUM": {
            "target": 0,
            "inv_skew": 0.15,
            "take_edge": 0.5,
            "quote_edge": 2.0,
            "max_quote": 20,
            "inv_skew_power": 1.5,
        },
        "INTARIAN_PEPPER_ROOT": {
            "target": 92,
            "inv_skew": 0.22,
            "take_edge": 0.5,
            "quote_edge": 2.0,
            "max_quote": 18,
            "inv_skew_power": 1.5,
        },
    }

    def run(self, state: TradingState):
        cache = self._load_cache(state.traderData)
        result: Dict[str, List[Order]] = {}

        for product, depth in state.order_depths.items():
            if product not in self.LIMITS:
                continue

            fair = self._estimate_fair(product, depth, state.timestamp, cache)
            cache["fair_values"][product] = fair
            position = state.position.get(product, 0)
            orders = self._trade_product(product, depth, fair, position)
            result[product] = orders

        trader_data = json.dumps(cache, separators=(",", ":"))
        return result, 0, trader_data

    def _load_cache(self, trader_data: str) -> Dict[str, Dict[str, float]]:
        if not trader_data:
            return {"fair_values": {}}

        try:
            cache = json.loads(trader_data)
        except json.JSONDecodeError:
            return {"fair_values": {}}

        if not isinstance(cache, dict):
            return {"fair_values": {}}

        fair_values = cache.get("fair_values")
        if not isinstance(fair_values, dict):
            fair_values = {}

        return {"fair_values": fair_values}

    def _trade_product(
        self,
        product: str,
        depth: OrderDepth,
        fair: float,
        position: int,
    ) -> List[Order]:
        params = self.PARAMS[product]
        limit = self.LIMITS[product]
        target = params["target"]
        inv_skew = params["inv_skew"]
        inv_skew_power = params.get("inv_skew_power", 1.0)
        take_edge = params["take_edge"]
        quote_edge = params["quote_edge"]
        max_quote = params["max_quote"]

        # Quadratic inventory penalty: more aggressive position correction
        pos_diff = position - target
        adjusted_fair = fair - inv_skew * (abs(pos_diff) ** inv_skew_power) * (1 if pos_diff >= 0 else -1)
        
        orders: List[Order] = []

        asks = sorted((price, -volume) for price, volume in depth.sell_orders.items())
        bids = sorted(depth.buy_orders.items(), reverse=True)

        working_position = position

        # Aggressive taker: buy at ask if mispriced
        for ask_price, ask_volume in asks:
            if ask_price > adjusted_fair - take_edge:
                break

            buy_quantity = min(ask_volume, limit - working_position)
            if buy_quantity <= 0:
                break

            orders.append(Order(product, ask_price, buy_quantity))
            working_position += buy_quantity

        # Aggressive taker: sell at bid if mispriced
        for bid_price, bid_volume in bids:
            if bid_price < adjusted_fair + take_edge:
                break

            sell_quantity = min(bid_volume, limit + working_position)
            if sell_quantity <= 0:
                break

            orders.append(Order(product, bid_price, -sell_quantity))
            working_position -= sell_quantity

        best_bid = bids[0][0] if bids else None
        best_ask = asks[0][0] if asks else None

        # Position-aware quote spreads: widen when inventory is extreme
        position_urgency = abs(pos_diff) / float(limit) if limit > 0 else 0.0
        effective_quote_edge = quote_edge + 2.0 * position_urgency

        buy_quote = floor(adjusted_fair - effective_quote_edge)
        sell_quote = ceil(adjusted_fair + effective_quote_edge)

        if best_bid is not None:
            buy_quote = min(buy_quote, best_bid + 1)
        if best_ask is not None:
            sell_quote = max(sell_quote, best_ask - 1)

        if buy_quote >= sell_quote:
            buy_quote = sell_quote - 1

        buy_capacity = min(max_quote, limit - working_position)
        sell_capacity = min(max_quote, limit + working_position)

        if buy_capacity > 0:
            orders.append(Order(product, buy_quote, buy_capacity))
        if sell_capacity > 0:
            orders.append(Order(product, sell_quote, -sell_capacity))

        return self._enforce_order_limits(product, position, orders)

    def _enforce_order_limits(
        self, product: str, position: int, orders: List[Order]
    ) -> List[Order]:
        limit = self.LIMITS[product]
        buy_budget = max(0, limit - position)
        sell_budget = max(0, limit + position)

        used_buy = 0
        used_sell = 0
        safe_orders: List[Order] = []

        for order in orders:
            qty = order.quantity
            if qty > 0:
                remaining = buy_budget - used_buy
                if remaining <= 0:
                    continue
                safe_qty = min(qty, remaining)
                if safe_qty > 0:
                    safe_orders.append(Order(order.symbol, order.price, safe_qty))
                    used_buy += safe_qty
            elif qty < 0:
                remaining = sell_budget - used_sell
                if remaining <= 0:
                    continue
                safe_qty = min(-qty, remaining)
                if safe_qty > 0:
                    safe_orders.append(Order(order.symbol, order.price, -safe_qty))
                    used_sell += safe_qty

        return safe_orders

    def _estimate_fair(
        self,
        product: str,
        depth: OrderDepth,
        timestamp: int,
        cache: Dict[str, Dict[str, float]],
    ) -> float:
        best_bid, best_ask, bid_volume, ask_volume = self._top_of_book(depth)
        previous_fair = cache["fair_values"].get(product)

        mid = None
        if best_bid is not None and best_ask is not None:
            mid = 0.5 * (best_bid + best_ask)
        elif previous_fair is not None:
            mid = float(previous_fair)
        elif best_bid is not None:
            mid = float(best_bid)
        elif best_ask is not None:
            mid = float(best_ask)

        if mid is None:
            return float(previous_fair) if previous_fair is not None else 10000.0

        imbalance = 0.0
        if bid_volume is not None and ask_volume is not None and bid_volume + ask_volume > 0:
            imbalance = (bid_volume - ask_volume) / (bid_volume + ask_volume)

        if product == "INTARIAN_PEPPER_ROOT":
            time_component = timestamp / 1000.0
            offset_bucket = round((mid - time_component) / 1000.0) * 1000.0
            baseline = offset_bucket + time_component
            return baseline + 13.0 * imbalance + 0.1

        anchor = 10000.0
        return anchor - 0.02 * (mid - anchor) + 10.0 * imbalance

    def _top_of_book(
        self, depth: OrderDepth
    ) -> Tuple[int | None, int | None, int | None, int | None]:
        best_bid = None
        best_ask = None
        bid_volume = None
        ask_volume = None

        if depth.buy_orders:
            best_bid = max(depth.buy_orders)
            bid_volume = depth.buy_orders[best_bid]

        if depth.sell_orders:
            best_ask = min(depth.sell_orders)
            ask_volume = -depth.sell_orders[best_ask]

        return best_bid, best_ask, bid_volume, ask_volume


def _to_opt_int(raw: str) -> int | None:
    raw = (raw or "").strip()
    if raw == "":
        return None
    return int(float(raw))


def _load_snapshots(data_dir: str) -> Dict[Tuple[int, int], Dict[str, Tuple[OrderDepth, float]]]:
    products = {"ASH_COATED_OSMIUM", "INTARIAN_PEPPER_ROOT"}
    grouped: Dict[Tuple[int, int], Dict[str, Tuple[OrderDepth, float]]] = {}

    for path in sorted(glob.glob(os.path.join(data_dir, "prices_round_1_day_*.csv"))):
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=";")
            for r in reader:
                product = (r.get("product") or "").strip()
                if product not in products:
                    continue

                mid_raw = (r.get("mid_price") or "").strip()
                if mid_raw == "":
                    continue
                mid = float(mid_raw)
                if mid <= 0:
                    continue

                bids: Dict[int, int] = {}
                asks: Dict[int, int] = {}
                for lvl in (1, 2, 3):
                    bp = _to_opt_int(r.get(f"bid_price_{lvl}", ""))
                    bv = _to_opt_int(r.get(f"bid_volume_{lvl}", ""))
                    ap = _to_opt_int(r.get(f"ask_price_{lvl}", ""))
                    av = _to_opt_int(r.get(f"ask_volume_{lvl}", ""))
                    if bp is not None and bv is not None and bv > 0:
                        bids[bp] = bids.get(bp, 0) + bv
                    if ap is not None and av is not None and av > 0:
                        asks[ap] = asks.get(ap, 0) - av

                day = int(r["day"])
                ts = int(r["timestamp"])
                grouped.setdefault((day, ts), {})[product] = (OrderDepth(bids, asks), mid)

    return grouped


def _execute_orders(
    state_depths: Dict[str, OrderDepth],
    generated_orders: Dict[str, List[Order]],
    positions: Dict[str, int],
    cash: float,
) -> Tuple[float, int, int]:
    fill_count = 0
    fill_volume = 0

    for product, orders in generated_orders.items():
        depth = state_depths.get(product)
        if depth is None:
            continue

        for order in orders:
            qty = order.quantity
            if qty > 0:
                remaining = qty
                for ask_px in sorted(depth.sell_orders.keys()):
                    if ask_px > order.price or remaining <= 0:
                        break
                    avail = -depth.sell_orders[ask_px]
                    if avail <= 0:
                        continue
                    trade_qty = min(remaining, avail)
                    remaining -= trade_qty
                    depth.sell_orders[ask_px] += trade_qty
                    cash -= trade_qty * ask_px
                    positions[product] = positions.get(product, 0) + trade_qty
                    fill_count += 1
                    fill_volume += trade_qty
            elif qty < 0:
                remaining = -qty
                for bid_px in sorted(depth.buy_orders.keys(), reverse=True):
                    if bid_px < order.price or remaining <= 0:
                        break
                    avail = depth.buy_orders[bid_px]
                    if avail <= 0:
                        continue
                    trade_qty = min(remaining, avail)
                    remaining -= trade_qty
                    depth.buy_orders[bid_px] -= trade_qty
                    cash += trade_qty * bid_px
                    positions[product] = positions.get(product, 0) - trade_qty
                    fill_count += 1
                    fill_volume += trade_qty

    return cash, fill_count, fill_volume


def simulate(data_dir: str) -> Dict[str, object]:
    grouped = _load_snapshots(data_dir)
    keys = sorted(grouped.keys())

    trader = Trader()
    trader_data = ""
    positions: Dict[str, int] = {
        "ASH_COATED_OSMIUM": 0,
        "INTARIAN_PEPPER_ROOT": 0,
    }
    cash = 0.0
    fills = 0
    filled_volume = 0
    last_mid: Dict[str, float] = {}

    for day, ts in keys:
        entries = grouped[(day, ts)]
        state_depths = {p: x[0] for p, x in entries.items()}
        for p, (_, mid) in entries.items():
            last_mid[p] = mid

        state = TradingState(
            traderData=trader_data,
            timestamp=day * 1_000_000 + ts,
            order_depths=state_depths,
            position=dict(positions),
        )

        generated_orders, _conversions, trader_data = trader.run(state)
        cash, c_fills, c_vol = _execute_orders(state_depths, generated_orders, positions, cash)
        fills += c_fills
        filled_volume += c_vol

    mtm = cash
    for product, pos in positions.items():
        mtm += pos * last_mid.get(product, 0.0)

    return {
        "data_dir": data_dir,
        "steps": len(keys),
        "fills": fills,
        "filled_volume": filled_volume,
        "cash": cash,
        "final_positions": positions,
        "last_mid": last_mid,
        "mtm_pnl": mtm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-file IMC trader + local simulator")
    parser.add_argument("--simulate", action="store_true", help="Run local replay simulation")
    parser.add_argument("--data-dir", default="Data", help="Directory containing prices_round_1_day_*.csv")
    args = parser.parse_args()

    if args.simulate:
        print(json.dumps(simulate(args.data_dir), indent=2, sort_keys=True))
    else:
        print("Trader class loaded. Use --simulate for local replay.")


if __name__ == "__main__":
    main()
