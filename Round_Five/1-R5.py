import json
from math import ceil, floor
from typing import Dict, List, Optional, Tuple

try:
    from datamodel import Order, OrderDepth, TradingState  # type: ignore[import-not-found]
except Exception:
    from dataclasses import dataclass, field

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
    # Conservative: trade only 8 core trending products with minimal size
    LONGS = {
        "PEBBLES_XL": 6,       # drift +6068 (increased target)
        "OXYGEN_SHAKE_GARLIC": 4,  # drift +3886 (increased target)
        "MICROCHIP_SQUARE": 6,     # drift +3633 (increased target)
        "GALAXY_SOUNDS_BLACK_HOLES": 6,  # drift +3457 (increased target)
        "PANEL_2X4": 2,  # drift +2353 (increased target)
    }

    SHORTS = {
        "MICROCHIP_OVAL": 2,   # drift -4481
        "PEBBLES_XS": 2,       # drift -3962
        "UV_VISOR_AMBER": 2,   # drift -2870
        "ROBOT_IRONING": 2,    # drift -2170
    }

    ALL_PRODUCTS = set(LONGS.keys()) | set(SHORTS.keys())

    def __init__(self):
        try:
            _os = __import__("os")
            self.size_mult = max(1, int(_os.environ.get("ORDER_SCALE", "1")))
            self.target_mult = max(1, int(_os.environ.get("TARGET_SCALE", str(self.size_mult))))
        except Exception:
            self.size_mult = 1
            self.target_mult = 1

    def run(self, state: TradingState):
        cache = self._load_cache(state.traderData)
        result: Dict[str, List[Order]] = {}

        for product in self.ALL_PRODUCTS:
            if product not in state.order_depths:
                continue

            depth = state.order_depths[product]
            mid = self._mid(depth)
            if mid is None:
                continue

            position = int(state.position.get(product, 0))
            bids, asks = self._book(depth)
            best_bid = bids[0][0] if bids else None
            best_ask = asks[0][0] if asks else None

            orders: List[Order] = []

            cache_entry = cache.setdefault(product, {})
            prev_sma = cache_entry.get("sma", mid)
            new_sma = 0.12 * mid + 0.88 * prev_sma
            cache_entry["sma"] = new_sma
            sma_trend = new_sma - prev_sma

            if product in self.LONGS:
                target = int(self.LONGS[product] * self.target_mult)
                if position < target and best_ask is not None:
                    orders.append(Order(product, int(best_ask), int(self.size_mult)))
                elif position > target and best_bid is not None:
                    orders.append(Order(product, int(best_bid), -int(self.size_mult)))
            elif product in self.SHORTS:
                target = -int(self.SHORTS[product] * self.target_mult)
                if position > target and best_bid is not None:
                    orders.append(Order(product, int(best_bid), -int(self.size_mult)))
                elif position < target and best_ask is not None:
                    orders.append(Order(product, int(best_ask), int(self.size_mult)))

            result[product] = orders

        return result, 0, json.dumps(cache, separators=(",", ":"))

    def _load_cache(self, trader_data: str) -> Dict[str, Dict[str, float]]:
        if not trader_data:
            return {}
        try:
            return json.loads(trader_data)
        except json.JSONDecodeError:
            return {}

    def _sma(self, cache: Dict[str, float], value: float, alpha: float) -> float:
        current = cache.get("sma", value)
        new_sma = alpha * value + (1.0 - alpha) * current
        cache["sma"] = new_sma
        return new_sma

    @staticmethod
    def _mid(depth: Optional[OrderDepth]) -> Optional[float]:
        if depth is None:
            return None
        if depth.buy_orders and depth.sell_orders:
            return 0.5 * (max(depth.buy_orders) + min(depth.sell_orders))
        if depth.buy_orders:
            return float(max(depth.buy_orders))
        if depth.sell_orders:
            return float(min(depth.sell_orders))
        return None

    @staticmethod
    def _book(depth: OrderDepth) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        bids = sorted(((int(p), int(v)) for p, v in depth.buy_orders.items()), reverse=True)
        asks = sorted(((int(p), -int(v)) for p, v in depth.sell_orders.items()))
        return bids, asks