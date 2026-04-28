import json
from math import ceil, floor
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


class Trader:
    """Round2-optimized strategy based on logs/319224.py.

    v3 changes (vs v2):
    - Decouple taker thresholds from inventory skew.
      Reason: inventory skew is useful for maker quoting, but it can cause taker logic to overpay
      early just to reach the target. Taker now uses the raw fair value (signal), while maker uses
      inventory-adjusted fair (risk control).
    - Add simple trend gating for PEPPER taker: avoid buying into strong downtrend and avoid
      selling into strong uptrend.
    """

    LIMITS = {
        "ASH_COATED_OSMIUM": 80,
        "INTARIAN_PEPPER_ROOT": 80,
    }

    PARAMS = {
        "ASH_COATED_OSMIUM": {
            "target": 0,
            "inv_skew": 0.14,
            "base_take_edge": 2.0,
            "base_quote_edge": 6.0,
            "max_quote": 10,
            "max_take": 6,
            "guard_band": 18,
            "imbalance_k": 8.0,
        },
        "INTARIAN_PEPPER_ROOT": {
            "target": 78,
            "inv_skew": 0.17,
            "base_take_edge": 2.0,
            "base_quote_edge": 5.0,
            "max_quote": 18,
            "max_take": 10,
            "guard_band": 16,
            "imbalance_k": 12.0,
            "trend_up": 0.35,
            "trend_down": -0.35,
            "offset_alpha": 0.08,
        },
    }

    def bid(self) -> int:
        return 21

    def run(self, state: TradingState):
        cache = self._load_cache(state.traderData)
        result: Dict[str, List[Order]] = {}

        for product, depth in state.order_depths.items():
            if product not in self.LIMITS:
                continue

            fair = self._estimate_fair(product, depth, state.timestamp, cache)
            trend = self._update_trend(product, fair, cache)
            cache["fair_values"][product] = fair

            position = int(state.position.get(product, 0))
            result[product] = self._trade_product(product, depth, fair, trend, position)

        trader_data = json.dumps(cache, separators=(",", ":"))
        return result, 0, trader_data

    def _load_cache(self, trader_data: str) -> Dict[str, Dict[str, float]]:
        if not trader_data:
            return {"fair_values": {}, "last_fair": {}, "fair_trend": {}, "time_offset": {}}

        try:
            cache = json.loads(trader_data)
        except json.JSONDecodeError:
            return {"fair_values": {}, "last_fair": {}, "fair_trend": {}, "time_offset": {}}

        if not isinstance(cache, dict):
            return {"fair_values": {}, "last_fair": {}, "fair_trend": {}, "time_offset": {}}

        fair_values = cache.get("fair_values") if isinstance(cache.get("fair_values"), dict) else {}
        last_fair = cache.get("last_fair") if isinstance(cache.get("last_fair"), dict) else {}
        fair_trend = cache.get("fair_trend") if isinstance(cache.get("fair_trend"), dict) else {}
        time_offset = cache.get("time_offset") if isinstance(cache.get("time_offset"), dict) else {}
        return {"fair_values": fair_values, "last_fair": last_fair, "fair_trend": fair_trend, "time_offset": time_offset}

    def _update_trend(self, product: str, fair: float, cache: Dict[str, Dict[str, float]]) -> float:
        previous_fair = cache["last_fair"].get(product)
        previous_trend = float(cache["fair_trend"].get(product, 0.0))

        if previous_fair is None:
            trend = previous_trend
        else:
            delta = fair - float(previous_fair)
            trend = 0.20 * delta + 0.80 * previous_trend

        cache["last_fair"][product] = fair
        cache["fair_trend"][product] = trend
        return trend

    def _spread_edges(self, base_take: float, base_quote: float, spread: Optional[int]) -> Tuple[float, float]:
        if spread is None:
            return base_take, base_quote

        quote_edge = max(base_quote, 0.35 * float(spread))
        take_edge = max(base_take, 0.55 * float(spread))
        return take_edge, quote_edge

    def _trade_product(
        self,
        product: str,
        depth: OrderDepth,
        fair: float,
        trend: float,
        position: int,
    ) -> List[Order]:
        params = self.PARAMS[product]
        limit = self.LIMITS[product]

        target = int(params["target"])
        inv_skew = float(params["inv_skew"])
        base_take_edge = float(params["base_take_edge"])
        base_quote_edge = float(params["base_quote_edge"])
        max_quote = int(params["max_quote"])
        max_take = int(params["max_take"])
        guard_band = int(params["guard_band"])

        asks = sorted((price, -volume) for price, volume in depth.sell_orders.items())
        bids = sorted(depth.buy_orders.items(), reverse=True)

        best_bid = int(bids[0][0]) if bids else None
        best_ask = int(asks[0][0]) if asks else None
        spread = (best_ask - best_bid) if (best_bid is not None and best_ask is not None) else None

        take_edge, quote_edge = self._spread_edges(base_take_edge, base_quote_edge, spread)

        # Trend-aware target tuning for PEPPER.
        allow_buy = True
        allow_sell = True
        if product == "INTARIAN_PEPPER_ROOT":
            up_th = float(params["trend_up"])
            dn_th = float(params["trend_down"])
            if trend >= up_th:
                target = 80
                quote_edge = max(3.0, quote_edge - 0.5)
                allow_sell = False
            elif trend <= dn_th:
                target = 65
                take_edge += 1.0
                quote_edge += 1.0
                allow_buy = False
            else:
                target = 78

        # Maker uses inventory-adjusted fair.
        adjusted_fair = fair - inv_skew * (position - target)

        orders: List[Order] = []
        working_position = position

        # -------- TAKER --------
        # PEPPER: taker uses raw fair (signal), not inventory-skewed fair.
        # ASH: keep inventory-aware taker to maintain the mean-reversion capture.
        taker_fair = fair if product == "INTARIAN_PEPPER_ROOT" else adjusted_fair

        if allow_buy:
            for ask_price, ask_volume in asks:
                if ask_price > taker_fair - take_edge:
                    break
                if working_position >= target + guard_band:
                    break

                buy_quantity = min(ask_volume, limit - working_position, max_take)
                if buy_quantity <= 0:
                    break

                orders.append(Order(product, int(ask_price), int(buy_quantity)))
                working_position += buy_quantity

        if allow_sell:
            for bid_price, bid_volume in bids:
                if bid_price < taker_fair + take_edge:
                    break
                if working_position <= target - guard_band:
                    break

                sell_quantity = min(bid_volume, limit + working_position, max_take)
                if sell_quantity <= 0:
                    break

                orders.append(Order(product, int(bid_price), -int(sell_quantity)))
                working_position -= sell_quantity

        # -------- MAKER --------
        buy_quote = floor(adjusted_fair - quote_edge)
        sell_quote = ceil(adjusted_fair + quote_edge)

        if best_bid is not None:
            buy_quote = max(buy_quote, best_bid + 1)
        if best_ask is not None:
            sell_quote = min(sell_quote, best_ask - 1)

        if best_ask is not None:
            buy_quote = min(buy_quote, best_ask - 1)
        if best_bid is not None:
            sell_quote = max(sell_quote, best_bid + 1)

        if buy_quote >= sell_quote:
            buy_quote = sell_quote - 1

        buy_capacity = min(max_quote, limit - working_position)
        sell_capacity = min(max_quote, limit + working_position)

        if working_position >= target + guard_band:
            buy_capacity = 0
        elif working_position <= target - guard_band:
            sell_capacity = 0

        if buy_capacity > 0:
            orders.append(Order(product, int(buy_quote), int(buy_capacity)))
        if sell_capacity > 0:
            orders.append(Order(product, int(sell_quote), -int(sell_capacity)))

        return orders

    def _estimate_fair(
        self,
        product: str,
        depth: OrderDepth,
        timestamp: int,
        cache: Dict[str, Dict[str, float]],
    ) -> float:
        best_bid, best_ask, bid_volume, ask_volume = self._top_of_book(depth)
        previous_fair = cache["fair_values"].get(product)

        mid: Optional[float] = None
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
            time_component = timestamp / 100.0
            raw_offset = mid - time_component

            alpha = float(self.PARAMS[product].get("offset_alpha", 0.08))
            prev = cache["time_offset"].get(product)
            if prev is None:
                offset = raw_offset
            else:
                offset = (1.0 - alpha) * float(prev) + alpha * raw_offset
            cache["time_offset"][product] = offset

            baseline = offset + time_component
            k = float(self.PARAMS[product]["imbalance_k"])
            return baseline + k * imbalance + 0.1

        anchor = 10000.0
        k = float(self.PARAMS[product]["imbalance_k"])
        return anchor - 0.02 * (mid - anchor) + k * imbalance

    def _top_of_book(
        self, depth: OrderDepth
    ) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]:
        best_bid = None
        best_ask = None
        bid_volume = None
        ask_volume = None

        if depth.buy_orders:
            best_bid = max(depth.buy_orders)
            bid_volume = int(depth.buy_orders[best_bid])

        if depth.sell_orders:
            best_ask = min(depth.sell_orders)
            ask_volume = -int(depth.sell_orders[best_ask])

        return best_bid, best_ask, bid_volume, ask_volume