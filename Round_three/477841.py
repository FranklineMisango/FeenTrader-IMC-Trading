import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


# Round 3 — "Gloves Off" trader v2.
# Goals over the previous version (392674):
#   * Use the actual position limits from the wiki (200 / 200 / 300).
#   * Be the front of queue: improve over level 1 by 1 tick when the spread
#     gives us room, instead of sitting behind the existing best quote.
#   * Trade VELVETFRUIT_EXTRACT (the prior version produced 0 PnL on it).
#   * Make the deep-ITM vouchers VEV_4000 / VEV_4500 — they have spread ~16-21
#     and behave like the underlying.
class Trader:
    POSITION_LIMITS = {
        "HYDROGEL_PACK": 200,
        "VELVETFRUIT_EXTRACT": 200,
        "VEV_4000": 300,
        "VEV_4500": 300,
        "VEV_5000": 300,
        "VEV_5100": 300,
        "VEV_5200": 300,
        "VEV_5300": 300,
        "VEV_5400": 300,
        "VEV_5500": 300,
        "VEV_6000": 300,
        "VEV_6500": 300,
    }

    STRIKES = {
        "VEV_4000": 4000, "VEV_4500": 4500, "VEV_5000": 5000,
        "VEV_5100": 5100, "VEV_5200": 5200, "VEV_5300": 5300,
        "VEV_5400": 5400, "VEV_5500": 5500, "VEV_6000": 6000,
        "VEV_6500": 6500,
    }

    # Quadratic IV surface fitted to the historical 3-day data.
    # iv = a + b * m + c * m * m  where  m = ln(K/S) / sqrt(TTE)
    IV_SURFACE = (0.01297, 0.01101, 0.80865)

    # Empirical offset: market mid - BS-surface fair.
    # Computed from day 0 historical data.  Adding this to the BS fair gives
    # the centered fair value for the OTM voucher market.
    SURFACE_OFFSET = {
        5000: 3.5,
        5100: 8.4,
        5200: 10.9,
        5300: 10.4,
        5400: 4.5,
        5500: 3.8,
    }

    def run(self, state: TradingState):
        cache = self._load_cache(state.traderData)
        result: Dict[str, List[Order]] = {}

        velvet_mid = self._mid(state.order_depths.get("VELVETFRUIT_EXTRACT"))
        if velvet_mid is None:
            velvet_mid = float(cache["fair"].get("VELVETFRUIT_EXTRACT", 5250.0))
        cache["fair"]["VELVETFRUIT_EXTRACT"] = velvet_mid

        # Smoothed HYDROGEL mid — adapts to slow drift away from 9990.
        hyd_mid = self._mid(state.order_depths.get("HYDROGEL_PACK"))
        if hyd_mid is None:
            hyd_mid = float(cache["fair"].get("HYDROGEL_PACK", 9990.0))
        hyd_fair = self._smooth_fair("HYDROGEL_PACK", hyd_mid, cache, alpha=0.2)
        # Anchor to 9990 so the smoothed value cannot drift too far.
        hyd_fair = 0.7 * hyd_fair + 0.3 * 9990.0

        for product, depth in state.order_depths.items():
            position = int(state.position.get(product, 0))
            limit = self.POSITION_LIMITS.get(product, 80)

            if product == "HYDROGEL_PACK":
                # Tuned by 3-day local backtest sweep (best: 154,516).
                result[product] = self._trade_stable(
                    product, depth, fair=hyd_fair, position=position, limit=limit,
                    take_edge=8.0, quote_offset=1, max_take=60, max_quote=30,
                    inv_skew=0.04,
                )
            elif product == "VELVETFRUIT_EXTRACT":
                fair = self._smooth_fair(product, velvet_mid, cache, alpha=0.20)
                result[product] = self._trade_stable(
                    product, depth, fair=fair, position=position, limit=limit,
                    take_edge=1.5, quote_offset=1, max_take=30, max_quote=25,
                    inv_skew=0.06,
                )
            elif product in self.STRIKES:
                strike = self.STRIKES[product]
                if strike >= 6000:
                    continue
                if strike <= 4500:
                    # Deep ITM: tilt fair slightly above intrinsic to capture
                    # the small positive time premium that comes through the
                    # wide quote spread.
                    fair = max(0.0, velvet_mid - strike) + 11.0
                    result[product] = self._trade_stable(
                        product, depth, fair=fair, position=position, limit=limit,
                        take_edge=2.0, quote_offset=1, max_take=30, max_quote=20,
                        inv_skew=0.04,
                    )
                else:
                    # OTM (5000-5500): BS surface + empirical offset is the fair.
                    # Adding the empirical surface offset keeps the algorithm
                    # from systematically shorting "rich" books that never revert.
                    tte = max(0.25, 7.0 - self._infer_day(state.timestamp))
                    iv = self._surface_iv(velvet_mid, strike, tte)
                    bs = self._call_price(velvet_mid, strike, tte, iv)
                    fair = bs + self.SURFACE_OFFSET.get(strike, 0.0)
                    result[product] = self._trade_voucher_otm(
                        product, depth, fair=fair, position=position, limit=limit,
                    )

        return result, 0, json.dumps(cache, separators=(",", ":"))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _load_cache(self, trader_data: str) -> Dict[str, Dict[str, float]]:
        if not trader_data:
            return {"fair": {}}
        try:
            cache = json.loads(trader_data)
        except json.JSONDecodeError:
            return {"fair": {}}
        if not isinstance(cache, dict):
            return {"fair": {}}
        fair = cache.get("fair") if isinstance(cache.get("fair"), dict) else {}
        return {"fair": fair}

    def _smooth_fair(self, product, current, cache, alpha):
        previous = cache["fair"].get(product)
        if previous is None:
            fair = current
        else:
            fair = alpha * current + (1.0 - alpha) * float(previous)
        cache["fair"][product] = fair
        return fair

    # ------------------------------------------------------------------
    # Stable market maker.
    # take_edge      — take liquidity if book is at least this far from fair
    # quote_offset   — improve over level 1 by this many ticks (typically 1)
    # max_take       — per-side cap on take volume per tick
    # max_quote      — per-side cap on resting quote size
    # inv_skew       — fair shift per unit of inventory (long → fair drops, sell quote tightens)
    # ------------------------------------------------------------------
    def _trade_stable(self, product, depth, fair, position, limit,
                      take_edge, quote_offset, max_take, max_quote, inv_skew):
        adjusted = fair - inv_skew * position
        bids, asks = self._book(depth)
        orders: List[Order] = []
        working = position

        # Take asks below adjusted-take_edge
        for ask_price, ask_volume in asks:
            if ask_price > adjusted - take_edge:
                break
            qty = min(ask_volume, limit - working, max_take)
            if qty <= 0:
                break
            orders.append(Order(product, int(ask_price), int(qty)))
            working += qty

        # Take bids above adjusted+take_edge
        for bid_price, bid_volume in bids:
            if bid_price < adjusted + take_edge:
                break
            qty = min(bid_volume, limit + working, max_take)
            if qty <= 0:
                break
            orders.append(Order(product, int(bid_price), -int(qty)))
            working -= qty

        # Quote one tick inside best level when there is room.
        best_bid = bids[0][0] if bids else None
        best_ask = asks[0][0] if asks else None
        buy_quote = None
        sell_quote = None

        if best_bid is not None and best_ask is not None:
            if best_ask - best_bid >= 2 + 2 * quote_offset:
                # Enough room to improve both sides.
                buy_quote = best_bid + quote_offset
                sell_quote = best_ask - quote_offset
            else:
                # Tight book — sit at level 1.
                buy_quote = best_bid
                sell_quote = best_ask
            # Never quote on the wrong side of fair after inventory skew.
            buy_quote = min(buy_quote, math.floor(adjusted - 0.5))
            sell_quote = max(sell_quote, math.ceil(adjusted + 0.5))
            if buy_quote >= sell_quote:
                # Pinch by inventory — drop one side.
                if position > 0:
                    buy_quote = None
                else:
                    sell_quote = None

        buy_qty = min(max_quote, limit - working) if buy_quote is not None else 0
        sell_qty = min(max_quote, limit + working) if sell_quote is not None else 0

        # Soft cap when very long / short — do not add the same side.
        soft_cap = int(0.85 * limit)
        if working > soft_cap:
            buy_qty = 0
        elif working < -soft_cap:
            sell_qty = 0

        if buy_qty > 0 and buy_quote is not None and buy_quote > 0:
            orders.append(Order(product, int(buy_quote), int(buy_qty)))
        if sell_qty > 0 and sell_quote is not None and sell_quote > 0:
            orders.append(Order(product, int(sell_quote), -int(sell_qty)))
        return orders

    # ------------------------------------------------------------------
    # OTM voucher market maker. Fair = BS_fair + empirical surface_offset.
    # ------------------------------------------------------------------
    def _trade_voucher_otm(self, product, depth, fair, position, limit):
        strike = self.STRIKES[product]
        soft_limit = min(limit, 120)
        if strike == 5400:
            take_edge, quote_offset = 1.5, 1
            max_take, max_quote = 18, 14
        elif strike in (5200, 5300):
            take_edge, quote_offset = 1.5, 1
            max_take, max_quote = 22, 16
        elif strike in (5000, 5100):
            take_edge, quote_offset = 1.5, 1
            max_take, max_quote = 22, 16
        else:
            take_edge, quote_offset = 1.0, 1
            max_take, max_quote = 14, 10
        inv_skew = 0.05

        return self._trade_stable(
            product, depth, fair=fair, position=position, limit=soft_limit,
            take_edge=take_edge, quote_offset=quote_offset,
            max_take=max_take, max_quote=max_quote, inv_skew=inv_skew,
        )

    def _itm_time_value(self, spot, strike):
        # Empirical: the deep-ITM vouchers sit ~5-8 above intrinsic.
        return 7.5

    def _surface_iv(self, spot, strike, tte):
        a, b, c = self.IV_SURFACE
        moneyness = math.log(strike / spot) / math.sqrt(max(tte, 0.25))
        iv = a + b * moneyness + c * moneyness * moneyness
        return min(0.06, max(0.004, iv))

    def _infer_day(self, timestamp):
        # TTE = 5d at start of round 3 (per wiki).
        return 2

    def _call_price(self, spot, strike, tte, sigma):
        if tte <= 0 or sigma <= 0:
            return max(spot - strike, 0.0)
        vol = sigma * math.sqrt(tte)
        if vol <= 0:
            return max(spot - strike, 0.0)
        d1 = (math.log(spot / strike) + 0.5 * sigma * sigma * tte) / vol
        d2 = d1 - vol
        return spot * self._normal_cdf(d1) - strike * self._normal_cdf(d2)

    @staticmethod
    def _normal_cdf(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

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
        asks = sorted((int(p), -int(v)) for p, v in depth.sell_orders.items())
        return bids, asks