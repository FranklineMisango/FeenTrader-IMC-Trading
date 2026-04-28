import json
import math
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


# Round 4 — "Hello, I'm Mark" trader v2.
#
# Same products as Round 3 plus counterparty (Mark) IDs in trades.
# We exploit the Mark identities by maintaining a signed flow signal that
# adjusts our fair value: trades by toxic Marks predict the mid will move
# their way; trades by dumb Marks predict the mid will move against them.
#
# Numbers below are E[future_mid - trade_price] over a 2000-tick horizon,
# computed from the 3-day Round 4 historical data (>=50 trade samples).
class Trader:
    POSITION_LIMITS = {
        "HYDROGEL_PACK": 200,
        "VELVETFRUIT_EXTRACT": 200,
        "VEV_4000": 300, "VEV_4500": 300, "VEV_5000": 300, "VEV_5100": 300,
        "VEV_5200": 300, "VEV_5300": 300, "VEV_5400": 300, "VEV_5500": 300,
        "VEV_6000": 300, "VEV_6500": 300,
    }

    STRIKES = {
        "VEV_4000": 4000, "VEV_4500": 4500, "VEV_5000": 5000,
        "VEV_5100": 5100, "VEV_5200": 5200, "VEV_5300": 5300,
        "VEV_5400": 5400, "VEV_5500": 5500, "VEV_6000": 6000,
        "VEV_6500": 6500,
    }

    # Round 4 has TTE = 4 days for vouchers (was 5 in Round 3).
    DAY_FOR_TTE = 3  # 7 - 3 = 4 days remaining

    # Per (Mark, product, side) drift signal: future_mid - trade_price.
    # Trades by these Marks shift our fair toward (BUY -> +) or (SELL -> -)
    # the listed amount, weighted by traded quantity.
    MARK_SIGNAL = {
        ("Mark 01", "VELVETFRUIT_EXTRACT", "BUY"): 2.61,
        ("Mark 01", "VELVETFRUIT_EXTRACT", "SELL"): -2.68,
        ("Mark 14", "HYDROGEL_PACK", "BUY"): 8.22,
        ("Mark 14", "HYDROGEL_PACK", "SELL"): -8.29,
        ("Mark 14", "VELVETFRUIT_EXTRACT", "BUY"): 2.19,
        ("Mark 14", "VELVETFRUIT_EXTRACT", "SELL"): -1.89,
        ("Mark 14", "VEV_4000", "BUY"): 10.29,
        ("Mark 14", "VEV_4000", "SELL"): -10.16,
        ("Mark 22", "VELVETFRUIT_EXTRACT", "SELL"): 0.76,
        ("Mark 38", "HYDROGEL_PACK", "BUY"): -8.20,
        ("Mark 38", "HYDROGEL_PACK", "SELL"): 8.00,
        ("Mark 38", "VEV_4000", "BUY"): -10.06,
        ("Mark 38", "VEV_4000", "SELL"): 10.27,
        ("Mark 49", "VELVETFRUIT_EXTRACT", "SELL"): 1.12,
        ("Mark 55", "VELVETFRUIT_EXTRACT", "BUY"): -2.09,
        ("Mark 55", "VELVETFRUIT_EXTRACT", "SELL"): 2.36,
        ("Mark 67", "VELVETFRUIT_EXTRACT", "BUY"): 1.05,
    }
    # Per-product cap on the signal-driven fair shift, to avoid runaway after
    # a string of strong-flow trades.
    SIGNAL_CAP = {
        "HYDROGEL_PACK": 8.0,
        "VELVETFRUIT_EXTRACT": 3.0,
        "VEV_4000": 10.0,
        "VEV_4500": 6.0,
        "VEV_5000": 4.0,
    }
    # Multiplicative weight applied to the raw signal contribution.  <1 keeps
    # us conservative; the historical signals are noisy at the per-trade level.
    SIGNAL_WEIGHT = 0.05
    # EMA decay applied per tick to the running signal (so old trades fade).
    SIGNAL_DECAY = 0.7

    IV_SURFACE = (0.01297, 0.01101, 0.80865)
    SURFACE_OFFSET = {
        5000: 1.55, 5100: 3.39, 5200: 7.33, 5300: 8.12,
        5400: 2.21, 5500: 2.09,
    }

    # ------------------------------------------------------------------
    def run(self, state: TradingState):
        cache = self._load_cache(state.traderData)

        # Update signal EMAs from new market trades (ones we are not in).
        own = state.position  # only used to cross-check; market_trades excludes us
        for product, trades in (state.market_trades or {}).items():
            cap = self.SIGNAL_CAP.get(product, 4.0)
            current = float(cache["signal"].get(product, 0.0))
            current *= self.SIGNAL_DECAY
            for tr in trades:
                buyer = getattr(tr, "buyer", None) or ""
                seller = getattr(tr, "seller", None) or ""
                qty = abs(int(getattr(tr, "quantity", 0)))
                buy_sig = self.MARK_SIGNAL.get((buyer, product, "BUY"), 0.0)
                sell_sig = self.MARK_SIGNAL.get((seller, product, "SELL"), 0.0)
                # Combine both perspectives (they should agree in sign).
                contribution = self.SIGNAL_WEIGHT * qty * (buy_sig + sell_sig) / 2.0
                current += contribution
            current = max(-cap, min(cap, current))
            cache["signal"][product] = current

        result: Dict[str, List[Order]] = {}

        velvet_mid = self._mid(state.order_depths.get("VELVETFRUIT_EXTRACT"))
        if velvet_mid is None:
            velvet_mid = float(cache["fair"].get("VELVETFRUIT_EXTRACT", 5250.0))
        cache["fair"]["VELVETFRUIT_EXTRACT"] = velvet_mid

        hyd_mid = self._mid(state.order_depths.get("HYDROGEL_PACK"))
        if hyd_mid is None:
            hyd_mid = float(cache["fair"].get("HYDROGEL_PACK", 9990.0))
        hyd_fair_smooth = self._smooth_fair("HYDROGEL_PACK", hyd_mid, cache, alpha=0.2)
        hyd_fair = 0.7 * hyd_fair_smooth + 0.3 * 9990.0

        for product, depth in state.order_depths.items():
            position = int(state.position.get(product, 0))
            limit = self.POSITION_LIMITS.get(product, 80)
            sig = float(cache["signal"].get(product, 0.0))

            if product == "HYDROGEL_PACK":
                fair = hyd_fair + sig
                result[product] = self._trade_stable(
                    product, depth, fair=fair, position=position, limit=limit,
                    take_edge=6.0, quote_offset=1, max_take=40, max_quote=30,
                    inv_skew=0.04,
                )
            elif product == "VELVETFRUIT_EXTRACT":
                fair = self._smooth_fair(product, velvet_mid, cache, alpha=0.20) + sig
                result[product] = self._trade_stable(
                    product, depth, fair=fair, position=position, limit=limit,
                    take_edge=2.0, quote_offset=1, max_take=30, max_quote=25,
                    inv_skew=0.06,
                )
            elif product in self.STRIKES:
                strike = self.STRIKES[product]
                if strike >= 6000:
                    continue
                if strike in (5000, 5100, 5200, 5300, 5400, 5500):
                    continue
                if strike <= 4500:
                    fair = max(0.0, velvet_mid - strike) + 9.0 + sig
                    result[product] = self._trade_stable(
                        product, depth, fair=fair, position=position, limit=limit,
                        take_edge=3.0, quote_offset=1, max_take=30, max_quote=20,
                        inv_skew=0.03,
                    )
                else:
                    tte = max(0.25, 7.0 - self.DAY_FOR_TTE)
                    iv = self._surface_iv(velvet_mid, strike, tte)
                    bs = self._call_price(velvet_mid, strike, tte, iv)
                    fair = bs + self.SURFACE_OFFSET.get(strike, 0.0) + sig
                    result[product] = self._trade_voucher_otm(
                        product, depth, fair=fair, position=position, limit=limit,
                    )

        return result, 0, json.dumps(cache, separators=(",", ":"))

    # ------------------------------------------------------------------
    def _load_cache(self, trader_data: str) -> Dict[str, Dict[str, float]]:
        if not trader_data:
            return {"fair": {}, "signal": {}}
        try:
            cache = json.loads(trader_data)
        except json.JSONDecodeError:
            return {"fair": {}, "signal": {}}
        if not isinstance(cache, dict):
            return {"fair": {}, "signal": {}}
        return {
            "fair": cache.get("fair") if isinstance(cache.get("fair"), dict) else {},
            "signal": cache.get("signal") if isinstance(cache.get("signal"), dict) else {},
        }

    def _smooth_fair(self, product, current, cache, alpha):
        previous = cache["fair"].get(product)
        if previous is None:
            fair = current
        else:
            fair = alpha * current + (1.0 - alpha) * float(previous)
        cache["fair"][product] = fair
        return fair

    def _trade_stable(self, product, depth, fair, position, limit,
                      take_edge, quote_offset, max_take, max_quote, inv_skew):
        adjusted = fair - inv_skew * position
        bids, asks = self._book(depth)
        orders: List[Order] = []
        working = position

        for ask_price, ask_volume in asks:
            if ask_price > adjusted - take_edge:
                break
            qty = min(ask_volume, limit - working, max_take)
            if qty <= 0:
                break
            orders.append(Order(product, int(ask_price), int(qty)))
            working += qty

        for bid_price, bid_volume in bids:
            if bid_price < adjusted + take_edge:
                break
            qty = min(bid_volume, limit + working, max_take)
            if qty <= 0:
                break
            orders.append(Order(product, int(bid_price), -int(qty)))
            working -= qty

        best_bid = bids[0][0] if bids else None
        best_ask = asks[0][0] if asks else None
        buy_quote = None
        sell_quote = None

        if best_bid is not None and best_ask is not None:
            if best_ask - best_bid >= 2 + 2 * quote_offset:
                buy_quote = best_bid + quote_offset
                sell_quote = best_ask - quote_offset
            else:
                buy_quote = best_bid
                sell_quote = best_ask
            buy_quote = min(buy_quote, math.floor(adjusted - 0.5))
            sell_quote = max(sell_quote, math.ceil(adjusted + 0.5))
            if buy_quote >= sell_quote:
                if position > 0:
                    buy_quote = None
                else:
                    sell_quote = None

        buy_qty = min(max_quote, limit - working) if buy_quote is not None else 0
        sell_qty = min(max_quote, limit + working) if sell_quote is not None else 0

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

    def _trade_voucher_otm(self, product, depth, fair, position, limit):
        strike = self.STRIKES[product]
        soft_limit = min(limit, 150)
        if strike == 5400:
            take_edge, quote_offset = 0.7, 1
            max_take, max_quote = 18, 14
        elif strike in (5200, 5300):
            take_edge, quote_offset = 0.8, 1
            max_take, max_quote = 22, 16
        elif strike in (5000, 5100):
            take_edge, quote_offset = 1.0, 1
            max_take, max_quote = 22, 16
        else:
            take_edge, quote_offset = 0.6, 1
            max_take, max_quote = 14, 10
        return self._trade_stable(
            product, depth, fair=fair, position=position, limit=soft_limit,
            take_edge=take_edge, quote_offset=quote_offset,
            max_take=max_take, max_quote=max_quote, inv_skew=0.04,
        )

    def _surface_iv(self, spot, strike, tte):
        a, b, c = self.IV_SURFACE
        moneyness = math.log(strike / spot) / math.sqrt(max(tte, 0.25))
        iv = a + b * moneyness + c * moneyness * moneyness
        return min(0.06, max(0.004, iv))

    def _call_price(self, spot, strike, tte, sigma):
        if tte <= 0 or sigma <= 0:
            return max(spot - strike, 0.0)
        vol = sigma * math.sqrt(tte)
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