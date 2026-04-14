#!/usr/bin/env python3
"""Utilities for IMC Prosperity Round One research.

This script handles two workflows:
1) Manual static-auction analysis for Ember Mushrooms / Dryland Flax.
2) Algorithmic market analysis + baseline backtests for Ash-Coated Osmium /
   Intarian Pepper Root using the CSV files in Data/.

Usage examples:
  python challenge_solver.py manual-auction \
    --book Data/manual_book_flax.csv \
    --product DRYLAND_FLAX

  python challenge_solver.py analyze-algo --data-dir Data --json-out report.json
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


# ------------------------------
# Manual auction solver
# ------------------------------


@dataclass
class AuctionOrder:
    side: str
    price: float
    quantity: int
    timestamp: int
    order_id: str


@dataclass
class AuctionResult:
    clearing_price: float
    clearing_volume: int
    cumulative_buys: int
    cumulative_sells: int


def _read_manual_book_csv(path: str) -> List[AuctionOrder]:
    """Expected columns: side,price,quantity,timestamp,order_id.

    Required: side, price, quantity.
    Optional: timestamp, order_id.
    side must be buy or sell.
    """
    orders: List[AuctionOrder] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"side", "price", "quantity"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in manual book CSV: {sorted(missing)}")

        for idx, row in enumerate(reader, start=1):
            side = (row.get("side") or "").strip().lower()
            if side not in {"buy", "sell"}:
                raise ValueError(f"Invalid side '{side}' on row {idx}")

            price = float(row["price"])
            qty = int(float(row["quantity"]))
            if qty <= 0:
                continue

            ts_raw = row.get("timestamp")
            ts = int(ts_raw) if ts_raw not in (None, "") else idx
            oid = (row.get("order_id") or f"ext_{idx}").strip()

            orders.append(AuctionOrder(side=side, price=price, quantity=qty, timestamp=ts, order_id=oid))

    if not orders:
        raise ValueError("No valid orders found in manual book CSV.")
    return orders


def solve_clearing_price(orders: Iterable[AuctionOrder]) -> AuctionResult:
    orders = list(orders)
    candidate_prices = sorted({o.price for o in orders})
    if not candidate_prices:
        raise ValueError("Order book is empty.")

    best: Optional[AuctionResult] = None
    for price in candidate_prices:
        buy_qty = sum(o.quantity for o in orders if o.side == "buy" and o.price >= price)
        sell_qty = sum(o.quantity for o in orders if o.side == "sell" and o.price <= price)
        volume = min(buy_qty, sell_qty)

        current = AuctionResult(
            clearing_price=price,
            clearing_volume=volume,
            cumulative_buys=buy_qty,
            cumulative_sells=sell_qty,
        )

        if best is None:
            best = current
            continue

        if current.clearing_volume > best.clearing_volume:
            best = current
            continue

        # Tie-breaker from spec: prioritize higher-priced outcomes.
        if current.clearing_volume == best.clearing_volume and current.clearing_price > best.clearing_price:
            best = current

    assert best is not None
    return best


def recommend_manual_order_bounds(product: str) -> Dict[str, float]:
    """Conservative break-even bounds from guaranteed liquidation + fees.

    For a pure buy-then-liquidate fallback:
      break-even buy <= liquidation_price - buy_fee
    """
    product_upper = product.upper()
    if product_upper == "DRYLAND_FLAX":
        liquidation = 30.0
        fee = 0.0
    elif product_upper == "EMBER_MUSHROOMS":
        liquidation = 20.0
        fee = 0.05
    else:
        raise ValueError("Unsupported product. Use DRYLAND_FLAX or EMBER_MUSHROOMS.")

    max_safe_buy = liquidation - fee
    min_safe_sell = liquidation + fee

    return {
        "liquidation_price": liquidation,
        "per_unit_fee": fee,
        "max_safe_buy_for_liquidation_fallback": max_safe_buy,
        "min_safe_sell_target": min_safe_sell,
    }


def run_manual_auction(book_path: str, product: str) -> Dict[str, object]:
    orders = _read_manual_book_csv(book_path)
    clearing = solve_clearing_price(orders)
    bounds = recommend_manual_order_bounds(product)

    return {
        "product": product,
        "book_path": book_path,
        "n_orders": len(orders),
        "clearing": {
            "price": clearing.clearing_price,
            "max_volume": clearing.clearing_volume,
            "cum_buy_qty_at_price": clearing.cumulative_buys,
            "cum_sell_qty_at_price": clearing.cumulative_sells,
        },
        "risk_bounds": bounds,
        "notes": [
            "To win time priority at the clearing price, submit your order early.",
            "Higher-priced orders are favored under equal max-volume outcomes.",
            "Manual orderbook data is not in Data/ by default; pass it via --book.",
        ],
    }


# ------------------------------
# Algorithmic data analysis
# ------------------------------


@dataclass
class PriceRow:
    day: int
    timestamp: int
    product: str
    mid_price: float
    best_bid: Optional[float]
    best_ask: Optional[float]


def _safe_float(raw: str) -> Optional[float]:
    raw = (raw or "").strip()
    if raw == "":
        return None
    return float(raw)


def load_price_rows(data_dir: str) -> List[PriceRow]:
    rows: List[PriceRow] = []
    for path in sorted(glob.glob(os.path.join(data_dir, "prices_round_1_day_*.csv"))):
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=";")
            for r in reader:
                mid = _safe_float(r.get("mid_price", ""))
                if mid is None or mid <= 0:
                    continue
                rows.append(
                    PriceRow(
                        day=int(r["day"]),
                        timestamp=int(r["timestamp"]),
                        product=(r.get("product") or "").strip(),
                        mid_price=mid,
                        best_bid=_safe_float(r.get("bid_price_1", "")),
                        best_ask=_safe_float(r.get("ask_price_1", "")),
                    )
                )
    if not rows:
        raise ValueError(f"No price rows loaded from {data_dir}")
    rows.sort(key=lambda x: (x.day, x.timestamp, x.product))
    return rows


def group_mid_prices(rows: Iterable[PriceRow]) -> Dict[str, List[float]]:
    by_product: Dict[str, List[float]] = {}
    for r in rows:
        by_product.setdefault(r.product, []).append(r.mid_price)
    return by_product


def compute_basic_stats(mid_prices: List[float]) -> Dict[str, float]:
    if len(mid_prices) < 2:
        return {
            "n": float(len(mid_prices)),
            "mean": mid_prices[0] if mid_prices else math.nan,
            "stdev": 0.0,
            "return_stdev": 0.0,
        }

    n = len(mid_prices)
    mean = sum(mid_prices) / n
    var = sum((x - mean) ** 2 for x in mid_prices) / (n - 1)
    stdev = math.sqrt(var)

    rets: List[float] = []
    for i in range(1, n):
        prev = mid_prices[i - 1]
        if prev != 0:
            rets.append((mid_prices[i] - prev) / prev)
    if len(rets) >= 2:
        mret = sum(rets) / len(rets)
        rv = sum((x - mret) ** 2 for x in rets) / (len(rets) - 1)
        ret_stdev = math.sqrt(rv)
    else:
        ret_stdev = 0.0

    return {
        "n": float(n),
        "mean": mean,
        "stdev": stdev,
        "return_stdev": ret_stdev,
        "min": min(mid_prices),
        "max": max(mid_prices),
    }


def infer_asset_roles(stats_by_product: Dict[str, Dict[str, float]]) -> Dict[str, str]:
    """Label lower return-vol asset as stable and the other as volatile."""
    if len(stats_by_product) < 2:
        return {p: "unknown" for p in stats_by_product}

    ranking = sorted(
        stats_by_product.items(),
        key=lambda kv: kv[1].get("return_stdev", math.inf),
    )

    roles: Dict[str, str] = {}
    roles[ranking[0][0]] = "stable"
    for prod, _ in ranking[1:]:
        roles[prod] = "volatile"
    return roles


def simple_backtest(rows: List[PriceRow], roles: Dict[str, str]) -> Dict[str, Dict[str, float]]:
    """Very lightweight baseline simulation.

    - Stable asset: mean-reversion around rolling average.
    - Volatile asset: momentum using 1-step direction.

    This is for research guidance, not a production trading bot.
    """
    product_rows: Dict[str, List[PriceRow]] = {}
    for r in rows:
        product_rows.setdefault(r.product, []).append(r)

    results: Dict[str, Dict[str, float]] = {}

    for product, seq in product_rows.items():
        mids = [r.mid_price for r in seq]
        role = roles.get(product, "unknown")

        position = 0
        cash = 0.0
        max_pos = 20
        window = 20

        for i in range(1, len(mids)):
            px = mids[i]
            prev = mids[i - 1]

            signal = 0
            if role == "stable":
                start = max(0, i - window)
                ma = sum(mids[start:i]) / max(1, i - start)
                # Buy below mean, sell above mean.
                if px < ma - 1:
                    signal = 1
                elif px > ma + 1:
                    signal = -1
            elif role == "volatile":
                # 1-step momentum.
                if px > prev:
                    signal = 1
                elif px < prev:
                    signal = -1

            if signal == 1 and position < max_pos:
                position += 1
                cash -= px
            elif signal == -1 and position > -max_pos:
                position -= 1
                cash += px

        mtm = cash + position * mids[-1]
        results[product] = {
            "role": role,
            "baseline_pnl": mtm,
            "final_position": float(position),
            "n_steps": float(len(mids)),
        }

    return results


def run_algo_analysis(data_dir: str) -> Dict[str, object]:
    rows = load_price_rows(data_dir)
    mids_by_product = group_mid_prices(rows)

    stats_by_product = {
        product: compute_basic_stats(mids)
        for product, mids in mids_by_product.items()
    }
    roles = infer_asset_roles(stats_by_product)
    backtest = simple_backtest(rows, roles)

    return {
        "data_dir": data_dir,
        "products": sorted(list(mids_by_product.keys())),
        "stats": stats_by_product,
        "inferred_roles": roles,
        "baseline_backtest": backtest,
        "next_steps": [
            "Use rolling spread and order-book imbalance features from bid/ask levels.",
            "Add position/risk limits per product and dynamic quote skewing.",
            "Run day-wise train/validate split before tuning parameters.",
        ],
    }


def _print_json(obj: object) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Round One challenge helper script")
    sub = parser.add_subparsers(dest="command", required=True)

    p_manual = sub.add_parser("manual-auction", help="Solve static manual auction")
    p_manual.add_argument("--book", required=True, help="CSV path with static orderbook")
    p_manual.add_argument(
        "--product",
        required=True,
        choices=["DRYLAND_FLAX", "EMBER_MUSHROOMS"],
        help="Manual challenge product",
    )
    p_manual.add_argument("--json-out", default="", help="Optional output JSON path")

    p_algo = sub.add_parser("analyze-algo", help="Analyze algorithmic historical data")
    p_algo.add_argument("--data-dir", default="Data", help="Directory containing prices/trades CSV files")
    p_algo.add_argument("--json-out", default="", help="Optional output JSON path")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "manual-auction":
        result = run_manual_auction(args.book, args.product)
    elif args.command == "analyze-algo":
        result = run_algo_analysis(args.data_dir)
    else:
        parser.error("Unknown command")
        return

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, sort_keys=True)
        print(f"Saved report to {args.json_out}")
    else:
        _print_json(result)


if __name__ == "__main__":
    main()
