import unittest
from unittest.mock import Mock, patch

from engine.auto_trader import execute_order
from engine.brokers.base import OrderRequest
from engine.brokers.fivepaisa import FivePaisaAdapter


class OrderSafetyTests(unittest.TestCase):
    def test_paper_order_rejects_quantity_lot_mismatch(self):
        result = execute_order(
            {
                "mode": "paper",
                "symbol": "^NSEI",
                "option_type": "CE",
                "strike": 24450,
                "expiry": "2027-01-05",
                "lots": 2,
                "lot_size": 65,
                "quantity": 65,
                "price": 100,
            },
            "BUY",
        )
        self.assertFalse(result["ok"])
        self.assertIn("lots multiplied by lot size", result["error"])

    def test_unknown_mode_is_not_treated_as_live(self):
        result = execute_order({"mode": "typo"}, "BUY")
        self.assertFalse(result["ok"])
        self.assertIn("mode must be paper or live", result["error"])

    @patch("engine.auto_trader._build_user_5paisa_client")
    @patch("engine.auto_trader._resolve_option_scrip_5paisa", return_value=12345)
    @patch("engine.auto_trader._parse_5paisa_order_response", return_value=(True, "order-1", "Accepted"))
    @patch("engine.auto_trader.estimate_fees", return_value=5.0)
    def test_5paisa_limit_order_uses_protected_price_and_no_fake_fill(
        self, _fees, _parse_response, _resolve, build_client
    ):
        client = Mock()
        client.place_order.return_value = {}
        build_client.return_value = client
        request = OrderRequest(
            symbol="^NSEI",
            option_type="CE",
            strike=24450,
            expiry="2027-01-05",
            side="BUY",
            quantity=65,
            lots=1,
            lot_size=65,
            price=100.01,
            order_type="LIMIT",
            limit_buffer_pct=2,
        )

        result = FivePaisaAdapter().place_order({"token": "test"}, request)

        client.place_order.assert_called_once()
        self.assertEqual(client.place_order.call_args.kwargs["Price"], 102.05)
        self.assertEqual(result.status, "SUBMITTED")
        self.assertEqual(result.fill_price, 0)

    @patch("engine.auto_trader._build_user_5paisa_client")
    @patch("engine.auto_trader._resolve_option_scrip_5paisa", return_value=12345)
    @patch("engine.auto_trader._parse_5paisa_order_response", return_value=(True, "order-2", "Accepted"))
    @patch("engine.auto_trader.estimate_fees", return_value=5.0)
    def test_5paisa_market_order_uses_zero_price(
        self, _fees, _parse_response, _resolve, build_client
    ):
        client = Mock()
        client.place_order.return_value = {}
        build_client.return_value = client
        request = OrderRequest(
            symbol="^NSEI",
            option_type="PE",
            strike=24450,
            expiry="2027-01-05",
            side="SELL",
            quantity=65,
            lots=1,
            lot_size=65,
            price=0,
            order_type="MARKET",
        )

        result = FivePaisaAdapter().place_order({"token": "test"}, request)

        self.assertEqual(client.place_order.call_args.kwargs["Price"], 0)
        self.assertEqual(result.status, "SUBMITTED")
        self.assertEqual(result.fill_price, 0)

    @patch("engine.auto_trader._build_user_5paisa_client")
    @patch("engine.auto_trader._resolve_option_scrip_5paisa", return_value=12345)
    @patch("engine.auto_trader._parse_5paisa_order_response", return_value=(True, "order-3", "Accepted"))
    @patch("engine.auto_trader.estimate_fees", return_value=5.0)
    def test_5paisa_order_book_reconciles_actual_fill_and_slippage(
        self, _fees, _parse_response, _resolve, build_client
    ):
        client = Mock()
        client.place_order.return_value = {}
        client.order_book.return_value = [{
            "BrokerOrderID": "order-3",
            "OrderStatus": "Fully Executed",
            "AveragePrice": 101.5,
        }]
        build_client.return_value = client
        request = OrderRequest(
            symbol="^NSEI",
            option_type="CE",
            strike=24450,
            expiry="2027-01-05",
            side="BUY",
            quantity=65,
            lots=1,
            lot_size=65,
            price=100.01,
            order_type="LIMIT",
        )

        result = FivePaisaAdapter().place_order({"token": "test"}, request)

        self.assertEqual(result.status, "FILLED")
        self.assertEqual(result.fill_price, 101.5)
        self.assertEqual(result.signal_price, 100.01)
        self.assertEqual(result.slippage_rs, 1.49)
        self.assertEqual(result.fill_source, "order_book")


if __name__ == "__main__":
    unittest.main()
