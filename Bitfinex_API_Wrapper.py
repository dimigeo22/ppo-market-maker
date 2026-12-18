from dotenv import load_dotenv
import os
from bfxapi import Client
from bfxapi.types import Notification, Order
import logging
from typing import Optional


class BitfinexAPIWrapper:
    def __init__(self):
        load_dotenv()  # Load variables from .env file
        self.api_key = os.getenv("BITFINEX_API_KEY")
        self.api_secret = os.getenv("BITFINEX_API_SECRET")
        
        # Initialize the authenticated REST client
        self.bfx_rest = Client(
            api_key=self.api_key,
            api_secret=self.api_secret
        )
        

        # Initialize the public REST client
        self.bfx_public_rest =Client()
    def check_balances(self, wallet_type: str , currency: str) -> float:
        """
        Retrieves the balance of a specific wallet based on wallet type and currency.

        Parameters:
            wallet_type (str): The type of wallet (e.g., 'exchange', 'trading', 'deposit').
            currency (str): The currency code (e.g., 'BTC', 'USD').

        Returns:
            float: The balance of the specified wallet. Returns -200 if the wallet is not found,
                -100 if the balance cannot be converted to float, and -300 in case of an exception.
        """
        try:
            # Retrieve all wallets
            wallets = self.bfx_rest.rest.auth.get_wallets()
            
            # Normalize inputs for case-insensitive comparison
            wallet_type = wallet_type.lower()
            currency = currency.upper()

            # Iterate through the list of wallet objects
            for wallet in wallets:
                
                # Check if wallet has the required attributes
                if hasattr(wallet, 'wallet_type') and hasattr(wallet, 'currency') and hasattr(wallet, 'balance'):
                    
                    # Compare wallet type and currency
                    if wallet.wallet_type.lower() == wallet_type and wallet.currency.upper() == currency:
                        try:
                            balance = float(wallet.balance)
                            return balance
                        except (ValueError, TypeError):
                            print("Error converting balance to float.")
                            return -100  # Indicate conversion error
            # If no matching wallet is found, return -200
            print("No matching wallet found.")
            return 0.0

        except Exception as e:
            # In case of any exception, return -300
            print(f"An exception occurred: {e}")
            return -300
        
    def place_market_buy_order(self, amount, symbol="tTESTBTC:TESTUSD"):
        try:
            order = self.bfx_rest.rest.auth.submit_order(
                symbol=symbol,
                amount=str(amount),
                price=None,
                type="EXCHANGE MARKET"
            )
            return order
        except Exception as e:
            print("An error occurred while placing the market buy order:", e)
            return None

    def place_market_sell_order(self, amount, symbol="tTESTBTC:TESTUSD"):
        try:
            order = self.bfx_rest.rest.auth.submit_order(
                symbol=symbol,
                amount=str(-amount),
                price=None,
                type="EXCHANGE MARKET"
            )
            return order
        except Exception as e:
            print("An error occurred while placing the market sell order:", e)
            return None

    def place_limit_buy_order(self, amount, price, symbol="tTESTBTC:TESTUSD"):
        try:
            response = self.bfx_rest.submit_order(
                symbol=symbol,
                amount=str(amount),
                price=str(price),
                type="EXCHANGE LIMIT"
            )
            order = response.notify_info[0]
            return order
        except Exception as e:
            print("An error occurred while placing the limit buy order:", e)
            return None

    def place_limit_sell_order(self, amount, price, symbol="tTESTBTC:TESTUSD"):
        try:
            response = self.bfx_rest.submit_order(
                symbol=symbol,
                amount=str(-amount),
                price=str(price),
                type="EXCHANGE LIMIT"
            )
            order = response.notify_info[0]
            return order
        except Exception as e:
            print("An error occurred while placing the limit sell order:", e)
            return None
        
    def get_trades_history(self, sort: Optional[int] = -1, limit = 2500):
        try:
            trades = self.bfx_rest.rest.auth.get_trades_history(sort=sort, limit=limit)
            return trades
        except Exception as e:
            print("An error occurred while retrieving trades:", e)

    def retrieve_orders(self):
        try:
            orders = self.bfx_rest.rest.auth.get_orders()
            return orders
        except Exception as e:
            print("An error occurred while retrieving orders:", e)
            return None



    def retrieve_trades(self, symbol="tTESTBTC:TESTUSD"):
        try:
            trades = self.bfx_rest.get_trades(symbol)
            return trades
        except Exception as e:
            print("An error occurred while retrieving trades:", e)
            return None

    def cancel_order(self, order_id):
        try:
            response = self.bfx_rest.cancel_order(id=order_id)
            return response.notify_info[0]
        except Exception as e:
            print("An error occurred while cancelling the order:", e)
            return None

    def cancel_all_orders(self):
        try:
            response = self.bfx_rest.rest.auth.cancel_order_multi(all=True)
            return response
        except Exception as e:
            print("An error occurred while cancelling all orders:", e)
            return None

    def fok_buy_order(self, amount, price, symbol="tTESTBTC:TESTUSD"):
        try:
            response = self.bfx_rest.rest.auth.submit_order(
                symbol=symbol,
                amount=str(amount),
                price=str(price),
                type="EXCHANGE FOK"
            )
    
            return response
        except Exception as e:
            print("An error occurred while placing the Fill or Kill buy order:", e)
            return None

    def fok_sell_order(self, amount, price, symbol="tTESTBTC:TESTUSD"):
        try:
            response = self.bfx_rest.rest.auth.submit_order(
                symbol=symbol,
                amount=str(-amount),
                price=str(price),
                type="EXCHANGE FOK"
            )
            return response
        except Exception as e:
            print("An error occurred while placing the Fill or Kill sell order:", e)
            return None

    def check_balance(self):
        try:
            wallets = self.bfx_rest.get_wallets()
            available_cash = 0
            asset_value = 0
            
            for wallet in wallets:
                if wallet.currency == 'TESTUSD':
                    available_cash += float(wallet.balance)
                elif wallet.currency.upper() != 'TESTUSD':
                    ticker = self.bfx_public_rest.get_public_ticker(f"t{wallet.currency.upper()}:TESTUSD")
                    asset_value += float(wallet.balance) * float(ticker.last_price)
            
            total_wealth = available_cash + asset_value
            return {
                'available_cash': available_cash,
                'asset_value': asset_value,
                'total_wealth': total_wealth
            }
        except Exception as e:
            print("An error occurred while retrieving balances:", e)
            return None

    def retrieve_ticker(self, symbol="tTESTBTC:TESTUSD"):
        try:
            ticker = self.bfx_public_rest.rest.public.get_t_ticker(symbol)
            return ticker
        except Exception as e:
            print("An error occurred while retrieving the ticker:", e)
            return None

    def get_order_status(self, order_id):
        try:
            orders = self.bfx_rest.get_orders()
            for order in orders:
                if order.id == order_id:
                    return order
            return None
        except Exception as e:
            print(f"An error occurred while fetching order {order_id}: {e}")
            return None

    def get_mid_price(self, symbol="tTESTBTC:TESTUSD"):
        """
        Retrieves the mid price for the given symbol.
        """
        try:
            ticker = self.retrieve_ticker(symbol)
            if ticker:
                mid_price = (ticker.bid + ticker.ask) / 2
                return mid_price
            else:
                print("Failed to retrieve ticker for mid price calculation.")
                return None
        except Exception as e:
            print("An error occurred while calculating the mid price:", e)
            return None
        
    def get_order(self, limit = 2):
        try:
            orders = self.bfx_rest.rest.auth.get_orders_history(limit = limit)
            return orders
        except Exception as e:
            print("An error occurred while retrieving orders:", e)
            return None
        
    def get_if_order_was_executed(self, order_id, symbol='tTESTBTC:TESTUSD'):
        try:
            order_trades = self.bfx_rest.rest.auth.get_order_trades(id=order_id, symbol=symbol)
            if order_trades:
                return order_trades  # Return the list of trades
            else:
                return []  # Return an empty list if no trades
        except Exception as e:
            print("An error occurred while retrieving orders:", e)
            return []

    def close(self):
        # The REST client does not require closing
        pass