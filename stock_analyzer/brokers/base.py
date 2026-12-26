from __future__ import annotations

from abc import ABC, abstractmethod


class Broker(ABC):
    """Minimal interface the trading runner needs. Quantities are in units (shares / coins)."""

    @abstractmethod
    def cash(self) -> float: ...

    @abstractmethod
    def positions(self) -> dict[str, float]: ...

    @abstractmethod
    def submit(self, ticker: str, qty: float, price: float, note: str = "") -> dict:
        """Buy (qty > 0) or sell (qty < 0). Returns a fill record."""

    def equity(self, prices: dict[str, float]) -> float:
        return self.cash() + sum(q * prices.get(t, 0.0) for t, q in self.positions().items())

    def save(self) -> None:  # optional for stateless remote brokers
        pass
