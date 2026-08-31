"""Local execution layer for the EMA opening-momentum strategy.

Topstep requires that "all trading activity must originate from your personal
device" -- their API documentation states plainly that a server "can watch and
record, but it cannot trade". Everything here is therefore designed to run on
the trader's own machine. There is deliberately no cloud webhook receiver, no
VPS deployment path, and no third-party order-forwarding integration.

Note also that API automation is permitted on the Trading Combine and Express
Funded Account but NOT on the Live Funded Account. See docs/topstep-automation.md.
"""
