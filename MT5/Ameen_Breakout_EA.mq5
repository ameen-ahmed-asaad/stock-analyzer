//+------------------------------------------------------------------+
//| Ameen_Breakout_EA.mq5                                            |
//| Keltner / Donchian channel breakout with ATR risk management.    |
//| Built for XAUUSD (Gold) and US30 (Dow Jones), one chart each.    |
//| EDUCATIONAL - test in the Strategy Tester and on DEMO only.      |
//+------------------------------------------------------------------+
#property copyright "Ameen - educational"
#property version   "1.10"
#property description "Channel breakout (Keltner / Donchian) + EMA trend filter, ATR stop, chandelier trailing stop, fixed % risk per trade."

#include <Trade\Trade.mqh>

enum ENUM_SIGNAL_MODE
  {
   SIG_KELTNER  = 0, // Keltner breakout only
   SIG_DONCHIAN = 1, // Donchian breakout only
   SIG_EITHER   = 2  // Enter on either breakout
  };

input group "=== Strategy ==="
input ENUM_SIGNAL_MODE InpMode          = SIG_DONCHIAN; // Entry signal (Donchian was most robust in tests)
input ENUM_TIMEFRAMES  InpTF            = PERIOD_D1;     // Signal timeframe (H4 failed out-of-sample)
input int              InpKeltnerEMA    = 20;            // Keltner: EMA period
input double           InpKeltnerMult   = 2.0;           // Keltner: ATR multiplier
input int              InpKeltnerATR    = 10;            // Keltner: ATR period
input int              InpDonchianEntry = 55;            // Donchian: entry lookback (Gold 55, US30 20)
input int              InpDonchianExit  = 20;            // Donchian: exit lookback (Gold 20, US30 10)
input bool             InpAllowLong     = true;          // Allow buy trades
input bool             InpAllowShort    = false;         // Allow sell trades (shorts did not help in tests)
input bool             InpTrendFilter   = true;          // Trade only with the EMA trend (Gold on, US30 off)
input int              InpTrendEMA      = 200;           // Trend EMA period

input group "=== Risk ==="
input double           InpRiskPercent   = 1.0;           // Risk per trade (% of equity)
input int              InpATRPeriod     = 14;            // ATR period for stops
input double           InpStopATR       = 2.0;           // Initial stop = ATR x this
input double           InpTrailATR      = 3.0;           // Trailing stop = ATR x this (0 = off)
input int              InpMaxSpread     = 0;             // Max spread in points (0 = off)
input double           InpMaxDailyLoss  = 3.0;           // Stop new trades after this daily loss % (0 = off)
input double           InpMaxLots       = 0.0;           // Hard lot cap (0 = broker max)

input group "=== Other ==="
input ulong            InpMagic         = 26101901;      // Magic number (unique per EA)
input bool             InpVerbose       = true;          // Print decisions to the Experts log

CTrade   trade;
int      hKeltEMA = INVALID_HANDLE, hKeltATR = INVALID_HANDLE, hATR = INVALID_HANDLE, hTrend = INVALID_HANDLE;
datetime lastBarTime = 0;
datetime dayStart    = 0;
double   dayStartEquity = 0.0;

//+------------------------------------------------------------------+
int OnInit()
  {
   if(InpRiskPercent <= 0 || InpRiskPercent > 10)
     { Print("Risk % must be between 0 and 10"); return(INIT_PARAMETERS_INCORRECT); }
   if(InpDonchianEntry < 2 || InpDonchianExit < 2 || InpKeltnerEMA < 2 || InpATRPeriod < 2)
     { Print("Lookback periods must be >= 2"); return(INIT_PARAMETERS_INCORRECT); }

   hKeltEMA = iMA(_Symbol, InpTF, InpKeltnerEMA, 0, MODE_EMA, PRICE_CLOSE);
   hKeltATR = iATR(_Symbol, InpTF, InpKeltnerATR);
   hATR     = iATR(_Symbol, InpTF, InpATRPeriod);
   hTrend   = iMA(_Symbol, InpTF, InpTrendEMA, 0, MODE_EMA, PRICE_CLOSE);
   if(hKeltEMA == INVALID_HANDLE || hKeltATR == INVALID_HANDLE || hATR == INVALID_HANDLE || hTrend == INVALID_HANDLE)
     { Print("Failed to create indicator handles"); return(INIT_FAILED); }

   trade.SetExpertMagicNumber(InpMagic);
   trade.SetTypeFillingBySymbol(_Symbol);
   trade.SetDeviationInPoints(30);
   ResetDay();
   return(INIT_SUCCEEDED);
  }

//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   if(hKeltEMA != INVALID_HANDLE) IndicatorRelease(hKeltEMA);
   if(hKeltATR != INVALID_HANDLE) IndicatorRelease(hKeltATR);
   if(hATR     != INVALID_HANDLE) IndicatorRelease(hATR);
   if(hTrend   != INVALID_HANDLE) IndicatorRelease(hTrend);
  }

//+------------------------------------------------------------------+
void ResetDay()
  {
   MqlDateTime t;
   TimeToStruct(TimeCurrent(), t);
   t.hour = 0; t.min = 0; t.sec = 0;
   dayStart = StructToTime(t);
   dayStartEquity = AccountInfoDouble(ACCOUNT_EQUITY);
  }

//+------------------------------------------------------------------+
double Buf(const int handle, const int shift)
  {
   double v[1];
   if(CopyBuffer(handle, 0, shift, 1, v) != 1) return(EMPTY_VALUE);
   return(v[0]);
  }

//+------------------------------------------------------------------+
//| Our open position on this symbol: +1 long, -1 short, 0 none      |
//+------------------------------------------------------------------+
int MyPosition(ulong &ticket)
  {
   ticket = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong tk = PositionGetTicket(i);
      if(tk == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if((ulong)PositionGetInteger(POSITION_MAGIC) != InpMagic) continue;
      ticket = tk;
      return(PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY ? 1 : -1);
     }
   return(0);
  }

//+------------------------------------------------------------------+
//| Lot size so that hitting the stop loses InpRiskPercent of equity |
//+------------------------------------------------------------------+
double LotsForRisk(const double stopDistance)
  {
   double tickSize  = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   double tickValue = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE_LOSS);
   if(tickValue <= 0) tickValue = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   double step   = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   double minLot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double maxLot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   if(tickSize <= 0 || tickValue <= 0 || step <= 0 || stopDistance <= 0) return(0.0);

   double riskMoney   = AccountInfoDouble(ACCOUNT_EQUITY) * InpRiskPercent / 100.0;
   double lossPerLot  = stopDistance / tickSize * tickValue;
   double lots        = MathFloor((riskMoney / lossPerLot) / step) * step;
   if(InpMaxLots > 0) lots = MathMin(lots, InpMaxLots);
   lots = MathMin(lots, maxLot);
   if(lots < minLot)
     {
      if(InpVerbose) PrintFormat("Skip: risk %.2f%% allows %.4f lots < broker minimum %.2f (account too small for this stop)",
                                 InpRiskPercent, riskMoney / lossPerLot, minLot);
      return(0.0);
     }
   int digits = (int)MathMax(0, MathCeil(-MathLog10(step)));
   return(NormalizeDouble(lots, digits));
  }

//+------------------------------------------------------------------+
//| Make sure a stop is not closer than the broker allows            |
//+------------------------------------------------------------------+
double SafeStopDistance(const double wanted)
  {
   double point    = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   long   level    = SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL);
   double minDist  = (level + 5) * point;
   return(MathMax(wanted, minDist));
  }

//+------------------------------------------------------------------+
//| Chandelier trailing stop, moved once per new bar                 |
//+------------------------------------------------------------------+
void TrailStop(const ulong ticket, const int dir, const double atr)
  {
   if(InpTrailATR <= 0 || !PositionSelectByTicket(ticket)) return;
   datetime openTime = (datetime)PositionGetInteger(POSITION_TIME);
   int barsSince = iBarShift(_Symbol, InpTF, openTime, false);
   if(barsSince < 1) return;                      // opened on the current bar
   double curSL = PositionGetDouble(POSITION_SL);
   double curTP = PositionGetDouble(POSITION_TP);
   int digits   = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   double newSL;
   if(dir > 0)
     {
      int hi = iHighest(_Symbol, InpTF, MODE_HIGH, barsSince, 1);
      if(hi < 0) return;
      newSL = NormalizeDouble(iHigh(_Symbol, InpTF, hi) - InpTrailATR * atr, digits);
      double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
      if(newSL > curSL && newSL < bid - SafeStopDistance(0))
         trade.PositionModify(ticket, newSL, curTP);
     }
   else
     {
      int lo = iLowest(_Symbol, InpTF, MODE_LOW, barsSince, 1);
      if(lo < 0) return;
      newSL = NormalizeDouble(iLow(_Symbol, InpTF, lo) + InpTrailATR * atr, digits);
      double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
      if((curSL == 0 || newSL < curSL) && newSL > ask + SafeStopDistance(0))
         trade.PositionModify(ticket, newSL, curTP);
     }
  }

//+------------------------------------------------------------------+
void OnTick()
  {
   // run once per closed bar of the signal timeframe
   datetime barTime = iTime(_Symbol, InpTF, 0);
   if(barTime == 0 || barTime == lastBarTime) return;
   int need = MathMax(MathMax(InpTrendEMA, InpDonchianEntry), MathMax(InpKeltnerEMA, InpATRPeriod)) + 5;
   if(Bars(_Symbol, InpTF) < need) return;
   lastBarTime = barTime;

   if(TimeCurrent() >= dayStart + 86400) ResetDay();

   // ---- values of the last CLOSED bar (shift 1): no look-ahead
   double close1 = iClose(_Symbol, InpTF, 1);
   double kMid   = Buf(hKeltEMA, 1);
   double kAtr   = Buf(hKeltATR, 1);
   double atr    = Buf(hATR, 1);
   double trend  = Buf(hTrend, 1);
   if(kMid == EMPTY_VALUE || kAtr == EMPTY_VALUE || atr == EMPTY_VALUE || trend == EMPTY_VALUE) return;
   double kUp = kMid + InpKeltnerMult * kAtr;
   double kLo = kMid - InpKeltnerMult * kAtr;

   // Donchian channels of the bars BEFORE the signal bar (so a close above is a real breakout)
   int hiE = iHighest(_Symbol, InpTF, MODE_HIGH, InpDonchianEntry, 2);
   int loE = iLowest (_Symbol, InpTF, MODE_LOW,  InpDonchianEntry, 2);
   int hiX = iHighest(_Symbol, InpTF, MODE_HIGH, InpDonchianExit,  2);
   int loX = iLowest (_Symbol, InpTF, MODE_LOW,  InpDonchianExit,  2);
   if(hiE < 0 || loE < 0 || hiX < 0 || loX < 0) return;
   double dUp = iHigh(_Symbol, InpTF, hiE), dLo = iLow(_Symbol, InpTF, loE);
   double xUp = iHigh(_Symbol, InpTF, hiX), xLo = iLow(_Symbol, InpTF, loX);

   bool kLong  = close1 > kUp, kShort = close1 < kLo;
   bool dLong  = close1 > dUp, dShort = close1 < dLo;
   bool longEntry  = (InpMode == SIG_KELTNER) ? kLong  : (InpMode == SIG_DONCHIAN) ? dLong  : (kLong  || dLong);
   bool shortEntry = (InpMode == SIG_KELTNER) ? kShort : (InpMode == SIG_DONCHIAN) ? dShort : (kShort || dShort);
   if(InpTrendFilter)
     {
      longEntry  = longEntry  && close1 > trend;
      shortEntry = shortEntry && close1 < trend;
     }
   longEntry  = longEntry  && InpAllowLong;
   shortEntry = shortEntry && InpAllowShort;

   bool longExit  = (InpMode == SIG_KELTNER) ? close1 < kMid : (InpMode == SIG_DONCHIAN) ? close1 < xLo : (close1 < kMid || close1 < xLo);
   bool shortExit = (InpMode == SIG_KELTNER) ? close1 > kMid : (InpMode == SIG_DONCHIAN) ? close1 > xUp : (close1 > kMid || close1 > xUp);

   // ---- manage the open position
   ulong ticket;
   int dir = MyPosition(ticket);
   if(dir > 0 && (longExit || shortEntry))
     {
      if(InpVerbose) PrintFormat("Close BUY: close %.2f exit signal", close1);
      trade.PositionClose(ticket);
      dir = 0;
     }
   else if(dir < 0 && (shortExit || longEntry))
     {
      if(InpVerbose) PrintFormat("Close SELL: close %.2f exit signal", close1);
      trade.PositionClose(ticket);
      dir = 0;
     }
   else if(dir != 0)
     {
      TrailStop(ticket, dir, atr);
      return;
     }

   // ---- guards before any new trade
   if(InpMaxSpread > 0 && SymbolInfoInteger(_Symbol, SYMBOL_SPREAD) > InpMaxSpread)
     { if(InpVerbose) Print("Skip: spread too wide"); return; }
   if(InpMaxDailyLoss > 0 && AccountInfoDouble(ACCOUNT_EQUITY) < dayStartEquity * (1 - InpMaxDailyLoss / 100.0))
     { if(InpVerbose) Print("Skip: daily loss limit reached"); return; }
   if(!longEntry && !shortEntry) return;

   int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   double dist = SafeStopDistance(InpStopATR * atr);
   double lots = LotsForRisk(dist);
   if(lots <= 0) return;

   if(longEntry)
     {
      double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
      double sl  = NormalizeDouble(ask - dist, digits);
      if(trade.Buy(lots, _Symbol, ask, sl, 0.0, "Ameen breakout BUY") && InpVerbose)
         PrintFormat("BUY %.2f lots @ %.2f  SL %.2f  (risk %.1f%%)", lots, ask, sl, InpRiskPercent);
     }
   else if(shortEntry)
     {
      double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
      double sl  = NormalizeDouble(bid + dist, digits);
      if(trade.Sell(lots, _Symbol, bid, sl, 0.0, "Ameen breakout SELL") && InpVerbose)
         PrintFormat("SELL %.2f lots @ %.2f  SL %.2f  (risk %.1f%%)", lots, bid, sl, InpRiskPercent);
     }
  }
//+------------------------------------------------------------------+
