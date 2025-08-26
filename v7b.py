import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
from binance.client import Client
from datetime import datetime

def get_binance_candles(symbol='BTCUSDT', interval='1h', start_str='1 Jan, 2020', end_str=None):
    try:
        # Initialize the client (no API key/secret needed for public data)
        client = Client()

        # Fetch the k-lines from Binance
        # The API limit is 1000 candles per request. get_historical_klines handles pagination automatically.
        klines = client.get_historical_klines(
            symbol=symbol,
            interval=interval,
            start_str=start_str,
            end_str=end_str
        )

        # Define the structure of the DataFrame
        columns = [
            'Time', 'Open', 'High', 'Low', 'Close', 'Volume',
            'Close_time', 'Quote_asset_volume', 'Number_of_trades',
            'Taker_buy_base_asset_volume', 'Taker_buy_quote_asset_volume', 'Ignore'
        ]

        # Create a DataFrame and select the essential columns
        df = pd.DataFrame(klines, columns=columns)
        df = df[['Time', 'Open', 'High', 'Low', 'Close', 'Volume']]

        # Convert data types
        df['Time'] = pd.to_datetime(df['Time'], unit='ms')
        for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
            df[col] = pd.to_numeric(df[col])

        return df

    except Exception as e:
        print(f"An error occurred: {e}")
        return None

def get_data(ticker, period, interval, file_name):
    """
    Λήψη ιστορικών δεδομένων από το Yahoo Finance και αποθήκευση σε CSV.
    Προσαρμοσμένο για να διασφαλίζει μονοεπίπεδες στήλες και ομαλοποιημένα ονόματα στηλών.
    """
    print(f"Λήψη δεδομένων για {ticker} με διάστημα {interval}...")
    # data = yf.download(ticker, period=period, interval=interval, group_by=False, auto_adjust=True)
    data = get_binance_candles(symbol=ticker, interval=interval, start_str=f"1 Jan, {datetime.now().year - 1}")
    print(data)

    # 2. Ομαλοποίηση ονομάτων στηλών
    data.columns = [col.replace(' ', '').replace('.', '').upper() for col in data.columns]

    # Μετονομάζουμε τις στήλες για να ταιριάζουν ακριβώς με αυτές που χρησιμοποιούνται στον κώδικα (πρώτο γράμμα κεφαλαίο)
    data.rename(columns={
        'TIME': 'Datetime',
        'OPEN': 'Open',
        'HIGH': 'HIGH',
        'LOW': 'LOW',
        'CLOSE': 'Close',
        'VOLUME': 'Volume',
    }, inplace=True)

    data.to_csv(file_name)
    print(f"Δεδομένα {interval} αποθηκεύτηκαν στο {file_name}")
    return data

# --- 2. Υπολογισμός Heiken Ashi Κεριών ---
def calculate_heiken_ashi(df):
    """
    Υπολογίζει τα Heiken Ashi κεριά από τα κανονικά κεριά.
    """
    df_ha = pd.DataFrame(index=df.index)
    df_ha['ha_close'] = (df['Open'] + df['HIGH'] + df['LOW'] + df['Close']) / 4

    # Ensure ha_open is calculated based on the first real open/close, then iteratively
    df_ha.loc[df.index[0], 'ha_open'] = (df['Open'].iloc[0] + df['Close'].iloc[0]) / 2

    for i in range(1, len(df)):
        df_ha.loc[df.index[i], 'ha_open'] = (df_ha['ha_open'].iloc[i-1] + df_ha['ha_close'].iloc[i-1]) / 2

    df_ha['ha_high'] = df[['HIGH', 'Open', 'Close']].max(axis=1)
    df_ha['ha_low'] = df[['LOW', 'Open', 'Close']].min(axis=1)
    return df_ha

# --- 3. Υπολογισμός MACD ---
def calculate_macd(df, fast_period, slow_period, signal_period):
    """
    Υπολογίζει τον MACD, τη γραμμή σήματος και το ιστόγραμμα MACD.
    """
    exp1 = df['Close'].ewm(span=fast_period, adjust=False).mean()
    exp2 = df['Close'].ewm(span=slow_period, adjust=False).mean()
    macd = exp1 - exp2
    signal = macd.ewm(span=signal_period, adjust=False).mean()
    histogram = macd - signal
    return macd, signal, histogram

# --- 4. Υπολογισμός EMA ---
def calculate_ema(df, periods):
    """
    Υπολογίζει τους Εκθετικούς Κινητούς Μέσους (EMA) για τις δεδομένες περιόδους.
    """
    for period in periods:
        df[f'EMA_{period}'] = df['Close'].ewm(span=period, adjust=False).mean()
    return df

# --- 5. Λογική Στρατηγικής Backtesting ---
def backtest_strategy(df, df_4h_data,
                      initial_capital=100,
                      position_size=10,
                      max_long_positions=7,
                      max_short_positions=6,
                      ha_candles_for_entry_long=2,
                      ha_candles_for_entry_short=3,
                      ha_candles_for_exit_short_4h=1,
                      losing_trades_threshold=1,
                      ha_candles_after_loss=3,
                      macd_fast_period=12,
                      macd_slow_period=26,
                      macd_signal_period=9,
                      ema_21_4h_col='EMA_21_4h', 
                      ema_50_4h_col='EMA_50_4h',
                      ema_80_4h_col='EMA_80_4h', # ΝΕΟ: EMA 80 4h
                      ema_100_4h_col='EMA_100_4h',
                      ema_120_4h_col='EMA_120_4h', # ΝΕΟ: EMA 120 4h
                      ema_200_4h_col='EMA_200_4h',
                      ema_300_4h_col='EMA_300_4h',
                      ema_400_4h_col='EMA_400_4h'
                      ):
    """
    Εκτελεί το backtesting της στρατηγικής με μόνο long θέσεις,
    επιτρέποντας πολλαπλές ταυτόχρονες θέσεις.

    Parameters:
    - df: DataFrame με τα δεδομένα 1h (πρέπει να περιέχει HA, MACD, και τους 4h EMA συγχρονισμένους).
    - df_4h_data: DataFrame με τα αρχικά 4h δεδομένα (για HA κεριά 4h).
    - initial_capital: Αρχικό κεφάλαιο
    - position_size: Μέγεθος κάθε μεμονωμένης θέσης
    - max_long_positions: Ο μέγιστος αριθμός ταυτόχρονων ανοιχτών long θέσεων.
    - max_short_positions: Ο μέγιστος αριθμός ταυτόχρονων ανοιχτών short θέσεων.
    - ha_candles_for_entry_long: Απαιτούμενα ΠΡΑΣΙΝΑ HA κεριά για είσοδο long.
    - ha_candles_for_entry_short: Απαιτούμενα ΚΟΚΚΙΝΑ HA κεριά για είσοδο short (1h).
    - ha_candles_for_exit_short_4h: Απαιτούμενα ΠΡΑΣΙΝΑ HA κεριά για έξοδο short (4h).
    - losing_trades_threshold: Πόσες συνεχόμενες ζημιογόνες θέσεις ενεργοποιούν την αυξημένη απαίτηση HA κεριών.
    - ha_candles_after_loss: Απαιτούμενα HA κεριά για είσοδο μετά από ζημιές.
    - macd_fast_period, macd_slow_period, macd_signal_period: Περίοδοι MACD για υπολογισμό του lookback.
    - ema_50_4h_col: Το όνομα της στήλης για τον 50 EMA των 4h (για έξοδο short).
    - ema_100_4h_col: Το όνομα της στήλης για τον 100 EMA των 4h (για είσοδο short).
    - ema_200_4h_col: Το όνομα της στήλης για τον 200 EMA των 4h (για είσοδο short).
    """
    capital = initial_capital

    open_positions = []

    all_trades = []
    long_trades = []
    short_trades = []

    profitable_long_closes = []
    profitable_short_closes = []

    consecutive_losing_long_trades = 0
    consecutive_losing_short_trades = 0

    total_trades = 0
    winning_trades = 0
    losing_trades = 0
    total_profit = 0
    total_loss = 0
    trade_durations = []
    capital_history = [initial_capital]

    trade_signals = []

    # Υπολογίζουμε το μέγιστο lookback που χρειαζόμαστε για τα HA κεριά 1h
    min_ha_lookback_1h = max(ha_candles_for_entry_long, ha_candles_for_entry_short, ha_candles_after_loss, 2)
    # Υπολογίζουμε το μέγιστο lookback που χρειαζόμαστε για τα HA κεριά 4h
    min_ha_lookback_4h = max(ha_candles_for_exit_short_4h, 2)

    min_macd_lookback = macd_slow_period + macd_signal_period

    # Ενημερωμένες στήλες για dropna - τώρα περιλαμβάνουν τους 21, 50, 80, 100, 120 & 200 EMA των 4h
    df_filtered = df.dropna(subset=['ha_close', 'macd', 'signal', ema_21_4h_col, ema_50_4h_col, ema_80_4h_col, ema_100_4h_col, ema_120_4h_col, ema_200_4h_col, ema_300_4h_col, ema_400_4h_col]).copy()

    if df_filtered.empty:
        print("Δεν υπάρχουν αρκετά δεδομένα για backtesting μετά την αφαίρεση των NaN από τους δείκτες και τους 4h EMA.")
        return {
            "initial_capital": initial_capital, "final_capital": initial_capital, "total_return": 0,
            "total_trades": 0, "winning_trades": 0, "losing_trades": 0, "win_rate": 0, "loss_rate": 0,
            "average_win": 0, "average_loss": 0, "profit_factor": 0, "max_drawdown": 0,
            "average_trade_duration": timedelta(0), "shortest_trade": timedelta(0), "longest_trade": timedelta(0),
            "best_trade": 0, "worst_trade": 0, "capital_history": [initial_capital], "trade_signals": [],
            "data": df,
            "long_trades_stats": {},
            "short_trades_stats": {}
        }

    # Υπολογισμός Heiken Ashi για τα 4h δεδομένα ξεχωριστά
    df_ha_4h = calculate_heiken_ashi(df_4h_data.copy())

    for i in range(len(df_filtered)):
        capital_history.append(capital)

        current_date = df_filtered.index[i]
        current_close_price = df_filtered['Close'].iloc[i]

        # Λαμβάνουμε τα HA κεριά 1h που χρειαζόμαστε για τις συνθήκες εισόδου
        ha_closes_1h = [df_filtered['ha_close'].iloc[i - k] for k in range(min_ha_lookback_1h)]
        ha_opens_1h = [df_filtered['ha_open'].iloc[i - k] for k in range(min_ha_lookback_1h)]

        # Τα τρέχοντα και προηγούμενα HA κεριά 1h
        current_ha_close_1h = ha_closes_1h[0]
        current_ha_open_1h = ha_opens_1h[0]
        prev_ha_close_1h = ha_closes_1h[1]
        prev_ha_open_1h = ha_opens_1h[1]

        # MACD values
        current_macd = df_filtered['macd'].iloc[i]
        current_signal = df_filtered['signal'].iloc[i]

        # 4h EMA values (ήδη συγχρονισμένα στο df_filtered)
        current_ema_21_4h = df_filtered[ema_21_4h_col].iloc[i]
        current_ema_50_4h = df_filtered[ema_50_4h_col].iloc[i]
        current_ema_80_4h = df_filtered[ema_80_4h_col].iloc[i]
        current_ema_100_4h = df_filtered[ema_100_4h_col].iloc[i]
        current_ema_120_4h = df_filtered[ema_120_4h_col].iloc[i]
        current_ema_200_4h = df_filtered[ema_200_4h_col].iloc[i] 
        current_ema_300_4h = df_filtered[ema_300_4h_col].iloc[i] 
        current_ema_400_4h = df_filtered[ema_400_4h_col].iloc[i] 

        # --- ΚΛΕΙΣΙΜΟ ΘΕΣΕΩΝ ---
        positions_to_keep = []
        for position in open_positions:
            if position['type'] == 'long':
                profit_loss_on_position = (current_close_price - position['entry_price']) * (position_size / position['entry_price'])


                required_red_candles = 4

                  # Συνθήκη εξόδου Long: Δύο συνεχόμενα κόκκινα Heiken Ashi κεριά 
                if current_ha_close_1h < current_ha_open_1h and \
                   prev_ha_close_1h < prev_ha_open_1h and\
                  ( () or (current_ema_100_4h<current_ema_300_4h) ):

                    exit_price = current_close_price
                    exit_date = current_date

                    capital += profit_loss_on_position
                    trade_info = {
                        'type': 'long',
                        'entry_date': position['entry_date'], 'exit_date': exit_date,
                        'entry_price': position['entry_price'], 'exit_price': exit_price,
                        'profit_loss': profit_loss_on_position
                    }
                    all_trades.append(trade_info)
                    long_trades.append(trade_info)

                    total_trades += 1

                    if profit_loss_on_position > 0:
                        winning_trades += 1
                        total_profit += profit_loss_on_position
                        profitable_long_closes.append(exit_date)
                        consecutive_losing_long_trades = 0
                        trade_signals.append({'date': current_date, 'type': 'exit_long_win', 'price': exit_price})
                    else:
                        losing_trades += 1
                        total_loss += abs(profit_loss_on_position)
                        consecutive_losing_long_trades += 1
                        trade_signals.append({'date': current_date, 'type': 'exit_long_loss', 'price': exit_price})

                    trade_durations.append((exit_date - position['entry_date']))
                else:
                    positions_to_keep.append(position)

            elif position['type'] == 'short':
                profit_loss_on_position = (position['entry_price'] - current_close_price) * (position_size / position['entry_price'])

                # Λήψη HA κεριών 4h για τη συνθήκη εξόδου
                current_4h_date = df_ha_4h.index.asof(current_date)

                if pd.isna(current_4h_date):
                    positions_to_keep.append(position)
                    continue

                current_4h_date_idx = df_ha_4h.index.get_loc(current_4h_date)

                if current_4h_date_idx >= (min_ha_lookback_4h -1):
                    ha_closes_4h = [df_ha_4h['ha_close'].iloc[current_4h_date_idx - k] for k in range(min_ha_lookback_4h)]
                    ha_opens_4h = [df_ha_4h['ha_open'].iloc[current_4h_date_idx - k] for k in range(min_ha_lookback_4h)]

                    # Συνάρτηση ελέγχου συνεχόμενων πράσινων κεριών Heiken Ashi 4h
                    def are_n_consecutive_green_ha_4h(n, ha_closes_list_4h, ha_opens_list_4h):
                        if len(ha_closes_list_4h) < n:
                            return False
                        for k in range(n):
                            if ha_closes_list_4h[k] <= ha_opens_list_4h[k]:
                                return False
                        return True



                    # Συνθήκη εξόδου Short: 1 πράσινο HA 4h ΚΕΡΙ Ή τιμή πάνω από 50 EMA των 4h
                    exit_condition_ha = are_n_consecutive_green_ha_4h(ha_candles_for_exit_short_4h, ha_closes_4h, ha_opens_4h)
                    exit_condition_ema = (current_close_price > current_ema_300_4h)
                    exit_condition_ema2 = (current_ema_80_4h> current_ema_400_4h)
 
                    if (exit_condition_ha ):

                        exit_price = current_close_price
                        exit_date = current_date

                        capital += profit_loss_on_position
                        trade_info = {
                            'type': 'short',
                            'entry_date': position['entry_date'], 'exit_date': exit_date,
                            'entry_price': position['entry_price'], 'exit_price': exit_price,
                            'profit_loss': profit_loss_on_position
                        }
                        all_trades.append(trade_info)
                        short_trades.append(trade_info)

                        total_trades += 1

                        if profit_loss_on_position > 0:
                            winning_trades += 1
                            total_profit += profit_loss_on_position
                            profitable_short_closes.append(exit_date)
                            consecutive_losing_short_trades = 0
                            trade_signals.append({'date': current_date, 'type': 'exit_short_win', 'price': exit_price})
                        else:
                            losing_trades += 1
                            total_loss += abs(profit_loss_on_position)
                            consecutive_losing_short_trades += 1
                            trade_signals.append({'date': current_date, 'type': 'exit_short_loss', 'price': exit_price})

                        trade_durations.append((exit_date - position['entry_date']))
                    else:
                        positions_to_keep.append(position)
                else:
                    positions_to_keep.append(position)

        open_positions = positions_to_keep

        # --- ΑΝΟΙΓΜΑ ΝΕΩΝ ΘΕΣΕΩΝ ---
        current_long_positions = sum(1 for p in open_positions if p['type'] == 'long')
        current_short_positions = sum(1 for p in open_positions if p['type'] == 'short')

        # Καθορίζουμε τον απαιτούμενο αριθμό HA κεριών 1h βάση των παραμέτρων
        required_green_candles_1h = ha_candles_after_loss if consecutive_losing_long_trades >= losing_trades_threshold else ha_candles_for_entry_long
        required_red_candles_1h = ha_candles_after_loss if consecutive_losing_short_trades >= losing_trades_threshold else ha_candles_for_entry_short

        # Συνάρτηση ελέγχου συνεχόμενων πράσινων κεριών Heiken Ashi (για 1h)
        def are_n_consecutive_green_ha(n, ha_closes_list, ha_opens_list):
            if len(ha_closes_list) < n:
                return False
            for k in range(n):
                if ha_closes_list[k] <= ha_opens_list[k]:
                    return False
            return True

        # Συνάρτηση ελέγχου συνεχόμενων κόκκινων κεριών Heiken Ashi (για 1h)
        def are_n_consecutive_red_ha(n, ha_closes_list, ha_opens_list):
            if len(ha_closes_list) < n:
                return False
            for k in range(n):
                if ha_closes_list[k] >= ha_opens_list[k]:
                    return False
            return True


        # Συνθήκη εισόδου Long
        if capital >= position_size and \
           current_long_positions < max_long_positions and \
           current_close_price >current_ema_50_4h and current_ema_50_4h > current_ema_100_4h  :



            #if are_n_consecutive_green_ha(required_green_candles_1h, ha_closes_1h, ha_opens_1h):
                entry_price = current_close_price
                entry_date = current_date
                open_positions.append({'type': 'long', 'entry_price': entry_price, 'entry_date': entry_date})
                trade_signals.append({'date': current_date, 'type': 'buy', 'price': entry_price})
                consecutive_losing_long_trades = 0

        # Συνθήκη εισόδου Short
        elif capital >= position_size and \
             current_short_positions < max_short_positions and \
             ((current_ema_50_4h< current_ema_100_4h and current_macd < current_signal)  or\
             (current_close_price< current_ema_50_4h and current_macd < current_signal)):



            if are_n_consecutive_red_ha(required_red_candles_1h, ha_closes_1h, ha_opens_1h):
                entry_price = current_close_price
                entry_date = current_date
                open_positions.append({'type': 'short', 'entry_price': entry_price, 'entry_date': entry_date})
                trade_signals.append({'date': current_date, 'type': 'short_entry', 'price': entry_price})
                consecutive_losing_short_trades = 0

    # --- Κλείσιμο Οποιασδήποτε Ανοιχτής Θέσης στο Τέλος των Δεδομένων ---
    for position in open_positions:
        exit_price = df_filtered['Close'].iloc[-1]
        exit_date = df_filtered.index[-1]

        if position['type'] == 'long':
            profit_loss_on_position = (exit_price - position['entry_price']) * (position_size / position['entry_price'])
            trade_info = {
                'type': 'long', 'entry_date': position['entry_date'], 'exit_date': exit_date,
                'entry_price': position['entry_price'], 'exit_price': exit_price, 'profit_loss': profit_loss_on_position
            }
            long_trades.append(trade_info)
            if profit_loss_on_position > 0:
                trade_signals.append({'date': exit_date, 'type': 'exit_long_win', 'price': exit_price})
            else:
                trade_signals.append({'date': exit_date, 'type': 'exit_long_loss', 'price': exit_price})
        elif position['type'] == 'short':
            profit_loss_on_position = (position['entry_price'] - exit_price) * (position_size / position['entry_price'])
            trade_info = {
                'type': 'short', 'entry_date': position['entry_date'], 'exit_date': exit_date,
                'entry_price': position['entry_price'], 'exit_price': exit_price, 'profit_loss': profit_loss_on_position
            }
            short_trades.append(trade_info)
            if profit_loss_on_position > 0:
                trade_signals.append({'date': exit_date, 'type': 'exit_short_win', 'price': exit_price})
            else:
                trade_signals.append({'date': exit_date, 'type': 'exit_short_loss', 'price': exit_price})

        capital += profit_loss_on_position
        all_trades.append(trade_info)
        total_trades += 1
        if profit_loss_on_position > 0:
            winning_trades += 1
            total_profit += profit_loss_on_position
        else:
            losing_trades += 1
            total_loss += abs(profit_loss_on_position)
        trade_durations.append((exit_date - position['entry_date']))

    final_capital = capital
    total_return = (final_capital - initial_capital) / initial_capital * 100

    avg_win = total_profit / winning_trades if winning_trades > 0 else 0
    avg_loss = total_loss / losing_trades if losing_trades > 0 else 0
    profit_factor = total_profit / total_loss if total_loss > 0 else np.inf

    peak = initial_capital
    max_drawdown = 0
    for c in capital_history:
        if c > peak:
            peak = c
        drawdown = (peak - c) / peak
        if drawdown > max_drawdown:
            max_drawdown = drawdown

    trade_durations_td = [timedelta(seconds=s) for s in trade_durations]
    avg_trade_duration = sum(trade_durations_td, timedelta(0)) / len(trade_durations_td) if trade_durations_td else timedelta(0)

    shortest_trade = min(trade_durations_td) if trade_durations_td else timedelta(0)
    longest_trade = max(trade_durations_td) if trade_durations_td else timedelta(0)

    best_trade_profit = max([t['profit_loss'] for t in all_trades]) if all_trades else 0
    worst_trade_profit = min([t['profit_loss'] for t in all_trades]) if all_trades else 0

    long_winning_trades = sum(1 for t in long_trades if t['profit_loss'] > 0)
    long_losing_trades = sum(1 for t in long_trades if t['profit_loss'] <= 0)
    long_total_profit = sum(t['profit_loss'] for t in long_trades if t['profit_loss'] > 0)
    long_total_loss = sum(abs(t['profit_loss']) for t in long_trades if t['profit_loss'] <= 0)

    short_winning_trades = sum(1 for t in short_trades if t['profit_loss'] > 0)
    short_losing_trades = sum(1 for t in short_trades if t['profit_loss'] <= 0)
    short_total_profit = sum(t['profit_loss'] for t in short_trades if t['profit_loss'] > 0)
    short_total_loss = sum(abs(t['profit_loss']) for t in short_trades if t['profit_loss'] <= 0)


    return {
        "initial_capital": initial_capital,
        "final_capital": final_capital,
        "total_return": total_return,
        "total_trades": total_trades,
        "winning_trades": winning_trades,
        "losing_trades": losing_trades,
        "win_rate": (winning_trades / total_trades * 100) if total_trades > 0 else 0,
        "loss_rate": (losing_trades / total_trades * 100) if total_trades > 0 else 0,
        "average_win": avg_win,
        "average_loss": avg_loss,
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown * 100,
        "average_trade_duration": avg_trade_duration,
        "shortest_trade": shortest_trade,
        "longest_trade": longest_trade,
        "best_trade": best_trade_profit,
        "worst_trade": worst_trade_profit,
        "capital_history": capital_history,
        "trade_signals": trade_signals,
        "data": df_filtered,
        "long_trades_stats": {
            "total": len(long_trades),
            "winning": long_winning_trades,
            "losing": long_losing_trades,
            "win_rate": (long_winning_trades / len(long_trades) * 100) if len(long_trades) > 0 else 0,
            "total_profit": long_total_profit,
            "total_loss": long_total_loss,
            "avg_win": long_total_profit / long_winning_trades if long_winning_trades > 0 else 0,
            "avg_loss": long_total_loss / long_losing_trades if long_losing_trades > 0 else 0,
        },
        "short_trades_stats": {
            "total": len(short_trades),
            "winning": short_winning_trades,
            "losing": short_losing_trades,
            "win_rate": (short_winning_trades / len(short_trades) * 100) if len(short_trades) > 0 else 0,
            "total_profit": short_total_profit,
            "total_loss": short_total_loss,
            "avg_win": short_total_profit / short_winning_trades if short_winning_trades > 0 else 0,
            "avg_loss": short_total_loss / short_losing_trades if short_losing_trades > 0 else 0,
        }
    }

# --- 6. Συνάρτηση Οπτικοποίησης ---
def plot_results(results):
    """
    Παρουσιάζει γραφήματα της τιμής του BTC με σήματα συναλλαγών και του συνολικού κεφαλαίου.
    """
    df = results['data']
    trade_signals = results['trade_signals']
    capital_history = results['capital_history']

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 12), sharex=True, gridspec_kw={'height_ratios': [3, 1]})

    ax1.plot(df.index, df['Close'], label=ticker+' Close Price (1h)', color='blue', alpha=0.7)

    # Plot 4h EMAs
    ax1.plot(df.index, df['EMA_50_4h'], label='50 EMA (4h)', color='orange', alpha=0.8, linestyle='--')
    ax1.plot(df.index, df['EMA_100_4h'], label='100 EMA (4h)', color='purple', alpha=0.8, linestyle='--')
    ax1.plot(df.index, df['EMA_200_4h'], label='200 EMA (4h)', color='grey', alpha=0.8, linestyle='--')


    # Σήματα Long (Αγορά / Κλείσιμο)
    buy_signals = [s for s in trade_signals if s['type'] == 'buy']
    exit_long_win_signals = [s for s in trade_signals if s['type'] == 'exit_long_win']
    exit_long_loss_signals = [s for s in trade_signals if s['type'] == 'exit_long_loss']

    if buy_signals:
        ax1.scatter([s['date'] for s in buy_signals], [s['price'] for s in buy_signals],
                    marker='^', color='green', s=100, label='Long Entry', zorder=5)
    if exit_long_win_signals:
        ax1.scatter([s['date'] for s in exit_long_win_signals], [s['price'] for s in exit_long_win_signals],
                    marker='v', color='darkgreen', s=100, label='Long Exit (Win)', zorder=5)
    if exit_long_loss_signals:
        ax1.scatter([s['date'] for s in exit_long_loss_signals], [s['price'] for s in exit_long_loss_signals],
                    marker='v', color='yellow', s=100, label='Long Exit (Loss)', zorder=5)

    # Σήματα Short
    short_entry_signals = [s for s in trade_signals if s['type'] == 'short_entry']
    exit_short_win_signals = [s for s in trade_signals if s['type'] == 'exit_short_win']
    exit_short_loss_signals = [s for s in trade_signals if s['type'] == 'exit_short_loss']

    if short_entry_signals:
        ax1.scatter([s['date'] for s in short_entry_signals], [s['price'] for s in short_entry_signals],
                    marker='v', color='red', s=100, label='Short Entry', zorder=5)
    if exit_short_win_signals:
        ax1.scatter([s['date'] for s in exit_short_win_signals], [s['price'] for s in exit_short_win_signals],
                    marker='^', color='darkred', s=100, label='Short Exit (Win)', zorder=5)
    if exit_short_loss_signals:
        ax1.scatter([s['date'] for s in exit_short_loss_signals], [s['price'] for s in exit_short_loss_signals],
                    marker='^', color='orange', s=100, label='Short Exit (Loss)', zorder=5)

    ax1.set_title(ticker+' Price with Long & Short Trade Signals & 4h EMAs')
    ax1.set_ylabel('Price (USDT)')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(df.index, capital_history[1:len(df.index) + 1], label='Capital History', color='purple')

    ax2.set_title('Total Capital Over Time')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Capital (EUR)')
    ax2.legend()
    ax2.grid(True)

    fig.autofmt_xdate()
    plt.tight_layout()

    save_plot_high_res(fig, "BTC_USDT_Strategy_Plot_Long_and_Short.png", dpi=300)

    plt.show()

# --- 7. Συνάρτηση Αποθήκευσης Διαγράμματος σε Υψηλή Ανάλυση ---
def save_plot_high_res(fig, filename, dpi=300):
    """
    Αποθηκεύει το διάγραμμα σε αρχείο εικόνας με υψηλή ανάλυση.
    """
    try:
        print(f"Αποθηκεύοντας διάγραμμα με ανάλυση: {fig.get_size_inches()[0]*dpi:.0f}x{fig.get_size_inches()[1]*dpi:.0f} pixels.")
        fig.savefig(filename, dpi=dpi, bbox_inches='tight')
        print(f"\nΔιάγραμμα αποθηκεύτηκε σε υψηλή ανάλυση ως '{filename}'.")
    except Exception as e:
        print(f"\nΣφάλμα κατά την αποθήκευση του διαγράμματος: {e}")


# --- Κύριο μέρος του προγράμματος ---
# --- Κύριο μέρος του προγράμματος ---
t1 = "BTCUSDT"
t2 = "ETH-USD"
t3 = "SOL-USD"
t4 = "XRP-USD"
t5 = "ADA-USD"
t6 = "AVAX-USD"
t7 = "ETH-BTC"
t8 = "SOL-ETH"
t9 = "DOT-BTC"

if __name__ == "__main__":
    ticker = t1
    period = "1y"

    # --- ΠΑΡΑΜΕΤΡΟΠΟΙΗΣΗ ΣΤΡΑΤΗΓΙΚΗΣ ---
    data_interval_1h = "1h"
    data_interval_4h = "4h"

    # Παράμετροι Heiken Ashi για είσοδο
    ha_candles_for_entry_long = 2
    ha_candles_for_entry_short = 3

    # ΝΕΑ ΠΑΡΑΜΕΤΡΟΣ: πόσα πράσινα 4h HA κεριά απαιτούνται για έξοδο short
    ha_candles_for_exit_short_4h = 1

    losing_trades_threshold = 1
    ha_candles_after_loss = 3

    # Παράμετροι MACD
    macd_fast_period = 8
    macd_slow_period = 18
    macd_signal_period = 9

    # Παράμετροι Διαχείρισης Θέσεων
    initial_capital = 100
    position_size = 10
    max_long_concurrent_positions = 6
    max_short_concurrent_positions = 6

    # --- ΤΕΛΟΣ ΠΑΡΑΜΕΤΡΟΠΟΙΗΣΗΣ ---

    csv_file_1h = f"BTC_USDT_{data_interval_1h}_data.csv"
    csv_file_4h = f"BTC_USDT_{data_interval_4h}_data.csv"

    # Λήψη δεδομένων 1h
    df_1h = get_data(ticker, period, data_interval_1h, csv_file_1h)

    # Λήψη δεδομένων 4h
    df_4h = get_data(ticker, period, data_interval_4h, csv_file_4h)

    if df_1h is not None and not df_1h.empty and df_4h is not None and not df_4h.empty:
        # Υπολογισμός EMA για τα 4h δεδομένα
        ema_periods_4h = [21, 50, 80,100,120, 200, 300, 400]
        df_4h = calculate_ema(df_4h, ema_periods_4h)

        # Συγχρονισμός των 4h EMA με τα 1h δεδομένα
        print("\nΣυγχρονισμός 4h EMA με δεδομένα 1h...")
        df_merged = df_1h.copy()

        for period in ema_periods_4h:
            ema_col_name = f'EMA_{period}'
            df_merged[f'{ema_col_name}_{data_interval_4h}'] = df_4h[ema_col_name].reindex(df_merged.index, method='ffill')

        # Έλεγχος για NaN σε όλους τους απαραίτητους EMA
        # Τώρα συμπεριλαμβάνουμε και τον 200 EMA για τον έλεγχο NaN
        initial_rows_before_4h_ema_21 = df_merged[df_merged[f'EMA_21_{data_interval_4h}'].isna()].shape[0]
        initial_rows_before_4h_ema_50 = df_merged[df_merged[f'EMA_50_{data_interval_4h}'].isna()].shape[0]
        initial_rows_before_4h_ema_80 = df_merged[df_merged[f'EMA_80_{data_interval_4h}'].isna()].shape[0]
        initial_rows_before_4h_ema_100 = df_merged[df_merged[f'EMA_100_{data_interval_4h}'].isna()].shape[0]
        initial_rows_before_4h_ema_120 = df_merged[df_merged[f'EMA_120_{data_interval_4h}'].isna()].shape[0]
        initial_rows_before_4h_ema_200 = df_merged[df_merged[f'EMA_200_{data_interval_4h}'].isna()].shape[0]
        initial_rows_before_4h_ema_300 = df_merged[df_merged[f'EMA_300_{data_interval_4h}'].isna()].shape[0]
        initial_rows_before_4h_ema_400 = df_merged[df_merged[f'EMA_400_{data_interval_4h}'].isna()].shape[0]

        # Λαμβάνουμε τον μέγιστο αριθμό γραμμών που αφαιρέθηκαν για να καλύψουμε όλους τους EMA
        max_initial_rows_removed = max(initial_rows_before_4h_ema_21, initial_rows_before_4h_ema_50,initial_rows_before_4h_ema_80,initial_rows_before_4h_ema_100,initial_rows_before_4h_ema_120, initial_rows_before_4h_ema_200)

        if max_initial_rows_removed > 0:
            print(f"Αφαιρέθηκαν {max_initial_rows_removed} αρχικές γραμμές από τα δεδομένα 1h λόγω μη διαθέσιμων 4h EMAs (50, 100 ή 200).")

        # Υπολογισμός Heiken Ashi και MACD στα 1h δεδομένα (το df_merged)
        df_ha = calculate_heiken_ashi(df_merged.copy())
        df_merged = df_merged.join(df_ha)

        df_merged['macd'], df_merged['signal'], df_merged['histogram'] = calculate_macd(df_merged, macd_fast_period, macd_slow_period, macd_signal_period)

        # Τελικό dropna για όλους τους δείκτες που χρησιμοποιούνται
        cols_to_check_for_nan = [
            'ha_close', 'ha_open', 'ha_high', 'ha_low',
            'macd', 'signal',
            f'EMA_21_{data_interval_4h}', f'EMA_50_{data_interval_4h}',f'EMA_80_{data_interval_4h}',f'EMA_100_{data_interval_4h}',f'EMA_120_{data_interval_4h}', f'EMA_200_{data_interval_4h}'
        ]
        df_merged.dropna(subset=cols_to_check_for_nan, inplace=True)

        if df_merged.empty:
            print("Μετά την επεξεργασία και τον καθαρισμό, το DataFrame είναι άδειο. Πιθανώς δεν υπάρχουν αρκετά δεδομένα για backtesting.")
        else:
            print(f"Δεδομένα για backtesting: {len(df_merged)} κεριά.")
            print("\nΕκτέλεση Backtest...")
            results = backtest_strategy(df_merged,
                                        df_4h,
                                        initial_capital=initial_capital,
                                        position_size=position_size,
                                        max_long_positions=max_long_concurrent_positions,
                                        max_short_positions=max_short_concurrent_positions,
                                        ha_candles_for_entry_long=ha_candles_for_entry_long,
                                        ha_candles_for_entry_short=ha_candles_for_entry_short,
                                        ha_candles_for_exit_short_4h=ha_candles_for_exit_short_4h,
                                        losing_trades_threshold=losing_trades_threshold,
                                        ha_candles_after_loss=ha_candles_after_loss,
                                        macd_fast_period=macd_fast_period,
                                        macd_slow_period=macd_slow_period,
                                        macd_signal_period=macd_signal_period,
                                        ema_21_4h_col=f'EMA_21_{data_interval_4h}',
                                        ema_50_4h_col=f'EMA_50_{data_interval_4h}',
                                        ema_80_4h_col=f'EMA_80_{data_interval_4h}',
                                        ema_100_4h_col=f'EMA_100_{data_interval_4h}',
                                        ema_120_4h_col=f'EMA_120_{data_interval_4h}',
                                        ema_200_4h_col=f'EMA_200_{data_interval_4h}',
                                        ema_300_4h_col=f'EMA_300_{data_interval_4h}', 
                                        ema_400_4h_col=f'EMA_400_{data_interval_4h}' 
                                        ) 

            # --- Συνολικά Αποτελέσματα Backtest ---
            print("\n--- Συνολικά Αποτελέσματα Backtest (Long & Short Θέσεις) ---")
            print(f"Initial Capital: {results['initial_capital']:.2f} EUR")
            print(f"Final Capital: {results['final_capital']:.2f} EUR")
            print(f"Total Return: {results['total_return']:.2f}%")
            print("\n")
            print(f"Total Trades: {results['total_trades']}")
            print(f"Winning Trades: {results['winning_trades']} ({results['win_rate']:.2f}%)")
            print(f"Losing Trades: {results['losing_trades']} ({results['loss_rate']:.2f}%)")
            print("\n")
            print(f"Average Win: {results['average_win']:.2f} EUR")
            print(f"Average Loss: {results['average_loss']:.2f} EUR")
            print(f"Profit Factor: {results['profit_factor']:.2f}")
            print(f"Max Drawdown: {results['max_drawdown']:.2f}%")
            print("\n")
            print(f"Average Trade Duration: {results['average_trade_duration']}")
            print(f"Shortest Trade: {results['shortest_trade']}")
            print(f"Longest Trade: {results['longest_trade']}")
            print("\n")
            print(f"Best Trade: {results['best_trade']:.2f} EUR")
            print(f"Worst Trade: {results['worst_trade']:.2f} EUR")

            # --- Αποτελέσματα Long Θέσεων ---
            print("\n--- Αποτελέσματα Long Θέσεων ---")
            long_stats = results['long_trades_stats']
            print(f"Total Long Trades: {long_stats['total']}")
            print(f"Long Winning Trades: {long_stats['winning']} ({long_stats['win_rate']:.2f}%)")
            print(f"Long Losing Trades: {long_stats['losing']} ({100 - long_stats['win_rate']:.2f}%)")
            print(f"Long Total Profit: {long_stats['total_profit']:.2f} EUR")
            print(f"Long Total Loss: {long_stats['total_loss']:.2f} EUR")
            print(f"Long Average Win: {long_stats['avg_win']:.2f} EUR")
            print(f"Long Average Loss: {long_stats['avg_loss']:.2f} EUR")

            # --- Αποτελέσματα Short Θέσεων ---
            print("\n--- Αποτελέσματα Short Θέσεων ---")
            short_stats = results['short_trades_stats']
            print(f"Total Short Trades: {short_stats['total']}")
            print(f"Short Winning Trades: {short_stats['winning']} ({short_stats['win_rate']:.2f}%)")
            print(f"Short Losing Trades: {short_stats['losing']} ({100 - short_stats['win_rate']:.2f}%)")
            print(f"Short Total Profit: {short_stats['total_profit']:.2f} EUR")
            print(f"Short Total Loss: {short_stats['total_loss']:.2f} EUR")
            print(f"Short Average Win: {short_stats['avg_win']:.2f} EUR")
            print(f"Short Average Loss: {short_stats['avg_loss']:.2f} EUR")

            # Οπτικοποίηση
            plot_results(results)
    else:
        print("Δεν ήταν δυνατή η λήψη ή η επεξεργασία των δεδομένων για backtesting.")