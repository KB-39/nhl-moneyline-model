# ASSUMPTION: 25% Fractional Kelly is used as standard bankroll preservation.
# ASSUMPTION: Pre-registered betting gate requires Edge > 1% (0.01) and EV > 0 to place a bet.

def american_to_prob(odds: int) -> float:
    if odds == 0: 
        return 0.0
    if odds > 0:
        return 100.0 / (odds + 100.0)
    else:
        return abs(odds) / (abs(odds) + 100.0)

def remove_vig(home_odds: int, away_odds: int):
    p_home = american_to_prob(home_odds)
    p_away = american_to_prob(away_odds)
    total = p_home + p_away
    # Multiplicative normalization
    return p_home / total, p_away / total

def decimal_odds(odds: int) -> float:
    if odds > 0:
        return (odds / 100.0) + 1.0
    else:
        return (100.0 / abs(odds)) + 1.0

def calculate_ev(prob: float, odds: int) -> float:
    # EV = (Win Probability * Potential Profit) - (Loss Probability * 1 Unit Stake)
    b = decimal_odds(odds) - 1.0
    return (prob * b) - ((1.0 - prob) * 1.0)

def calculate_kelly(prob: float, odds: int, fraction: float = 0.25) -> float:
    b = decimal_odds(odds) - 1.0
    f_star = (prob * b - (1.0 - prob)) / b
    if f_star <= 0:
        return 0.0
    return f_star * fraction

def evaluate_game(home_model_prob: float, home_odds: int, away_odds: int):
    home_no_vig, away_no_vig = remove_vig(home_odds, away_odds)
    away_model_prob = 1.0 - home_model_prob

    home_edge = home_model_prob - home_no_vig
    away_edge = away_model_prob - away_no_vig

    home_ev = calculate_ev(home_model_prob, home_odds)
    away_ev = calculate_ev(away_model_prob, away_odds)

    bet = "PASS"
    units = 0.0

    # Decision Gate: Require strictly > 0 EV and > 1% edge
    if home_ev > 0 and home_edge > 0.01:
        bet = "PAPER_BET_HOME"
        units = calculate_kelly(home_model_prob, home_odds)
    elif away_ev > 0 and away_edge > 0.01:
        bet = "PAPER_BET_AWAY"
        units = calculate_kelly(away_model_prob, away_odds)

    return {
        "home_no_vig_prob": round(home_no_vig, 4),
        "away_no_vig_prob": round(away_no_vig, 4),
        "home_edge": round(home_edge, 4),
        "away_edge": round(away_edge, 4),
        "home_ev": round(home_ev, 4),
        "away_ev": round(away_ev, 4),
        "bet": bet,
        "units": round(units, 4)
    }
