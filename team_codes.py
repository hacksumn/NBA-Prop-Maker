"""Canonical NBA codes shared by schedules, totals and injury feeds."""
ESPN_TEAM_ABBR_ALIASES = {
    'GS': 'GSW', 'NO': 'NOP', 'NY': 'NYK', 'SA': 'SAS', 'UTAH': 'UTA', 'WSH': 'WAS',
}
NBA_TEAM_TRICODES = frozenset({
    'ATL', 'BKN', 'BOS', 'CHA', 'CHI', 'CLE', 'DAL', 'DEN', 'DET', 'GSW',
    'HOU', 'IND', 'LAC', 'LAL', 'MEM', 'MIA', 'MIL', 'MIN', 'NOP', 'NYK',
    'OKC', 'ORL', 'PHI', 'PHX', 'POR', 'SAC', 'SAS', 'TOR', 'UTA', 'WAS',
})


def canonical_team_code(value):
    """Normalize known ESPN aliases; unknown codes are left visible to callers."""
    code = str(value or '').strip().upper()
    return ESPN_TEAM_ABBR_ALIASES.get(code, code)
