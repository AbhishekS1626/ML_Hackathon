"""Member 4: which districts could send grain to which. Simple arithmetic, no model."""
import pandas as pd


def plan_transfers(table, level):
    """Suggest moves that bring districts up to level x forecast demand.

    table: one month, sorted by priority, so the most urgent district is served first.
    A district only gives what it has above the same level. The biggest surplus gives first, to keep moves few.
    Returns the moves, and what each district still needs after them.
    """
    gap = table.set_index("district")["available_stock"] - level * table.set_index("district")["forecast_qty"]
    spare, need = gap[gap > 0].sort_values(ascending=False), -gap[gap < 0]
    moves = []
    for receiver in need.index:
        for giver in spare.index:
            tonnes = min(spare[giver], need[receiver])
            if tonnes > 0:
                moves.append({"from": giver, "to": receiver, "tonnes": tonnes})
                spare[giver] -= tonnes
                need[receiver] -= tonnes
    return pd.DataFrame(moves, columns=["from", "to", "tonnes"]), need[need > 0]
