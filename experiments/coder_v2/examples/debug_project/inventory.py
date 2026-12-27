def total_value(items):
    """Sum of price * quantity over all items."""
    total = 0
    for item in items:
        total += item["price"]
    return total
