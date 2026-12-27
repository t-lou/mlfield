from inventory import total_value


def test_quantity_counts():
    assert total_value([{"price": 2, "quantity": 3}, {"price": 5, "quantity": 1}]) == 11


def test_empty():
    assert total_value([]) == 0
