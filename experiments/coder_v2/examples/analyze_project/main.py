"""Print the average score per student. It has a deliberate bug: Bob has no scores."""

SCORES = {"alice": [90, 80], "bob": []}


def average(values):
    return sum(values) / len(values)


if __name__ == "__main__":
    for name, values in SCORES.items():
        print(name, average(values))
