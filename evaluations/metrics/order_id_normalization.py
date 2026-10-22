
import re


def normalize_order_id(order_id: str) -> str:
    return re.sub(r"[-\s]", "", order_id).upper()


if __name__ == "__main__":
    examples = [
        ("AB-1234", "AB1234"),
        ("ab-1234", "AB1234"),
        ("AB 1234", "AB1234"),
        ("AB-1234", "AB1235"),
    ]

    for expected, predicted in examples:
        normalized_expected = normalize_order_id(expected)
        normalized_predicted = normalize_order_id(predicted)

        print("Expected:", expected)
        print("Predicted:", predicted)
        print("Normalized expected:", normalized_expected)
        print("Normalized predicted:", normalized_predicted)
        print("Entity match:", normalized_expected == normalized_predicted)
        print()
