"""Shared class order for the five-species flower detector."""

CLASS_NAMES = (
    "Rose",
    "Marigold",
    "Allamanda_blanchetii",
    "Ixora_coccinea",
    "Crown-of-thorns",
)
NUM_CLASSES = len(CLASS_NAMES)


def validate_class_config(data: dict) -> list[str]:
    """Return the ordered names after requiring the project's exact YOLO map."""
    if not isinstance(data, dict):
        raise ValueError("data.yaml must contain a mapping with nc and names.")
    try:
        count = int(data.get("nc", len(data.get("names", []))))
    except (TypeError, ValueError) as error:
        raise ValueError("data.yaml nc must be 5.") from error
    if count != NUM_CLASSES:
        raise ValueError(f"This project expects {NUM_CLASSES} classes, data.yaml declares {count}.")

    names = data.get("names")
    if isinstance(names, dict):
        try:
            names = [names[index] if index in names else names[str(index)] for index in range(NUM_CLASSES)]
        except KeyError as error:
            raise ValueError("data.yaml names must define class IDs 0 through 4.") from error
    if not isinstance(names, list) or names != list(CLASS_NAMES):
        raise ValueError(f"data.yaml names must use this order: {', '.join(CLASS_NAMES)}")
    return names
