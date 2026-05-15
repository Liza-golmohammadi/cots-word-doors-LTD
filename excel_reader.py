import pandas as pd
import numpy as np
from pathlib import Path


COLUMN_MAP = {
    0: "quantity",
    2: "level",
    3: "door_ref",
    4: "door_type",
    5: "survey_SOW",
    6: "survey_SOH",
    7: "survey_partition",
    8: "schedule_size",
    9: "location",
    13: "door_description",
    15: "field_of_application",
    19: "fire_rating",
    24: "dB_rating",
    25: "dropseals",
    31: "leaf_width",
    33: "leaf_height",
    35: "leaf_thickness",
    71: "handing",
    72: "lock_and_latch",
    74: "primary_lock_code",
}


def _clean(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value)
    text = text.replace("\xa3", "£").replace("\xa0", " ").strip()
    return text


def read_schedule(filepath: str) -> list[dict]:
    suffix = Path(filepath).suffix.lower()
    if suffix == ".csv":
        try:
            df = pd.read_csv(filepath, header=11, dtype=str, encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(filepath, header=11, dtype=str, encoding="cp1252")
    else:
        df = pd.read_excel(
            filepath,
            header=11,
            dtype=str,
            engine="openpyxl",
        )

    # Drop rows where every cell is NaN
    df = df.dropna(how="all")

    # Last column is price
    price_col_idx = len(df.columns) - 1

    doors = []
    for _, row in df.iterrows():
        def get(col_idx):
            try:
                return _clean(row.iloc[col_idx])
            except (IndexError, KeyError):
                return ""

        door_ref = get(3)
        if not door_ref:
            continue

        item_type = "screen" if door_ref.upper().startswith("S") else "door"

        record = {
            "item_type": item_type,
            "quantity": get(0),
            "level": get(2),
            "door_ref": door_ref,
            "door_type": get(4),
            "survey_SOW": get(5),
            "survey_SOH": get(6),
            "survey_partition": get(7),
            "schedule_size": get(8),
            "location": get(9),
            "door_description": get(13),
            "field_of_application": get(15),
            "fire_rating": get(19),
            "dB_rating": get(24),
            "dropseals": get(25),
            "leaf_width": get(31),
            "leaf_height": get(33),
            "leaf_thickness": get(35),
            "handing": get(71),
            "lock_and_latch": get(72),
            "primary_lock_code": get(74),
            "price": get(price_col_idx),
        }
        doors.append(record)

    return doors
