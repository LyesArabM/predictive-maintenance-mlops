from api.schemas import MODEL_COLUMNS, Reading
from pydantic import ValidationError
import pytest

# A valid reading, used as the base of every test.
OK = {
    "type": "M",
    "air_temperature_k": 300,
    "process_temperature_k": 310.5,
    "rotational_speed_rpm": 1500,
    "torque_nm": 40,
    "tool_wear_min": 50,
}


def test_valid_reading():
    assert Reading(**OK).type == "M"


# Each invalid value must be rejected by the schema.
@pytest.mark.parametrize(
    "field,value",
    [
        ("type", "X"),
        ("air_temperature_k", 500),
        ("rotational_speed_rpm", 10),
        ("torque_nm", -1),
        ("tool_wear_min", 1000),
    ],
)
def test_invalid_values_are_rejected(field, value):
    with pytest.raises(ValidationError):
        Reading(**{**OK, field: value})


def test_missing_field_is_rejected():
    bad = {k: v for k, v in OK.items() if k != "torque_nm"}
    with pytest.raises(ValidationError):
        Reading(**bad)


# Every API field must have a matching model column, and nothing else.
def test_mapping_covers_all_fields():
    assert set(MODEL_COLUMNS) == set(Reading.model_fields)
