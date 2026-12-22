from src.data import prepare, validate


def test_validation_passes_on_clean_data_and_catches_breakage(raw):
    assert all(validate(raw).values())
    broken = raw.copy()
    broken.loc[broken.index[broken["conversion"] == 0][0], "spend"] = 25.0
    assert not validate(broken)["spend > 0 exactly when converted"]
    broken = raw.copy()
    broken.loc[0, "recency"] = 99
    assert not validate(broken)["recency is 1 to 12 months"]


def test_every_customer_gets_an_arm_and_segments(raw):
    df = prepare(raw)
    assert set(df["arm"]) == {"control", "mens", "womens"}
    assert not (df.filter(like="seg_") == "nan").any().any()
