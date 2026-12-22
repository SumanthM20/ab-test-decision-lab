"""Download, validate and load the Hillstrom e-mail experiment."""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "hillstrom.csv"
REPORTS = ROOT / "reports"
URL = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"

ARMS = {"No E-Mail": "control", "Mens E-Mail": "mens", "Womens E-Mail": "womens"}
TREATMENTS = ["mens", "womens"]
COVARIATES = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]


def config(name: str = "analysis") -> dict:
    return yaml.safe_load((ROOT / "config" / f"{name}.yaml").read_text())


def download() -> None:
    """Fetch once. The source is plain http, so the checksum is what guarantees the content."""
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("Downloaded file does not match the expected checksum")
        RAW.write_bytes(content)
    elif hashlib.sha256(RAW.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{RAW} does not match the expected checksum; delete it and rerun")


def validate(df: pd.DataFrame) -> dict[str, bool]:
    """Checks on the raw frame. Every value should be True."""
    bounds = df["history_segment"].map(HISTORY_BOUNDS)
    low, high = bounds.str[0].astype(float), bounds.str[1].astype(float)
    return {
        "no missing values": not df.isna().any().any(),
        "only the three known arms": set(df["segment"]) == set(ARMS),
        "flags are 0/1": df[["mens", "womens", "newbie", "visit", "conversion"]].isin([0, 1]).all().all(),
        "recency is 1 to 12 months": df["recency"].between(1, 12).all(),
        "history is positive": (df["history"] > 0).all(),
        "history agrees with history_segment": df["history"].between(low, high).all(),
        "every customer bought mens or womens": (df["mens"] + df["womens"] > 0).all(),
        "spend is never negative": (df["spend"] >= 0).all(),
        "spend > 0 exactly when converted": ((df["spend"] > 0) == (df["conversion"] == 1)).all(),
        "every conversion has a visit": (df["conversion"] <= df["visit"]).all(),
    }


HISTORY_BOUNDS = {
    "1) $0 - $100": (0, 100),
    "2) $100 - $200": (100, 200),
    "3) $200 - $350": (200, 350),
    "4) $350 - $500": (350, 500),
    "5) $500 - $750": (500, 750),
    "6) $750 - $1,000": (750, 1000),
    "7) $1,000 +": (1000, np.inf),
}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add the arm label and the pre-specified segments. Every input is measured before the e-mail."""
    return df.assign(
        arm=df["segment"].map(ARMS),
        seg_newbie=df["newbie"].map({0: "existing", 1: "new"}),
        seg_channel=df["channel"],
        seg_history=pd.cut(df["history"], [0, 100, 350, np.inf], labels=["<$100", "$100-350", ">$350"]).astype(str),
        seg_bought=np.select([df["womens"] == 0, df["mens"] == 0], ["mens only", "womens only"], "both"),
        seg_recency=pd.cut(df["recency"], [0, 4, 8, 12], labels=["1-4 mo", "5-8 mo", "9-12 mo"]).astype(str),
    )


def load() -> pd.DataFrame:
    download()
    return prepare(pd.read_csv(RAW))


def main() -> None:
    download()
    df = pd.read_csv(RAW)
    checks = validate(df)
    REPORTS.mkdir(exist_ok=True)
    pd.Series(checks, name="passed").rename_axis("check").to_csv(REPORTS / "validation.csv")
    print(f"{len(df):,} rows")
    for name, ok in checks.items():
        print("PASS" if ok else "FAIL", name)
    # Printed, not failed: there is no customer id, so identical rows can be different people.
    print(f"{df.duplicated().sum():,} rows repeat an earlier row; {(df['spend'] == df['spend'].max()).sum()} rows at "
          f"the ${df['spend'].max():.0f} maximum spend")
    if not all(checks.values()):
        raise SystemExit("Validation failed")


if __name__ == "__main__":
    main()
