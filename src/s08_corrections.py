# -*- coding: utf-8 -*-
"""List every correction to the released table, one row per changed entry (results/corrections.csv)."""
import numpy as np
import pandas as pd

from common import DATA, DUPLICATES, FLUXES, LAT_SIGN, RESULTS, corrected


def main():
    a = pd.read_excel(DATA / "Global_N_Dataset.xlsx", sheet_name="Dataset_Global_N").set_index("ID")
    b = corrected().set_index("ID")
    rows = []
    F = a[FLUXES].astype(float)
    for i in DUPLICATES:
        # same site to 0.3 degrees; at least two rates within 5 %, or one rate together with soil pH and organic C
        best = None
        for j in a.index[(a.DOI != a.DOI[i]) & ((a.LATDD - a.LATDD[i]).abs() < 0.3) & ((a.LONDD - a.LONDD[i]).abs() < 0.3)]:
            if j in DUPLICATES:
                continue
            x, y = F.loc[i], F.loc[j]; ok = (x.notna() & y.notna() & (np.maximum(x, y) > 0.03)).values
            n = int((np.abs(x - y)[ok] <= 0.05 * np.maximum(x, y)[ok] + 0.006).sum())
            soil = abs(a.Soil_pH[i] - a.Soil_pH[j]) < 0.051 and abs(a.TOC[i] - a.TOC[j]) <= 0.02 * max(a.TOC[i], a.TOC[j])
            if (n >= 2 or (n >= 1 and soil)) and (best is None or n > best[0]):
                best = (n, int(ok.sum()), j, a.DOI[j])
        why = f"{best[0]} of {best[1]} rates equal those of record {best[2]} ({best[3]})" if best else "same samples as another publication"
        rows.append(dict(ID=i, DOI=a.DOI[i], entry="whole record", released="", corrected="removed", reason=why))
    for i in b.index:
        for c in ("LATDD", "Country", "KC18_MAT", "KC18_MAP", "TN", "C_N"):
            x, y = a.at[i, c], b.at[i, c]
            if c == "Country":
                if str(x).strip() != y:
                    rows.append(dict(ID=i, DOI=a.DOI[i], entry="country", released=x, corrected=y, reason="country of the study site in the original paper"))
                continue
            if pd.isna(x) or (pd.notna(y) and np.isclose(x, y)):
                continue
            nm = {"LATDD": "latitude", "KC18_MAT": "mean annual temperature", "KC18_MAP": "annual precipitation", "TN": "total N", "C_N": "C:N"}[c]
            why = {"LATDD": "site in Germany, sign reversed", "KC18_MAT": "missing value entered as zero", "KC18_MAP": "missing value entered as zero"}.get(c)
            why = "C:N above 150, not a mineral soil value" if c == "C_N" and x > 150 else why
            why = why or ("incompatible with the other two of organic C, total N and C:N" if pd.isna(y) else "recalculated from organic C and " + ("C:N" if c == "TN" else "total N"))
            rows.append(dict(ID=i, DOI=a.DOI[i], entry=nm, released=round(float(x), 3), corrected="missing" if pd.isna(y) else round(float(y), 3), reason=why))
    d = pd.DataFrame(rows); d.to_csv(RESULTS / "corrections.csv", index=False)
    print(d.groupby(["entry", "reason"]).size().to_string()[:3000]); print(len(d), "entries in", d.ID.nunique(), "records")


if __name__ == "__main__":
    main()
