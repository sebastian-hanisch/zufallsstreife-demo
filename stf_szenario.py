"""Netzschlüssel -> Netz."""

import stf_netze as N


def netz_zum_schluessel(schluessel: str) -> N.Netz:
    if schluessel == "hand2":
        return N.handnetz(2)
    if schluessel == "hand1":
        return N.handnetz(1)
    if schluessel.startswith("halle") and schluessel[5:].isdigit():
        return N.gitter(int(schluessel[5:]))
    if schluessel == "hallen33":
        return N.zwei_hallen_k(3, 2)
    if schluessel == "baum":
        return N.binaerbaum(4)
    raise ValueError(f"unbekanntes Netz {schluessel}")


def anzeigename(schluessel: str) -> str:
    if schluessel.startswith("halle") and schluessel[5:].isdigit():
        return f"Halle {schluessel[5:]}×{schluessel[5:]}"
    return {"hand2": "Handnetz, zwei Türen", "hand1": "Handnetz, eine Tür", "hallen33": "Zwei Hallen 3×3, zwei Türen",
            "baum": "Verzweigte Gänge (Baum)"}[schluessel]
