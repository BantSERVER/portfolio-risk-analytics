"""
(Optionnel) Met à jour les prix dans le dossier data/ depuis Yahoo Finance.

Les données du projet sont déjà fournies dans data/ : ce script sert seulement
à les rafraîchir ou à changer la période.

Lancer :  python telecharger_donnees.py
"""

from pathlib import Path

import yfinance as yf

DATE_DEBUT = "2024-07-01"
DATE_FIN = "2025-11-08"

# nom du fichier -> symbole Yahoo Finance
TICKERS = {t: t for t in ["MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JPM", "XOM", "JNJ", "PG",
                          "IEF", "BND", "LQD", "HYG", "TLT"]}
TICKERS["SP500"] = "^GSPC"
TICKERS["NASDAQ"] = "^IXIC"

dossier = Path("data")
dossier.mkdir(exist_ok=True)

for nom, symbole in TICKERS.items():
    prix = yf.download(symbole, start=DATE_DEBUT, end=DATE_FIN, auto_adjust=True, progress=False)
    if prix.empty:
        print(f"{nom} : aucune donnée reçue, fichier conservé tel quel")
        continue
    cloture = prix["Close"].squeeze().round(2)
    cloture.index.name = "Date"
    cloture.rename("Close").to_csv(dossier / f"{nom}.csv")
    print(f"{nom} : {len(cloture)} jours enregistrés")
