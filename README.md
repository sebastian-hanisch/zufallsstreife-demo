# Zufall oder Rundtour? – Streife als Irrfahrt auf Netzen – Streamlit-Demo

<!-- TODO nach dem Deploy: direkt hierher den Live-Link setzen (Leerzeile davor und danach):
**[→ Demo live ausprobieren](https://sebastianhanisch-zufallsstreife-demo.streamlit.app/)** -->

Eine Demo der Reihe „Irrfahrten auf Netzen: von der Trefferzeit bis zum lokalen Schnitt“ (Bereich Graphentheorie). Ein Wächter geht auf einem Netz von Platz zu Platz, irgendwo wird eine Weile
lang angegriffen. Die Demo vergleicht eine feste Rundtour, Zufallsketten und Ketten mit einem Schritt Gedächtnis gegen einen **blinden** und einen **informierten** Angreifer.
**Forschungsmodell, kein belegter Feldeinsatz.** Alle Werte sind exakte Rechnungen, keine Stichproben.

## Warum dieses Problem

In der Demo „Trefferzeit“ sind die Übergänge vorgegeben: Von jedem Knoten geht es mit gleicher Wahrscheinlichkeit zu jedem Nachbarn. Diese Demo wählt den Weg der Streife selbst
(andere Kette, Kette mit einem Schritt Gedächtnis oder Rundtour) und misst in einem Forschungsmodell, wie gut sie einen Angriff entdeckt. Die naheliegende Vermutung „Zufall macht eine Streife sicherer“
stimmt so nicht: Es hängt am Wissen des Angreifers, am Netz und an der Angriffsdauer.

## Modell

* **Wächter:** ein Wächter auf einem ungerichteten, zusammenhängenden Netz, je Zeitschritt eine Kante (Zufallsketten dürfen stehen bleiben). Keine Fahrzeiten, keine Pausen, kein zweiter Wächter.
* **Angriff:** an Platz v ab Zeitpunkt t₀, Dauer τ Schritte. Entdeckt, wenn der Wächter zu einem Zeitpunkt t₀ … t₀ + τ an v ist (τ Züge). Sichere Entdeckung, keine Fehlalarme, keine Abschreckung, genau ein Angriff.
* **Blinder Angreifer:** t₀ aus dem eingeschwungenen Betrieb (bei Touren zufällige Phase), Platz gleich wahrscheinlich. Kennzahlen: P(entdeckt) und mittlere Schritte bis zum nächsten Besuch (0, wenn der Wächter schon dort ist).
* **Informierter Angreifer:** kennt Strategie und Zustand (Platz, bei Gedächtnis auch die Herkunft, bei Touren die Phase), wartet beliebig lange auf den günstigsten Zustand und wählt den Platz; die künftigen Zufallszüge kennt er nicht. **Wert** = Minimum über Zustände s einer abgeschlossenen Klasse und Plätze v ≠ Wächterort von P(Besuch von v in 1 … τ | s).
* **Strategie:** Matrix mit abgeschnittenen Übergängen (≤ 10⁻⁹ → 0, neu normiert) samt der abgeschlossenen Klasse, die die Streife wählt. Ohne das Abschneiden wäre es eine andere Strategie: Der Angreifer wartet dann auf seltene Zustände.
* **Netze:** Handnetz „zwei Hallen“ mit zwei bzw. einer Tür (6 Plätze), Halle a×a (a = 3 bis 6), zwei Hallen 3×3 mit zwei gleichmäßig verteilten Türen (Zeilen 0 und 2, 18 Plätze), verzweigte Gänge (vollständiger Binärbaum, 15 Plätze).

## Methodik

* **Kette und Bewertung** (`stf_kette.py`): Erstbesuchswahrscheinlichkeiten per Rekursion F_t = P·G_{t−1}; blinde Zeit per Gleichungssystem je Zielplatz, gewichtet mit der stationären Verteilung.
* **Gegner:** kürzester Umlauf (nicht eine Tiefensuche), einfache Irrfahrt, Metropolis-Hastings auf die Gleichverteilung, Umkehr-Tour mit gemeinsamem q (99 Werte von 0,01 bis 0,99, bestes je τ), auf Hallen mit ungerader Seite ein Rundenweg (50 Runden auf einem Kreis durch alle Plätze außer einer Ecke, dann ein Abstecher dorthin, zufällige Phase), dazu drei offline optimierte Klassen: **platzabhängige Umkehr** (eigenes q je Stelle und Richtung des Umlaufs), **gedächtnislos** (Kette auf den Plätzen, Stehen erlaubt) und **ein Schritt Gedächtnis** (Kette auf (Herkunft, Platz), mit Stehen; die Teilklasse ohne Stehen wird getrennt gesucht und eingesetzt).
* **Optimierung** (`tools/optimierer.py`, nur Bauwerkzeug): Softmax-Parametrisierung, glatte Untergrenze des Minimums mit wachsender Schärfe, L-BFGS-B. Je Zelle (Netz, τ) 200 gedächtnislose Zufallsstarts mit fünf Streuungen, 24 Zufallsstarts mit einem Schritt (mit Stehen), je 12 ohne Stehen und platzabhängig, dazu Warmstarts (Umlauf nur vorwärts; beste kleinere Klasse exakt eingesetzt). Zufalls-Seeds (SplitMix64) je Zelle und Klasse gespeichert; Seed-Basis 505000.
* **Kreuzprüfung an den vorgerechneten Angriffsdauern:** Jede gespeicherte Kette wird an jeder vorgerechneten Angriffsdauer desselben Netzes bewertet, die bessere übernommen. Dort hat jede der drei Klassen platzabhängig, gedächtnislos und ein Schritt mindestens den Wert jedes eingesetzten Kandidaten, den sie darstellen kann (Umlauf, Umkehr-Tour, kleinere Klassen). In die getrennt gesuchte Teilklasse ohne Stehen ist als fester Kandidat nur der Umlauf eingesetzt.
* **Alle anderen Angriffsdauern** (`stf_evaluation.py`): Die Kurven nehmen an jedem τ = 0 … L je Klasse das Beste aus ihren gespeicherten Ketten und allem, was sie enthält; die Karte zeigt an einem nicht vorgerechneten τ die dort beste dieser Strategien und nennt sie. Enthalten sind: bei platzabhängig der Umlauf und die Umkehr-Tour; bei gedächtnislos Irrfahrt, Metropolis-Hastings und, ohne doppelt besuchten Platz, der Umlauf; bei einem Schritt der Umlauf, alles Gedächtnislose, die Ketten ohne Stehen und, ohne doppelt besuchten Platz, beide Umkehr-Touren.
* **Kürzeste Umläufe:** Länge L durch eine untere Schranke belegt (Zahl der Plätze und Parität auf Gittern, 2·Kanten auf dem Baum) bzw. durch Vollsuche; gespeichert ist ein blind schnellster unter den aufgezählten.
* **Vorgerechnet:** `tools/vorrechnen.py` → `daten/netze.json`, `daten/ketten.json`. Die App optimiert nichts; sie rechnet die Werte der gespeicherten Matrizen neu.

## Befunde (gemessen, keine Behauptungen)

Die Zahlen dieses Abschnitts rechnet `tests/test_claims.py` aus den gespeicherten Wegen und Matrizen nach, mit Ausnahme der als solche gekennzeichneten Gegenprobe mit gleicher Zeit. „Beste gefundene“ heißt: das Beste aller Läufe der Suche, nicht das Optimum.

### Die Netze und der blinde Angreifer

Blinde mittlere Schritte bis zur Entdeckung (gleich wahrscheinlicher Platz); Fenster = Angriffsdauern, bei denen Zufall gegen den informierten Angreifer helfen kann.

| Netz | n | Durchmesser | L (kürzester Umlauf) | Fenster (τ) | Umlauf | einfache Irrfahrt | Metropolis-Hastings |
|---|---|---|---|---|---|---|---|
| Handnetz, zwei Türen | 6 | 3 | 6 | 3 bis 4 | 2,50 | 5,67 (2,3-fach) | 6,35 (2,5-fach) |
| Handnetz, eine Tür | 6 | 3 | 8 | 3 bis 6 | 2,88 | 8,20 (2,9-fach) | 10,00 (3,5-fach) |
| Halle 3×3 | 9 | 4 | 10 | 4 bis 8 | 4,32 | 10,28 (2,4-fach) | 12,46 (2,9-fach) |
| Halle 4×4 | 16 | 6 | 16 | 6 bis 14 | 7,50 | 23,76 (3,2-fach) | 26,78 (3,6-fach) |
| Halle 5×5 | 25 | 8 | 26 | 8 bis 24 | 12,24 | 43,37 (3,5-fach) | 47,16 (3,9-fach) |
| Halle 6×6 | 36 | 10 | 36 | 10 bis 34 | 17,50 | 69,41 (4,0-fach) | 73,93 (4,2-fach) |
| Zwei Hallen 3×3, zwei Türen | 18 | 7 | 18 | 7 bis 16 | 8,50 | 33,46 (3,9-fach) | 36,77 (4,3-fach) |
| Verzweigte Gänge (Baum) | 15 | 6 | 28 | 6 bis 26 | 11,00 | 46,06 (4,2-fach) | 73,60 (6,7-fach) |

Einfache Irrfahrt und Metropolis-Hastings brauchen auf diesen acht Netzen das 2,3- bis 6,7-Fache der Schritte des kürzesten Umlaufs.
Auf dem Handnetz mit zwei Türen sind es: Metropolis-Hastings 6,35, einfache Irrfahrt 5,67, Zufallsweg auf dem Rundweg 5,83, Umkehr-Tour mit q = 0,01 2,53, Rundtour 2,50. Auf diesem Netz braucht eine Kette nahe am Umlauf also nur wenig mehr als die Rundtour.

**Rundtour ohne Wiederholung:** Dass keine Strategie sie unterbietet, ist Satz 1 und kein Messergebnis. **Mit Wiederholung** ist die blinde Zeit nicht (L − 1)/2 (Handnetz mit einer Tür: 23/8 statt 7/2), und bei der Wahrscheinlichkeit der Entdeckung ist ein kürzester Umlauf nicht in jedem Fall das Beste. Die Tabelle zeigt den gespeicherten (blind schnellsten) Umlauf; darunter der Vergleich mit allen kürzesten Umläufen.

| Netz | τ | P(entdeckt), gespeicherter kürzester Umlauf | P(entdeckt), Rundenweg (50 Runden) |
|---|---|---|---|
| Halle 5×5 | 2 | 0,1200 | 0,1200 |
| Halle 5×5 | 12 | 0,5185 | 0,5196 |
| Halle 5×5 | 23 | 0,9262 | 0,9593 |
| Halle 5×5 | 24 | 0,9631 | 0,9601 |
| Halle 3×3 | 2 | 0,3222 | 0,3331 |
| Halle 3×3 | 7 | 0,8222 | 0,8872 |

* Halle 3×3, gegen jeden der 24 kürzesten Umläufe: Er entdeckt bei jedem τ von 2 bis 7 mit größerer Wahrscheinlichkeit als jeder von ihnen (gerechnet für τ = 0 bis 10). Bei der mittleren Zeit 25,41 gegen 4,32 Schritte.
* Halle 5×5, gegen jeden der 1760 kürzesten Umläufe: Er entdeckt bei jedem τ von 12 bis 23 mit größerer Wahrscheinlichkeit als jeder von ihnen (gerechnet für τ = 0 bis 26). Bei der mittleren Zeit 35,08 gegen 12,24 Schritte.
* Halle 3×3: Bei τ = 0 bis 1 erreicht der gespeicherte Umlauf die Schranke (τ + 1)/n genau; dort kann keine Strategie mit größerer Wahrscheinlichkeit entdecken (Satz 1).
* Halle 5×5: Bei τ = 0 bis 11 erreicht der gespeicherte Umlauf die Schranke (τ + 1)/n genau; dort kann keine Strategie mit größerer Wahrscheinlichkeit entdecken (Satz 1).
* Weniger Runden vor dem Abstecher: mittlere Zeit des Rundenwegs mit 3 / 10 / 50 Runden auf der Halle 5×5: 12,81 / 15,96 / 35,08 Schritte.
* Gespeichert ist auf der Halle 5×5 ein blind schnellster kürzester Umlauf: Es gibt 1760 geschlossene Wege der Länge 26 ab einer Ecke (Aufzählung vollständig), mit 5 verschiedenen blinden Zeiten von 12,24 bis 12,43 Schritten.
* Ob auf den vier Netzen mit doppelt besuchten Plätzen ein kürzester Umlauf bei der **mittleren** Zeit das Beste ist, entscheidet die Demo nicht (allgemein gilt es nicht, siehe „Ehrliche Grenzen“).

Auch die gespeicherten, gegen den informierten Angreifer optimierten Ketten **mit Zufall** (je τ: platzabhängig, gedächtnislos, ein Schritt; gespeicherte Umläufe ohne Zufall zählen nicht) wurden blind ausgewertet:

| Netz | Ketten mit Zufall | davon blind schneller als der Umlauf | Umlauf (Schritte) | schnellste Kette mit Zufall |
|---|---|---|---|---|
| Handnetz, zwei Türen | 6 | 0 | 2,50 | 3,67 |
| Handnetz, eine Tür | 12 | 0 | 2,88 | 4,14 |
| Halle 3×3 | 15 | 0 | 4,32 | 5,10 |
| Halle 4×4 | 14 | 0 | 7,50 | 9,70 |
| Halle 5×5 | 14 | 0 | 12,24 | 14,06 |
| Halle 6×6 | 16 | 0 | 17,50 | 20,73 |
| Zwei Hallen 3×3, zwei Türen | 17 | 0 | 8,50 | 11,25 |
| Verzweigte Gänge (Baum) | 20 | 0 | 11,00 | 13,63 |

Auf Netzen mit Rundtour ohne Wiederholung folgt das aus Satz 1; auf den übrigen ist es eine Beobachtung an diesen Ketten, die nicht für den blinden Angreifer optimiert wurden.

### Informierter Angreifer: das Fenster

Unter dem Durchmesser ist der Wert jeder Strategie 0 (Satz 3), ab τ = L − 1 ist der kürzeste Umlauf perfekt (Satz 4). Im Fenster hat jede Strategie ohne Zufall den Wert 0.

| Netz | τ | Irrfahrt | Metropolis-Hastings | Umkehr (bestes gemeinsames q) | platzabhängig | gedächtnislos | ein Schritt | Schranke τ/(n−1) | ein Schritt gegen den besten anderen |
|---|---|---|---|---|---|---|---|---|---|
| Handnetz, zwei Türen | 3 | 0,111 | 0,074 | 0,250 (0,50) | 0,250 | 0,250 | 0,250 | 0,600 | knapp oder gleichauf |
| Handnetz, zwei Türen | 4 | 0,185 | 0,148 | 0,462 (0,32) | 0,500 | 0,408 | 0,500 | 0,800 | knapp oder gleichauf |
| Handnetz, eine Tür | 3 | 0,056 | 0,037 | 0,000 (0,01) | 0,000 | 0,125 | 0,167 | 0,600 | vorn |
| Handnetz, eine Tür | 4 | 0,111 | 0,080 | 0,148 (0,33) | 0,171 | 0,171 | 0,287 | 0,800 | vorn |
| Handnetz, eine Tür | 5 | 0,173 | 0,129 | 0,332 (0,30) | 0,344 | 0,251 | 0,417 | 1,000 | vorn |
| Handnetz, eine Tür | 6 | 0,230 | 0,176 | 0,475 (0,25) | 0,500 | 0,285 | 0,548 | 1,000 | vorn |
| Halle 3×3 | 4 | 0,111 | 0,052 | 0,000 (0,01) | 0,000 | 0,158 | 0,236 | 0,500 | vorn |
| Halle 3×3 | 5 | 0,111 | 0,087 | 0,105 (0,25) | 0,117 | 0,250 | 0,351 | 0,625 | vorn |
| Halle 3×3 | 6 | 0,222 | 0,140 | 0,244 (0,29) | 0,251 | 0,331 | 0,441 | 0,750 | vorn |
| Halle 3×3 | 7 | 0,222 | 0,182 | 0,377 (0,24) | 0,385 | 0,561 | 0,607 | 0,875 | vorn |
| Halle 3×3 | 8 | 0,321 | 0,230 | 0,486 (0,21) | 0,499 | 0,606 | 0,724 | 1,000 | vorn |
| Halle 4×4 | 6 | 0,025 | 0,012 | 0,000 (0,01) | 0,000 | 0,076 | 0,149 | 0,400 | vorn |
| Halle 4×4 | 8 | 0,063 | 0,039 | 0,057 (0,14) | 0,057 | 0,182 | 0,297 | 0,533 | vorn |
| Halle 4×4 | 10 | 0,106 | 0,074 | 0,201 (0,20) | 0,201 | 0,286 | 0,405 | 0,667 | vorn |
| Halle 4×4 | 12 | 0,149 | 0,112 | 0,370 (0,17) | 0,371 | 0,500 | 0,538 | 0,800 | vorn |
| Halle 4×4 | 14 | 0,192 | 0,152 | 0,505 (0,14) | 0,505 | 0,620 | 0,673 | 0,933 | vorn |
| Halle 5×5 | 8 | 0,006 | 0,003 | 0,000 (0,01) | 0,000 | 0,049 | 0,119 | 0,333 | vorn |
| Halle 5×5 | 12 | 0,034 | 0,023 | 0,000 (0,01) | 0,000 | 0,181 | 0,302 | 0,500 | vorn |
| Halle 5×5 | 16 | 0,073 | 0,057 | 0,147 (0,11) | 0,149 | 0,367 | 0,448 | 0,667 | vorn |
| Halle 5×5 | 20 | 0,117 | 0,098 | 0,343 (0,11) | 0,348 | 0,559 | 0,610 | 0,833 | vorn |
| Halle 5×5 | 24 | 0,162 | 0,141 | 0,513 (0,09) | 0,515 | 0,656 | 0,730 | 1,000 | vorn |
| Halle 6×6 | 10 | 0,001 | 0,001 | 0,000 (0,01) | 0,000 | 0,027 | 0,096 | 0,286 | vorn |
| Halle 6×6 | 16 | 0,018 | 0,013 | 0,000 (0,01) | 0,000 | 0,169 | 0,286 | 0,457 | vorn |
| Halle 6×6 | 22 | 0,048 | 0,040 | 0,127 (0,08) | 0,127 | 0,385 | 0,446 | 0,629 | vorn |
| Halle 6×6 | 28 | 0,086 | 0,075 | 0,338 (0,09) | 0,339 | 0,583 | 0,586 | 0,800 | knapp oder gleichauf |
| Halle 6×6 | 32 | 0,112 | 0,101 | 0,457 (0,07) | 0,465 | 0,614 | 0,664 | 0,914 | vorn |
| Halle 6×6 | 34 | 0,126 | 0,114 | 0,507 (0,07) | 0,519 | 0,716 | 0,716 | 0,971 | knapp oder gleichauf |
| Zwei Hallen 3×3, zwei Türen | 7 | 0,004 | 0,004 | 0,000 (0,01) | 0,000 | 0,004 | 0,108 | 0,412 | vorn |
| Zwei Hallen 3×3, zwei Türen | 9 | 0,014 | 0,014 | 0,049 (0,13) | 0,049 | 0,127 | 0,226 | 0,529 | vorn |
| Zwei Hallen 3×3, zwei Türen | 11 | 0,030 | 0,028 | 0,170 (0,17) | 0,170 | 0,250 | 0,346 | 0,647 | vorn |
| Zwei Hallen 3×3, zwei Türen | 13 | 0,049 | 0,046 | 0,319 (0,16) | 0,322 | 0,378 | 0,455 | 0,765 | vorn |
| Zwei Hallen 3×3, zwei Türen | 15 | 0,071 | 0,066 | 0,446 (0,14) | 0,452 | 0,518 | 0,599 | 0,882 | vorn |
| Zwei Hallen 3×3, zwei Türen | 16 | 0,086 | 0,078 | 0,501 (0,13) | 0,508 | 0,550 | 0,615 | 0,941 | vorn |
| Verzweigte Gänge (Baum) | 6 | 0,006 | 0,001 | 0,000 (0,01) | 0,000 | 0,008 | 0,043 | 0,429 | vorn |
| Verzweigte Gänge (Baum) | 10 | 0,031 | 0,011 | 0,000 (0,01) | 0,000 | 0,039 | 0,174 | 0,714 | vorn |
| Verzweigte Gänge (Baum) | 14 | 0,065 | 0,027 | 0,029 (0,08) | 0,066 | 0,080 | 0,290 | 1,000 | vorn |
| Verzweigte Gänge (Baum) | 18 | 0,104 | 0,046 | 0,175 (0,11) | 0,250 | 0,125 | 0,408 | 1,000 | vorn |
| Verzweigte Gänge (Baum) | 20 | 0,124 | 0,057 | 0,270 (0,12) | 0,310 | 0,147 | 0,500 | 1,000 | vorn |
| Verzweigte Gänge (Baum) | 23 | 0,144 | 0,074 | 0,405 (0,10) | 0,429 | 0,170 | 0,556 | 1,000 | vorn |
| Verzweigte Gänge (Baum) | 26 | 0,185 | 0,091 | 0,503 (0,08) | 0,538 | 0,215 | 0,687 | 1,000 | vorn |

**Zählung** („vorn“: um mehr als 0,01 vor Umkehr, platzabhängig und gedächtnislos; „knapp oder gleichauf“: höchstens 0,01 davor und höchstens 0,001 dahinter; verglichen werden gefundene Ketten, und die Zahl hängt am Suchaufwand): In 36 von 40 Fensterzellen lag die beste gefundene Kette mit einem Schritt Gedächtnis um mehr als 0,01 vor jedem anderen Kandidaten, in 4 knapp davor oder gleichauf (Handnetz, zwei Türen mit τ = 3, Handnetz, zwei Türen mit τ = 4, Halle 6×6 mit τ = 28, Halle 6×6 mit τ = 34), in 0 dahinter. Der kleinste Vorsprung unter den Zellen „vorn“ war 0,036. Einfache Irrfahrt und Metropolis-Hastings erreichten höchstens das 0,504-Fache des Werts der Kette mit einem Schritt.

Netze mit Rundtour ohne Wiederholung: vorn in 15 von 19; Netze, auf denen jeder kürzeste Umlauf einen Platz doppelt besucht: vorn in 21 von 21.

**Wie viel davon folgt aus der Bauweise?** Die Klasse „ein Schritt“ enthält auf jedem Netz die gedächtnislosen Ketten, auf Netzen ohne doppelt besuchten Platz auch beide Umkehr-Touren. Ihr Optimum kann gegen enthaltene Klassen nicht schlechter sein, und von jeder enthaltenen Klasse ist die beste hier vorliegende Strategie eingesetzt (in die gespeicherten Ketten an den vorgerechneten Angriffsdauern, in die Kurven und die Karte der App an jeder dort gezeigten Angriffsdauer): „Dahinter“ ist gegen enthaltene Klassen durch die Bauweise ausgeschlossen. Auf Netzen mit doppelt besuchten Plätzen gilt das nicht gegen die beiden Umkehr-Touren. Gemessen ist, wie groß der Abstand ist, und der hängt am Suchaufwand. Ohne eingesetzte Ketten (nur die getrennt gesuchte Teilklasse ohne Stehen) lag der eine Schritt in 36 von 40 Fensterzellen um mehr als 0,01 vorn, in 2 knapp davor oder gleichauf und in 2 dahinter (Halle 6×6, τ = 28: 0,034; Halle 6×6, τ = 34: 0,039).

**Gegenprobe mit gleicher Zeit je Klasse** (Messung dieser README, nicht in den Tests und nicht in die gespeicherten Ketten übernommen): iterierte lokale Suche, 33 s je Klasse, auf den sechs Fensterzellen (ohne Handnetz mit zwei Türen) mit dem kleinsten Vorsprung, Zufalls-Seeds 606000 + 100·Zelle (+ 1 für den einen Schritt).

| Zelle | gedächtnislos vorher → nachher | ein Schritt vorher → nachher |
|---|---|---|
| Halle 6×6, τ = 34 | 0,7155 → 0,7155 (204 Störungen) | 0,7156 → 0,7156 (21 Störungen) |
| Halle 6×6, τ = 28 | 0,5834 → 0,5927 (153 Störungen) | 0,5859 → 0,5859 (31 Störungen) |
| Verzweigte Gänge (Baum), τ = 6 | 0,0078 → 0,0078 (4150 Störungen) | 0,0434 → 0,0434 (847 Störungen) |
| Halle 4×4, τ = 12 | 0,4997 → 0,5000 (1390 Störungen) | 0,5375 → 0,5405 (194 Störungen) |
| Handnetz, eine Tür, τ = 3 | 0,1250 → 0,1250 (6058 Störungen) | 0,1673 → 0,1673 (1388 Störungen) |
| Halle 3×3, τ = 7 | 0,5611 → 0,5611 (2542 Störungen) | 0,6066 → 0,6124 (506 Störungen) |

Auf der Halle 6×6 bei τ = 28 fand die gedächtnislose Suche in gleicher Zeit eine bessere Kette (0,5927) als die beste gespeicherte Kette mit einem Schritt (0,5859). Da der eine Schritt jede gedächtnislose Kette enthält, zeigt das eine schwächere Suche in der größeren Klasse, keinen Nachteil des Gedächtnisses. Auf den anderen fünf Zellen blieb der eine Schritt vorn oder gleichauf. Stärkere Suchen können das Bild weiter verschieben.

Handnetz mit zwei Türen, τ = 4: bestes gemeinsames q (0,32) 0,4624; platzabhängig von Hand (Münze an den Plätzen 0, 2, 4) genau 1/2, gefunden 0,4998; ein Schritt 0,4999; gedächtnislos 0,4078.

### Entropie ist kein Schutzmaß

| Kette (Handnetz mit zwei Türen, τ = 3) | Entropie (Bit je Schritt) | Wert | blinde Schritte |
|---|---|---|---|
| Metropolis-Hastings | 1,585 | 0,0741 | 6,35 |
| einfache Irrfahrt | 1,439 | 0,1111 | 5,67 |
| Zufallsweg auf dem Rundweg (Umkehr, q = 0,5) | 1,000 | 0,2500 | 5,83 |

| Netz, τ, Kette | Entropie (Bit je Schritt) | Wert |
|---|---|---|
| Halle 4×4, τ = 12: Metropolis-Hastings | 1,82 | 0,112 |
| Halle 4×4, τ = 12: einfache Irrfahrt | 1,63 | 0,149 |
| Halle 4×4, τ = 12: ein Schritt Gedächtnis (beste gefundene) | 0,43 | 0,538 |
| Halle 4×4, τ = 12: kürzester Umlauf | 0,00 | 0,000 |

An den verglichenen Ketten ordnet die Entropie den Schutz nicht; auch Entropie 0 (die Rundtour) schützt im Fenster nicht. Gemessen ist die Entropie der Zustandsfolge; bei Zuständen mit Richtung oder Herkunft ist das nicht ohne Weiteres die der Platzfolge.

### Suchaufwand und Optimierer

Bester Wert der **gedächtnislosen** Zufallsstarts (ohne Warmstarts) nach den ersten 4, 12 und allen 200 Starts:

| Zelle | nach 4 | nach 12 | nach 200 |
|---|---|---|---|
| Halle 4×4, τ = 14 | 0,564 | 0,564 | 0,620 |
| Halle 5×5, τ = 20 | 0,402 | 0,499 | 0,559 |
| Halle 6×6, τ = 32 | 0,500 | 0,528 | 0,614 |

Bei τ = L − 1 erreichten einen Wert ab 0,999: gedächtnislos 220 von 800 Zufallsstarts (4 Netze mit Rundtour ohne Wiederholung; in 1 davon kein einziger), mit einem Schritt Gedächtnis 64 von 192 (8 Netze; in 2 davon kein einziger). Aus Zufallsstarts findet der Optimierer den Umlauf also nicht in jedem Lauf; der Umlauf ist deshalb in jede Klasse, die ihn enthält, als Kandidat eingesetzt.
Abschneiden gehört zur Strategie: Ein Umlauf, der mit Wahrscheinlichkeit 10⁻⁶ abweicht und nicht abgeschnitten wird, hat auf der Halle 5×5 bei τ = 25 den Wert 0,73 statt 1.
Vorgerechnet sind 48 Zellen (davon 40 im Fenster).

### Gewichtete Plätze (Kasten)

Gitter 4×5, drei Plätze (Nummern 0, 9, 17) mit Gewicht 5, übrige 1; blinde mittlere Schritte nach diesen Gewichten. Für jede eingeschwungene Strategie mit endlichem Gedächtnis sind es mindestens 8,28 (Wurzel-Schranke).

| Strategie | gewichtete Schritte | Abstand Besuchsanteile zu den Gewichten (TV) |
|---|---|---|
| kürzester Umlauf (ohne Rücksicht auf die Gewichte) | 9,50 | 0,319 |
| Metropolis-Hastings mit Zielverteilung = Gewichte | 57,83 | 0,000 |
| einfache Irrfahrt | 34,60 | 0,340 |

Häufigkeiten treffen heißt nicht schnell entdecken. Der Umlauf aus der Tabelle ist hier nicht optimal: Ein längerer geschlossener Weg (28 Schritte), der jeden der drei schweren Plätze zweimal je Periode besucht, braucht gewichtet 73/8 = 9,125 statt 19/2 = 9,500 Schritte (`tests/test_gegenbeispiele.py`). Welche Strategie die beste ist, bestimmt die Demo nicht.

## Befunde und Korrekturen

* **Abschneiden und Klasse gehören zur Strategie.** Wer nur die Übergangsmatrix speichert, ohne seltene Übergänge auf null zu setzen, bewertet eine andere Strategie (siehe oben, Leck 10⁻⁶).
* **Ein Warmstart darf die Richtungen nicht mischen.** Schreibt man den Umlauf vorwärts und rückwärts in dieselben Zustände „(Herkunft, Platz)“ ein, mischen sich bei Umläufen mit doppelt benutzten Wegen die Nachfolger. Die Warmstarts dieser Demo folgen dem Umlauf nur vorwärts; ein kürzester Umlauf benutzt keine gerichtete Kante zweimal (Hilfssatz).
* **„Höchstens die Hälfte“ gilt knapp nicht:** Auf der Halle 3×3 bei τ = 6 erreicht die einfache Irrfahrt das 0,504-Fache des Werts der besten gefundenen Kette mit einem Schritt.
* **Rundenweg gegen alle kürzesten Umläufe:** Ein Vergleich mit einem einzelnen kürzesten Umlauf kann bei kleinen τ täuschen, weil die kürzesten Umläufe der Halle 5×5 bei P(entdeckt) verschieden gut sind. Die Demo vergleicht mit allen.
* **Zufallsstarts allein reichen nicht** (siehe „Suchaufwand und Optimierer“). Deshalb setzt die Demo an den vorgerechneten Angriffsdauern die einfacheren Strategien und kleineren Klassen, die eine der drei Klassen enthält, exakt in sie ein und übernimmt bessere Ketten anderer vorgerechneter Angriffsdauern; Kurven und Karte tun dasselbe an den übrigen Angriffsdauern.
* **Der Abstand zwischen den Klassen ist eine Aussage über die Suche,** nicht über Optima.

## Ehrliche Grenzen

* **Beste gefundene, nicht beste.** Zwischen den gefundenen Ketten und der Schranke τ/(n − 1) bleibt eine Lücke; die Suche ist nicht konvex. Wie groß der Abstand zwischen den Klassen ist, hängt am Suchaufwand. Der eine Schritt Gedächtnis bekam weniger Zufallsstarts (24 mit und 12 ohne Stehen) als die gedächtnislosen Ketten (200), dazu deren beste Kette als eingesetzten Kandidaten und Warmstart. Bei 36 Plätzen reichte das nicht in jeder Zelle für einen eigenen Vorsprung.
* **Nicht systematisch gemessen** (auf den acht Netzen): zwei und mehr Schritte Gedächtnis (sie enthalten alle Ketten mit einem Schritt, ihr Optimum kann also nicht schlechter sein) und Mischungen ganzer Touren (ob mehr Gedächtnis oder Mischungen hier mehr erreichen, ist nicht gemessen); ein Angreifer, der nur den aktuellen Platz sieht, gegen Strategien mit Richtung, Herkunft oder Phase im Zustand (bei gedächtnislosen Ketten und beim Umlauf ohne Wiederholung ist sein Wert der des informierten); mehrere Angriffe; Netze über 36 Plätze.
* Die Umkehr-Tour und die platzabhängige Umkehr laufen auf dem einen gespeicherten kürzesten Umlauf; andere kürzeste Umläufe sind für die optimierten Ketten nicht durchprobiert.
* Auf Netzen mit doppelt besuchten Plätzen ist ein kürzester Umlauf bei der blinden **mittleren Zeit** nicht immer das Beste: Auf dem vollständigen Netz mit 16 Plätzen und je einem Blatt an 6 davon braucht der beste kürzeste Umlauf 2001/154 ≈ 12,99 Schritte, ein längerer geschlossener Weg 6669/517 ≈ 12,90 (`tests/test_gegenbeispiele.py`). Für die vier Netze der Demo mit doppelt besuchten Plätzen entscheidet sie das nicht.
* Gewichtete Plätze stehen nur in einem Kasten; die Sätze zum blinden Angreifer gelten für gleich wahrscheinliche, vom Weg unabhängig gewählte Plätze.
* **Nicht alle Sätze sind in einem Lehrbuch nachgeschlagen** (siehe Quellen). Die Demo behauptet nicht, dass einer der Sätze neu ist.
* Die Optimierung ist plattformabhängig; deshalb sind die Matrizen gespeichert, und kein Test optimiert neu.
* Die Animation ist ein einzelner simulierter Lauf und liefert keine Kennzahl. Das dunkle Design ist nicht geprüft.

## Verifikation

* **Handrechnungen** auf beiden Handnetzen (`tests/test_handrechnung.py`): Umläufe, blinde Zeiten 5/2 und 23/8, τ = 3: 2/27, 1/9, 1/4 (auch alle acht Richtungsfolgen), τ = 4: Umkehr-Tour 4/9 bei q = 1/3 und 1/4 bei q = 1/2, bestes gemeinsames q 0,32, platzabhängige Umkehr genau 1/2.
* **Orakel** (`tests/test_oracle_zufallsstreife.py`, Rechenwege in `tests/orakel.py`): Werte gegen vollständige Pfadaufzählung in Brüchen und gegen Potenzen der Matrix ohne die Spalten des Zielplatzes; blinde Zeit gegen Potenzreihe mit stationärer Verteilung aus Potenziteration; periodische Wege gegen Abzählen; kürzeste Umläufe gegen alle Reihenfolgen (bis 9 Plätze), Held-Karp (bis 16 Plätze) und untere Schranken; Satz 4 (größte Lücke) bei beliebiger Periode auf allen zusammenhängenden Netzen mit 2 bis 5 Plätzen; Gradient des Optimierers gegen finite Differenzen.
* **Eigenschaften** (`tests/test_eigenschaften.py`, je 50 Zufallsketten): Sätze 1 bis 3 als Ungleichungen (Satz 1 zusätzlich auf einzelnen Wegen ohne eingeschwungenen Betrieb), Satz 2 auf vollständigen Netzen bei τ = 1 scharf (geprüft mit der Irrfahrt für n = 2, 3, 5 und 8), Monotonie in τ, Umnummerieren, Spiegeln der Tourrichtung, Hilfssatz, Einbettungen.
* **Gespeicherte Daten** (`tests/test_gespeichert.py`): jede Matrix (Zeilensummen, nur Kanten oder Stehen, abgeschlossene Klasse), jeder Wert auf 10⁻⁹ neu gerechnet und auf dem zweiten Rechenweg, an den vorgerechneten Angriffsdauern jede der drei Klassen platzabhängig, gedächtnislos und ein Schritt mindestens so gut wie die eingesetzten Kandidaten, jeder Weg.
* **Enthaltene Klassen an allen Angriffsdauern** (`tests/test_huellen.py`): auf allen acht Netzen liegt bei keinem τ = 0 … L eine Klasse in den Kurven hinter einer enthaltenen; auf einem zweiten Rechenweg werden die enthaltenen Kandidaten als Matrizen in den Zustandsraum der größeren Klasse eingesetzt, und das Maximum trifft die Kurve; die Kette der Karte hat bei jedem τ = 1 … L den Wert der Kurve.
* **Gegenbeispiele** (`tests/test_gegenbeispiele.py`, in Brüchen): die beiden längeren Wege aus „Gewichtete Plätze“ und „Ehrliche Grenzen“; für das zweite Netz alle 8008 Anordnungen der kürzesten Umläufe.
* **Claims, Verdikte, Oberfläche:** Zahlen der Befundtabellen in `tests/test_claims.py`, Verdikte als reine Funktionen an den Schwellen, AppTest (Standard, jeder Button, jedes Preset, jedes Netz mit jeder Strategie, Permalink, Grenzen), Layout, Footer, Laufzeit-Importe.

* **Zusätzliche Läufe beim Bau** (nicht Teil der Tests): 3 100 Zufallsinstanzen für die Orakel-Rechenwege (400 Pfadaufzählung, 1 000 Matrixpotenzen, 500 blinde Werte, 600 periodische Wege, 300 Umläufe, 300 Umkehr-Touren) ohne Abweichung. **Gezielter Angriff auf Satz 2:** Die Suche wurde als Gegner benutzt, der den Wert **maximiert**: 9 134 Optimierungen auf 144 Netzen (alle zusammenhängenden Netze mit 2 bis 6 Plätzen, dazu die vollständigen Netze mit 7 und 8 Plätzen; gedächtnislos, ein Schritt und drei Gedächtniszustände je Platz) ohne Verletzung der Sätze 1 bis 3. Bei τ = 1 erreichte die Suche die Schranke τ/(n − 1) auf allen Größen n = 3 bis 8, bei größerem τ unterhalb von n − 1 blieb sie darunter. Eine Suche ersetzt den Beweis nicht.
* **Testzahl:** 293 Tests.

## Quellen

**Nicht alle Sätze sind in einem Lehrbuch nachgeschlagen.** Lehrbuchstellen liegen nur für Bausteine von Satz 1 und die Kemeny-Schranke vor (D. Aldous, J. Fill, *Reversible Markov Chains and Random Walks on Graphs*, unvollendete Monografie, Kapitel 2, HTML-Fassung; C. Grinstead, J. Snell, *Introduction to Probability*, Abschnitt 11.5). Für die Sätze 2 bis 4 wurde keine Lehrbuchstelle gefunden; gesucht wurde in begrenztem Umfang, kostenpflichtige Bücher wurden nicht geöffnet. Die Beweise stehen im Expander „📐 Mathematische Formulierung“ und sind zusätzlich durch die Tests oben angegriffen worden. Fachartikel, aus Textauszügen bzw. HTML-Wiedergaben gelesen:

* S. Alpern, A. Morton, K. Papadaki, *Patrolling Games* (Arbeitspapier der LSE): Lemma 2 und Satz 11 (der Wahrscheinlichkeitsteil von Satz 1 mit Angriffsdauer m = τ + 1).
* S. Kirkland (Fassung des Repositoriums Maynooth), Bemerkung 2.14: Kemeny-Konstante ≥ (n − 1)/2. Verwandt mit Satz 1, dieselbe Aussage nur bei gleichverteilter stationärer Verteilung.
* X. Duan, D. Paccagnan, F. Bullo (arXiv 2011.07604): Bemerkung 1 (Wert 0 unter dem Durchmesser; kein Nutzen des Zufalls ab der Länge eines geschlossenen Weges durch alle Plätze) und Satz 4 (Wert ≤ τ/n). **Andere Konvention:** Treffer zählen erst ab Schritt 1, der Eindringling darf den aktuellen Platz wählen; Zahlen und Fenstergrenzen sind nicht übertragbar.
* Zur größten Besuchslücke (Satz 4): P. Afshani u. a. (SoCG 2022, arXiv 2203.07280, Abschnitt „Related Work“, keine nummerierte Aussage) und S. Alamdari, E. Fata, S. Smith (arXiv 1202.5619, im Beweis von Satz 2.3). Beide in einem anderen Modell (Fahrzeiten, keine Angreifer).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App: Karte und Animation, Kernfragen, vier Experimente, Formeln |
| `stf_netze.py` | Netze (aus dem gemeinsamen Baustein der Reihe, gekürzt und ergänzt um Binärbaum und Abstände) |
| `stf_karte.py` | Netzkarte (Plotly, Kopie des Bausteins der Reihe) |
| `stf_rng.py` | Hausgenerator SplitMix64 (Kopie der Vorlage) |
| `stf_kette.py` | Kern: Strategie, Abschneiden, Klassen, informierter und blinder Wert, Entropie, Zulässigkeitsprüfung |
| `stf_strategien.py` | Irrfahrt, Metropolis-Hastings, fester Weg, Umkehr-Tour, Zustände mit einem Schritt Gedächtnis |
| `stf_wege.py` | Umläufe, Besuchslücken, Lückenformel, Rundenweg |
| `stf_daten.py`, `daten/netze.json`, `daten/ketten.json` | gespeicherte Umläufe und optimierte Ketten |
| `stf_evaluation.py` | Kennzahlen der Experimente, Verdikte |
| `stf_simulation.py` | simulierter Wächterweg für die Animation |
| `stf_constants.py`, `stf_szenario.py`, `stf_presets.py`, `stf_layout.py`, `stf_visualization.py` | Regler und Raster, Netzwahl, Presets und Permalink, fester Kopf, Abbildungen |
| `tools/vorrechnen.py`, `tools/optimierer.py` | Bauwerkzeuge: Umläufe, Optimierung, Kreuzprüfung |
| `tests/` | siehe „Verifikation“; `tests/orakel.py` sind die unabhängigen Rechenwege |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit (streamlit, numpy, scipy, plotly); Tests zusätzlich pytest und networkx (Graphen-Atlas) |
| `.github/workflows/tests.yml`, `.gitignore`, `.streamlit/config.toml` | CI, Ausschlüsse, Einstellungen |

## Bewusst nicht umgesetzt

* Sicherheitsspiele und ihre Löser (die Demo „Stackelberg“ erklärt die Rolle des Nachzüglers); gemischte Strategien ganzer Touren; mehrere Wächter.
* Mischzeit, träge Kette und schnellste mischende Kette (Demo „Mischzeit exakt“); Metropolis-Hastings wird nur als Gegner benutzt (Demo „Metropolis im kleinen Raum“); Ketten mit demselben π im Allgemeinen (Demo „Eine Kette mit gewünschtem Gleichgewicht“).
* Verfahren für große Rundreisen (zum Beispiel Demo „Lin-Kernighan“); die Überdeckungszeit („alle Plätze einmal“, Demo „Überdeckungszeit“) ist eine andere Frage als die längste Besuchslücke.
* PDF-Export; Klick-Auswahl auf der Karte (alle Wahlen laufen über die Seitenleiste und Auswahlfelder).

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Entwickelt mit Python 3.14; die Tests der CI laufen mit Python 3.12.

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und SciPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Irrfahrten auf Netzen: Trefferzeit bis Schnitt](https://sebastianhanisch.net/konzepte-irrfahrten.html).
