# evo-battle-sim

Evoluutioalgoritmilla treenattujen neuroverkkoagenttien taistelusimulaatio. Agentit (`Agent`) ohjautuvat pienillä neuroverkoilla (`neural_network.py`), joiden painoja kehitetään geneettisellä algoritmilla sukupolvi kerrallaan (`evolution.py`): turnausvalinta, uniform crossover, gaussinen mutaatio, elitismi, fitness-sharing-niching sekä stagnaatiosta pakeneva mekanismi.

Simulaatio pyörii `pygame`-pohjaisessa maailmassa (`world.py`) ja sitä voi seurata reaaliajassa HUD:n kautta (`hud.py`), tai ajaa headless-tilassa (`headless_trial.py`) nopeampaa evoluutiota varten.

## Ominaisuudet

- Automaattisesti käynnistyvä evoluutioajo — ei erillistä "start"-nappia, Space pysäyttää/jatkaa.
- Useita rinnakkaisia kuntoisuuskokeita (fitness trials) sukupolvea kohden tarkempaa arviointia varten.
- Fast-forward-näyttö: vain joka N:s sukupolvi renderöidään ruudulle, loput ajetaan headless-tilassa nopeasti läpi.
- Parhaat yksilöt tallentuvat `hall_of_fame/`-kansioon (`.npy`-tiedostoina).

## Vaatimukset

- Python 3.10+
- Riippuvuudet: ks. `evo-battle-sim/requirements.txt` (`numpy`, `pygame`)

## Asennus

```bash
git clone https://github.com/<KAYTTAJANIMI>/sota.git
cd sota
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r evo-battle-sim/requirements.txt
```

## Käyttö

```bash
cd evo-battle-sim
python main.py
```

Asetuksia (populaation koko, mutaationopeus, näyttöasetukset ym.) voi säätää tiedostossa `config.py`.

## Projektin rakenne

```
evo-battle-sim/
├── main.py             # Peli-/simulaatiosilmukka ja orkestrointi
├── agent.py             # Agentin logiikka
├── evolution.py         # Geneettinen algoritmi
├── neural_network.py    # Yksinkertainen neuroverkkototeutus
├── world.py              # Simulaation maailma/fysiikka
├── headless_trial.py    # Nopea headless-koe yhdelle sukupolvelle
├── hud.py                # Näytöllä näkyvä käyttöliittymä
├── config.py              # Kaikki säädettävät parametrit
└── requirements.txt
hall_of_fame/              # Parhaiden yksilöiden tallennetut painot (.npy)
```

## Lisenssi

Lisää tähän haluamasi lisenssi (esim. MIT), tai poista tämä osio jos et halua julkaista lisenssin alla.
