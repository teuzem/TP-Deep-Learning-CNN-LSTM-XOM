# LSTM XOM PyTorch

Charger les poids avec `safetensors.torch.load_file`, instancier `LSTMMultiSorties(18, 64, 20, 0.10)` depuis `modele_pytorch.py`, puis `load_state_dict`.
Le preprocessing est identique au paquet Keras : voir `config.json`.
Sortie : 20 rendements cumulés t->t+h normalisés ; prix h = P0 * exp(sortie_h * vol_20 * echelle_cible[h]).
