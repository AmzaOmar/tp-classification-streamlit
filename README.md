# TP Algorithmes de classification — application Streamlit

Université Assane Seck de Ziguinchor — Master 2 Génie Logiciel — Machine Learning
Étudiant : Cheikhna Omar Ndiaye

Application à deux onglets :
- **Cancer du sein** : régression logistique standardisée, seuil de décision réglable (0,3 par défaut), métriques du jeu de test et prédiction d'une tumeur.
- **Vins** : régression logistique standardisée (C = 0,1) du jeu Wine, prédiction de la classe d'un vin.

Les modèles sont entraînés au démarrage à partir des jeux de données de scikit-learn : aucun fichier de modèle n'est nécessaire.

## Lancer en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Déployer sur Streamlit Community Cloud

1. Créer un dépôt GitHub public et y envoyer `app.py`, `requirements.txt` et ce `README.md`.
2. Aller sur https://share.streamlit.io et se connecter avec GitHub.
3. Cliquer sur **Create app**, choisir le dépôt, la branche `main` et le fichier `app.py`, puis **Deploy**.
4. Après une à deux minutes, l'application est en ligne à une adresse en `.streamlit.app`.
