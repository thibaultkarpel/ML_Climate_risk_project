# Vérifier le modèle sur la crue de 1910

**`verification_1910.csv`** : il contient les débits moyens journaliers à Paris-Austerlitz du 1er janvier au 28 février 1910 et les sept variables explicatives déjà calculées. Les débits sont en **m³/s**.

1. **Les données de pluie de 1910 n’étant pas disponibles dans le jeu fourni**, remplacez les pluies journalières manquantes par la pluie moyenne du mois concerné, calculée sur la période d’entraînement, puis construisez `rain_lag2` et `rain_sum7` comme dans le projet.
2. Appliquez votre modèle déjà entraîné aux données de 1910, **sans le réentraîner ni modifier ses paramètres**. Ce test est exploratoire : les prévisions reposent sur une hypothèse de pluie moyenne, et non sur les pluies réellement observées en 1910.
3. Tracez les prévisions et le débit observé (`target_q_m3s`), puis comparez votre modèle à la persistance (`q_lag1`).

**Qualité des données :** le fichier conserve les débits rapportés dans l’archive, y compris les valeurs douteuses autour du pic. `usable=True` indique une cible validée et de bonne qualité ; `inputs_all_good=True` indique que les sept jours précédents respectent aussi ce critère. Pour calculer les métriques sur les données de bonne qualité, retenez les lignes où ces deux indicateurs valent `True`. Présentez séparément les résultats exploratoires sur l’ensemble de la crue.

Cette vérification reste indicative : la qualité des mesures anciennes et les aménagements de la Seine depuis 1910 limitent la comparaison avec la période récente. Elle concerne le **débit**, pas directement l’étendue des zones inondées.

Source : [Hub’Eau / PHyC](https://hubeau.eaufrance.fr/page/api-hydrometrie), station F700000109, débit moyen journalier QmnJ.