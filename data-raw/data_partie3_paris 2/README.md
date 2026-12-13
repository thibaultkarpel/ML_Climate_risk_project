# Partie 3 — Données pour les étudiants

Les données sont déjà préparées : **aucun téléchargement ni traitement préalable n'est demandé**.

Ouvrez `par_arrondissement/XX/`, où XX est le numéro de votre arrondissement sur deux chiffres. Utilisez uniquement ce dossier pour votre étude.

| Fichier | Contenu |
| --- | --- |
| `limite.geojson` | Limite de l'arrondissement |
| `batiments_residentiels.geojson` | Bâtiments résidentiels ou mixtes, avec leurs caractéristiques |
| `commerces_bdcom2023.geojson` | Localisation et activité des commerces et services commerciaux |
| `equipements_publics.geojson` | Localisation, nom et catégorie des équipements signalés comme publics |
| `batiments_associes_equipements_publics.geojson` | Bâtiments associés à ces équipements ; repérage indicatif, non exhaustif |
| `inondation_historique_PHEC.geojson` | Emprise historique des plus hautes eaux connues, rattachée à la crue de 1910 pour la Seine à Paris |

**À réaliser :** superposer l'emprise d'inondation aux bâtiments, commerces et équipements publics ; produire une carte et un tableau des enjeux potentiellement exposés. Distinguez les comptages de bâtiments et d'équipements : plusieurs équipements peuvent occuper un même bâtiment.

Les fichiers GeoJSON se lisent avec GeoPandas ou QGIS. Ils sont en **EPSG:4326** ; pour calculer des surfaces ou distances, reprojetez en **EPSG:2154**.

Tous les attributs des bâtiments ont été conservés, notamment leur nature, leurs usages, leur hauteur, leurs matériaux et leurs altitudes. Le fichier `dictionnaire_attributs_batiments.csv` décrit les champs si nécessaire. Des bâtiments résidentiels peuvent aussi accueillir un équipement public : ces catégories ne sont pas forcément disjointes.

Le tableau `crues_reperes_austerlitz.csv` donne des niveaux de crue historiques à la station. **Ces hauteurs ne sont pas des profondeurs d'eau dans les bâtiments et ne permettent pas de modifier directement l'emprise fournie.** L'altitude du sol n'est pas nécessairement celle du plancher.

L'étude croise une emprise historique avec des bâtiments et activités recensés plus récemment : elle évalue une exposition potentielle, pas les dommages réellement observés en 1910. Une couche d'inondation vide dans un arrondissement peut être un résultat normal.

Sources : **IGN — BD TOPO ; Apur / Ville de Paris / CCI — BDCom 2023 ; Apur — équipements ; Ville de Paris — arrondissements ; DRIEAT — PHEC ; Hub'Eau / PHyC — hauteurs de crue.**
Les liens et licences figurent dans `SOURCES.md`.
