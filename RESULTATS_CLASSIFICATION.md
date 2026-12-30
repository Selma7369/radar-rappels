# Classification du risque : résultats et modèle retenu

## Protocole

- Jeu de test figé : les 20 % de fiches les plus récentes (2565 fiches).
- Entraînement : 8080 fiches plus anciennes, sans motif commun avec le test.
- 18 classes. Les risques rares sont regroupés en « classe rare ».
- Retirés car absents depuis 2025 : arrêt respiratoire, dommages internes, intoxication.
- Seuils de décision choisis sur une validation, jamais sur le test.

## Tableau comparatif

| Modèle | micro F1 | macro F1 | micro F1 masqué | macro F1 masqué |
|---|---|---|---|---|
| TF-IDF + régression logistique | 0,732 | 0,606 | 0,599 | 0,512 |
| CamemBERT affiné | 0,756 | 0,626 | 0,616 | 0,557 |

« Masqué » : les mots qui nomment un risque sont retirés du motif.

## Modèle retenu : TF-IDF (proposition à valider par le groupe)

- CamemBERT ne gagne que 0,024 en micro F1 et 0,020 en macro F1.
- Le modèle TF-IDF pèse 1,2 Mo, contre environ 445 Mo pour les poids de CamemBERT.
- Il s'entraîne sans GPU.
- Il fonctionne avec le pipeline actuel sans le modifier.

CamemBERT résiste un peu mieux au masquage en macro F1 (0,557 contre 0,512).

## Surveillance

De septembre 2025 à décembre 2026, le micro F1 mensuel varie de 0,633 à 0,842.
Il baisse depuis septembre 2026 et atteint 0,633 en décembre, près du seuil
d'alerte (0,632). Un réentraînement avec les données récentes est recommandé.

## Limites

- Un seul découpage et un seul entraînement de CamemBERT.
- La liste des mots masqués ne couvre pas tous les synonymes.
- Le modèle enregistré n'a pas appris les fiches de test, les plus récentes.
- La liste des risques change avec le temps.
- Ces scores ne se comparent pas à ceux de la première référence (0,711),
  obtenus avec un autre découpage et d'autres classes.
