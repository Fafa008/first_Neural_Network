# Premier Réseau de Neurone

## 📋 Description

Ce notebook Jupyter contient une introduction complète à la création et l'utilisation d'un **réseau de neurones à 3 couches** (architecture 2-3-1). Il implémente un perceptron multi-couches simple avec des explications détaillées sur chaque étape du processus.

## 🎯 Objectifs du Projet

- Comprendre l'initialisation des poids et biais d'un réseau de neurones
- Calculer et analyser les normes des matrices de poids
- Implémenter et visualiser la fonction d'activation sigmoïde
- Effectuer la propagation avant (forward propagation)
- Calculer l'erreur avec la fonction de perte (log loss)
- Visualiser la structure du réseau de neurones
- Créer une implémentation généralisée du réseau

## 🔧 Structure du Notebook

### 1. **Génération des poids/biais et calcul des normes**

- Initialisation aléatoire des poids et biais (< 1)
- Calcul des normes de Frobenius
- Architecture : 2 entrées → 3 neurones cachés → 1 sortie

### 2. **Valeurs min/max de la fonction sigmoïde et tracé**

- Implémentation de la fonction sigmoïde : σ(x) = 1/(1+e^(-x))
- Visualisation graphique
- Démonstration que σ(x) ∈ [0, 1]

### 3. **Calcul de la sortie finale avec un vecteur d'entrée**

- Propagation avant à travers les couches
- Étape 1 : Couche cachée → zh = Wh·x + bh, ah = σ(zh)
- Étape 2 : Couche sortie → zo = Wo·ah + bo, ao = σ(zo)

### 4. **Calcul de l'erreur**

- Implémentation de la fonction de perte logarithmique (log loss)
- Formule : L = -(y·ln(y_pred) + (1-y)·ln(1-y_pred))
- Gestion numérique pour éviter log(0)

### 5. **Graphe simplifié du réseau**

- Visualisation de la structure du réseau avec matplotlib
- Affichage des couches (entrée, cachée, sortie)
- Représentation des connexions entre neurones

### 6. **Programme généralisé pour un réseau à 3 couches (n, m, k)**

- Fonction d'initialisation `init_network(n, m, k)`
- Fonction de propagation `forward_propagation(...)`
- Implémentation réutilisable et flexible

## 📊 Paramètres de Réseau

| Paramètre             | Valeur                              |
| --------------------- | ----------------------------------- |
| Entrées (n)           | 2                                   |
| Neurones cachés (m)   | 3                                   |
| Sorties (k)           | 1                                   |
| Fonction d'activation | Sigmoïde                            |
| Perte                 | Log Loss (entropie croisée binaire) |

## 📦 Dépendances

```python
numpy         # Calculs matriciels
matplotlib    # Visualisations
```

## 🚀 Utilisation

### Exécuter le notebook en entier :

1. Ouvrir le fichier `Premier Reseau de Neurone.ipynb`
2. Exécuter toutes les cellules (Shift+Ctrl+Enter)

### Utiliser la fonction généralisée :

```python
# Créer un réseau 2-3-1
Wh, bh, Wo, bo = init_network(2, 3, 1)

# Faire une prédiction
input_vect = np.array([[0.5], [0.8]])
output = forward_propagation(input_vect, Wh, bh, Wo, bo)
```

## 📈 Exemple de Sortie

Pour une entrée `[0.5, 0.8]` :

- Sortie cachée (ah) : vecteur 3×1
- Sortie finale (ao) : valeur entre 0 et 1

## 📝 Notes Pédagogiques

- Ce projet est conçu pour le **Master 1 - Filière Mathématiques** de l'ENI
- Les explications couvrent les concepts fondamentaux du deep learning
- Idéal pour comprendre avant de passer à des frameworks comme TensorFlow ou PyTorch

## 🔗 Ressources

- NumPy Documentation : https://numpy.org/
- Matplotlib Documentation : https://matplotlib.org/

## ✍️ Auteur

Cours ENI - Master 1 Mathématiques

---

**Dernière mise à jour** : 26 mai 2026
