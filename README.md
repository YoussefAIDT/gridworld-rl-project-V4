# 🤖 GridWorld RL Project — Comparaison DQN DeepMind vs Stable-Baselines3

## 🧠 Description du projet

Ce projet explore la **comparaison entre deux approches Deep Q-Learning** appliquées à un environnement **GridWorld** :

* 🧩 Un **agent DQN inspiré de DeepMind** : utilisant un *Replay Buffer* et deux réseaux (Online / Target) pour stabiliser l’apprentissage.
* ⚙️ Un **agent DQN Stable-Baselines3** : implémentation optimisée et standardisée de la bibliothèque `stable-baselines3`.

L’objectif est de mesurer **la performance, la stabilité et la vitesse de convergence** des deux agents dans des scénarios générés aléatoirement.

---

## 🎯 Objectifs

* Évaluer la robustesse de l’approche DeepMind face à celle de SB3.
* Observer l’impact du replay buffer et du réseau cible.
* Visualiser et comparer les courbes d’apprentissage et les politiques finales apprises.

---

## 🧩 Structure du projet

```
├── main_dqn.py                  # Script principal de comparaison
├── gridworld.py                 # Environnement GridWorld (gym.Env)
├── agent_dqn_deepmind.py        # Agent DQN inspiré de DeepMind
├── results/
│   ├── all_scenarios_configuration.png
│   ├── scenario_sb3_1_comparison.png
│   ├── scenario_sb3_2_comparison.png
│   ├── scenario_sb3_3_comparison.png
│   └── global_summary_sb3_scenarios.png
└── README.md
```

---

## 🧮 Méthodologie

### 🔹 DQN DeepMind

Inspiré de la philosophie **DeepMind Atari** :

* **Replay Buffer** : décorelle les expériences et stabilise l’entraînement.
* **Target Network** : réduit les oscillations de Q-values.
* **ε-greedy** : équilibre entre exploration et exploitation.

L’agent apprend à estimer la fonction ( Q(s, a) ) en minimisant :
[
L = (r + \gamma \max_{a'} Q_{\text{target}}(s', a') - Q_{\text{online}}(s, a))^2
]

### 🔹 DQN Stable-Baselines3

L’implémentation de référence basée sur **PyTorch** et **gymnasium**.
Elle offre une **optimisation interne** (buffer priorisé, synchronisation automatique) et un **cadre reproductible**.

---

## 📊 Résultats comparatifs

| Scénario   |       Agent DeepMind       |       Agent SB3      | Meilleure Performance |
| :--------- | :------------------------: | :------------------: | :-------------------: |
| Scenario 1 |      ✅ Stable & rapide     |   Bonne convergence  |        DeepMind       |
| Scenario 2 |     ✅ Moins de variance    |        Stable        |        DeepMind       |
| Scenario 3 |    Légère surévaluation    |     ✅ Très stable    |          SB3          |
| Global     | **Performant globalement** | **Référence stable** |      ≈ Équivalent     |

---

## 🖼️ Visualisations

Les graphiques produits :

* `all_scenarios_configuration.png` → aperçu des environnements
* `scenario_sb3_X_comparison.png` → comparaison DQN DeepMind vs SB3
* `global_summary_sb3_scenarios.png` → résumé global (récompenses et taux de succès)

---

## ⚙️ Installation

```bash
git clone https://github.com/votre-nom-utilisateur/gridworld-dqn-comparison.git
cd gridworld-dqn-comparison
pip install -r requirements.txt
```

### Fichier `requirements.txt`

```
torch
numpy
matplotlib
gymnasium
stable-baselines3
```

---

## ▶️ Exécution

Lancer la comparaison complète :

```bash
python main_dqn.py
```

Le script :

1. Génère plusieurs scénarios GridWorld.
2. Entraîne les deux agents sur chacun.
3. Sauvegarde les graphiques de comparaison dans `results/`.

---

## 📈 Résumé des performances

> Le **DQN DeepMind** atteint une convergence plus rapide et une meilleure robustesse en environnements dynamiques.
> Le **DQN Stable-Baselines3** offre une stabilité exemplaire et une reproductibilité plus simple.

---

## 👨‍💻 Auteur

**Youssef ES-SAAIDI**
🎓 Étudiant ingénieur à l’ENSAM Meknès — Filière *IA et Technologies des Données*
🤖 Passionné par le *Deep Reinforcement Learning* et la robotique intelligente.

---

## 🏁 Licence

Projet distribué sous licence **MIT**.
Libre utilisation académique et open-source.

---

✨ *"Learning to act intelligently — one grid at a time."*
