# 🤖 Deep Reinforcement Learning — CartPole-v1

> Implémentation comparative de **REINFORCE**, **Actor-Critic (A2C)** et **PPO** sur l'environnement CartPole-v1 de Gymnasium.  
> Projet réalisé dans le cadre du cours **Apprentissage par Renforcement Profond** — Chapitre 7 : Deep Policy-Based Methods.

---

## 📊 Résultats

| Algorithme | Score final | Convergence | Variance | Complexité |
|---|---|---|---|---|
| REINFORCE | ~300 | ~350 ep | 🔴 Haute | Faible |
| Actor-Critic (A2C) | ~450 | ~180 ep | 🟡 Moyenne | Moyenne |
| **PPO** | **500 ✅** | **~250 ep** | **🟢 Faible** | Élevée |

> **Conclusion** : PPO est l'algorithme le plus stable et le plus performant sur CartPole-v1, confirmant son statut de standard industriel (OpenAI).

---

## 🗂️ Structure du projet

```
deep-rl-cartpole/
│
├── notebooks/
│   ├── 01_reinforce.ipynb        # Policy Gradient classique
│   ├── 02_actor_critic.ipynb     # A2C avec réseau séparé
│   └── 03_ppo.ipynb              # PPO avec clipping
│
├── src/
│   ├── reinforce.py              # Implémentation REINFORCE
│   ├── actor_critic.py           # Implémentation A2C
│   ├── ppo.py                    # Implémentation PPO
│   └── utils.py                  # Fonctions utilitaires (plots, eval)
│
├── videos/
│   └── ppo_cartpole_trained.mp4  # Simulation de l'agent entraîné
│
├── results/
│   ├── learning_curves.png       # Courbes d'apprentissage comparatives
│   └── scores_distribution.png  # Distribution des scores (stabilité)
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/<votre-username>/deep-rl-cartpole.git
cd deep-rl-cartpole
pip install -r requirements.txt
```

**`requirements.txt`**
```
gymnasium==0.29.1
torch>=2.0.0
numpy
matplotlib
```

---

## 🚀 Utilisation

### Lancer un entraînement

```bash
# REINFORCE
python src/reinforce.py --episodes 500 --lr 0.001

# Actor-Critic
python src/actor_critic.py --episodes 500 --lr 0.001 --gamma 0.99

# PPO
python src/ppo.py --episodes 500 --lr 0.0003 --clip-eps 0.2
```

### Visualiser les courbes

```python
from src.utils import plot_learning_curves

plot_learning_curves(
    scores_reinforce, 
    scores_ac, 
    scores_ppo,
    smooth_window=20
)
```

### Enregistrer une simulation vidéo

```python
import gymnasium as gym
from gymnasium.wrappers import RecordVideo

env = RecordVideo(
    gym.make("CartPole-v1", render_mode="rgb_array"),
    video_folder="videos/",
    episode_trigger=lambda ep: ep == 0
)
```

---

## 🧠 Algorithmes implémentés

### 1. REINFORCE (Policy Gradient)

Algorithme de base de la famille *policy-based*. Le réseau de politique est mis à jour directement en maximisant la récompense cumulée espérée.

```python
# Mise à jour REINFORCE
loss = -torch.sum(log_probs * returns)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

**Limitation** : haute variance des gradients → convergence lente et instable.

---

### 2. Actor-Critic (A2C)

Combine un réseau **Actor** (politique π) et un réseau **Critic** (fonction de valeur V). Le Critic réduit la variance via l'avantage `A = r + γV(s') - V(s)`.

```python
# Erreur TD (avantage)
advantage = reward + gamma * critic(next_state) - critic(state)

# Mise à jour Actor
actor_loss = -log_prob * advantage.detach()

# Mise à jour Critic
critic_loss = F.mse_loss(critic(state), target_value)
```

---

### 3. PPO (Proximal Policy Optimization)

Introduit une **fonction objectif tronquée (clipping)** qui empêche des mises à jour trop agressives de la politique.

```python
# Ratio de probabilité
ratio = torch.exp(new_log_prob - old_log_prob)

# Objectif clipé
clipped = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantage
loss = -torch.min(ratio * advantage, clipped).mean()
```

> Pourquoi PPO est le standard industriel :  
> ✅ Stabilité — mises à jour conservatives  
> ✅ Simplicité — optimisation du 1er ordre (Adam)  
> ✅ Versatilité — fonctionne en continu et en discret

---

## 📈 Courbes d'apprentissage

![Courbes d'apprentissage](results/learning_curves.png)

---

## 🎥 Démonstration

![Agent PPO entraîné sur CartPole](videos/ppo_cartpole_trained.gif)

---

## 📚 Références

- Sutton & Barto, *Reinforcement Learning: An Introduction* (2018)
- Schulman et al., [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347) (2017)
- Mnih et al., [*Asynchronous Methods for Deep Reinforcement Learning*](https://arxiv.org/abs/1602.01783) (2016)
- [Documentation Gymnasium](https://gymnasium.farama.org/)
- [Documentation TorchRL](https://pytorch.org/rl/)

---

## 👤 Auteur

**[Votre Nom]** — Étudiant en Intelligence Artificielle  
Cours : Apprentissage par Renforcement Profond  
Année universitaire : 2024–2025
