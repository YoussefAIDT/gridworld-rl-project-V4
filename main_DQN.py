from gridworld import GridWorldEnv
# Note: nous n'importons plus agent_dqn.py
from agent_dqn_deepmind import DQNDeepMindAgent
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
import sys
import io
import torch
import time

# --- NOUVEAUX IMPORTS POUR STABLE BASELINES 3 ---
try:
    from stable_baselines3 import DQN as SB3_DQN
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
except ImportError:
    print("ERREUR: 'stable-baselines3' ou 'gymnasium' non trouvé.")
    print("Veuillez l'installer avec : pip install stable-baselines3 gymnasium")
    sys.exit(1)
# --- FIN DES NOUVEAUX IMPORTS ---

# Définir le device (GPU si disponible)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Configuration de l'encodage pour Windows
if sys.platform == 'win32':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    except Exception as e:
        print(f"Warning: Could not set stdout encoding to utf-8. {e}")

# ===========================
# CONFIGURATION GLOBALE
# ===========================
RANDOM_SEED = 42
MAX_EPISODES = 100 
NUM_SCENARIOS = 3 

# Hyperparamètres DQN (partagés)
ALPHA = 0.001
GAMMA = 0.99
EPSILON = 1.0
EPSILON_DECAY = 0.995 
EPSILON_MIN = 0.01
HIDDEN_SIZE = 128
MEMORY_CAPACITY = 10000 
BATCH_SIZE = 64
TARGET_UPDATE_FREQ = 10 # Utilisé uniquement par notre agent custom

# Fixer les seeds
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_SEED)

# ===========================
# GÉNÉRATION DES SCÉNARIOS
# (Identique au fichier précédent)
# ===========================
def generate_scenarios(num_scenarios=3):
    """
    Génère N scénarios différents.
    S'assure que le goal est à au moins 3 cases de distance (Manhattan) du start.
    """
    # ... (code identique à main_comparison_modified.py) ...
    print(f"Génération de {num_scenarios} scénarios...")
    scenarios = []
    
    # Tailles de grille alternées
    grid_sizes = [(5, 5), (6, 6), (5, 5), (6, 6), (5, 5), 
                  (6, 6), (5, 5), (6, 6), (5, 5), (6, 6)]
    
    for i in range(num_scenarios):
        width, height = grid_sizes[i]
        total_cells = width * height
        
        num_obstacles = max(2, int(total_cells * 0.1))
        num_goals = 1 
        
        all_positions = list(range(1, total_cells))

        min_distance = 3 
        potential_goals = []
        for pos in all_positions:
            r, c = divmod(pos, width)
            if (r + c) >= min_distance:
                potential_goals.append(pos)
        
        if not potential_goals:
            print(f"Warning: Scénario {i+1} - N'a pas pu trouver de goal à {min_distance} cases. Utilisation de la méthode standard.")
            potential_goals = all_positions

        np.random.shuffle(potential_goals)
        
        if not potential_goals:
            goals = [all_positions[-1]]
        else:
            goals = [potential_goals.pop(0)] 
        
        available_for_obstacles = list(set(all_positions) - set(goals))
        np.random.shuffle(available_for_obstacles)
        
        obstacles = available_for_obstacles[:num_obstacles]
        
        move_prob = np.random.uniform(0.2, 0.5)
        
        scenario = {
            'id': i + 1,
            'width': width,
            'height': height,
            'goals': goals,
            'obstacles': obstacles,
            'moving_goals': True, # Important pour tester la robustesse
            'moving_obstacles': False,
            'move_probability': move_prob
        }
        
        scenarios.append(scenario)
    
    return scenarios

# ===========================
# FONCTIONS DE VISUALISATION
# (Identiques au fichier précédent)
# ===========================
def render_scenario_grid(scenario, ax, title="Scénario"):
    # ... (code identique à main_comparison_modified.py) ...
    width = scenario['width']
    height = scenario['height']
    grid = np.zeros((height, width, 3))
    
    background_color = np.array([173, 216, 230])/255
    start_color = np.array([0, 255, 0])/255
    goal_color = np.array([255, 0, 0])/255
    obstacle_color = np.array([0, 0, 0])/255
    
    grid[:, :] = background_color
    grid[0, 0] = start_color
    
    for obs in scenario['obstacles']:
        r, c = divmod(obs, width)
        if 0 <= r < height and 0 <= c < width:
            grid[r, c] = obstacle_color
    
    for goal in scenario['goals']:
        gr, gc = divmod(goal, width)
        if 0 <= gr < height and 0 <= gc < width:
            grid[gr, gc] = goal_color
    
    ax.imshow(grid)
    ax.set_xticks(np.arange(-0.5, width, 1))
    ax.set_yticks(np.arange(-0.5, height, 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(color="black", linewidth=1)
    ax.set_title(f"{title}\n{width}x{height} - {len(scenario['goals'])} goals - {len(scenario['obstacles'])} obs\nMove prob: {scenario['move_probability']:.2f}", 
                fontsize=9, fontweight='bold')

def plot_path_on_grid(ax, scenario, path, title):
    # ... (code identique à main_comparison_modified.py) ...
    width = scenario['width']
    height = scenario['height']
    
    grid = np.zeros((height, width, 3))
    background_color = np.array([255, 255, 255])/255
    start_color = np.array([0, 255, 0])/255
    goal_color = np.array([255, 0, 0])/255
    obstacle_color = np.array([0, 0, 0])/255
    path_color = np.array([173, 216, 230])/255
    
    grid[:, :] = background_color
    
    for obs in scenario['obstacles']:
        r, c = divmod(obs, width)
        if 0 <= r < height and 0 <= c < width: grid[r, c] = obstacle_color
    
    for goal in scenario['goals']:
        gr, gc = divmod(goal, width)
        if 0 <= gr < height and 0 <= gc < width: grid[gr, gc] = goal_color

    if path:
        for pos in path[1:-1]:
            r, c = divmod(pos, width)
            if 0 <= r < height and 0 <= c < width: grid[r, c] = path_color
    
    grid[0, 0] = start_color
    if path and path[-1] in scenario['goals']:
        gr, gc = divmod(path[-1], width)
        if 0 <= gr < height and 0 <= gc < width: grid[gr, gc] = goal_color
    elif path:
        fr, fc = divmod(path[-1], width)
        fail_color = np.array([255, 165, 0])/255
        if 0 <= fr < height and 0 <= fc < width: grid[fr, fc] = fail_color

    ax.imshow(grid)
    ax.set_xticks(np.arange(-0.5, width, 1))
    ax.set_yticks(np.arange(-0.5, height, 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(color="black", linewidth=1)
    ax.set_title(title, fontsize=10, fontweight='bold')
    
    if path:
        for i in range(len(path) - 1):
            r1, c1 = divmod(path[i], width)
            r2, c2 = divmod(path[i+1], width)
            c1_center, r1_center = c1, r1
            c2_center, r2_center = c2, r2
            dc = (c2_center - c1_center) * 0.4
            dr = (r2_center - r1_center) * 0.4
            
            if dc != 0 or dr != 0:
                ax.arrow(c1_center, r1_center, dc, dr, 
                         head_width=0.2, head_length=0.15, 
                         fc='black', ec='black', length_includes_head=True)

def plot_scenario_comparison(results, scenario):
    """
    Trace la comparaison pour un scénario donné
    MODIFIÉ: Compare SB3 DQN vs DQN DeepMind
    """
    print(f"Génération du graphique pour le scénario {scenario['id']}...")
    try:
        fig = plt.figure(figsize=(18, 10))
        gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)
        
        fig.suptitle(f"SCÉNARIO {scenario['id']} - {scenario['width']}x{scenario['height']} "
                     f"({len(scenario['goals'])} goals, {len(scenario['obstacles'])} obstacles)", 
                     fontsize=14, fontweight='bold')
        
        window = 20
        # --- MODIFIÉ: Nouvelles couleurs et labels ---
        colors = {'sb3': 'green', 'deepmind': 'red'}
        
        # 1: Configuration
        ax_config = fig.add_subplot(gs[0, 0])
        render_scenario_grid(scenario, ax_config, "Configuration")
        
        # Data
        rewards_sb3 = results['sb3']['rewards']
        rewards_deepmind = results['deepmind']['rewards']
        steps_sb3 = results['sb3']['steps']
        steps_deepmind = results['deepmind']['steps']
        losses_sb3 = results['sb3']['losses']
        losses_deepmind = results['deepmind']['losses']

        # 2: Rewards SB3 DQN
        ax1 = fig.add_subplot(gs[0, 1])
        if len(rewards_sb3) >= window:
            rewards_smooth = np.convolve(rewards_sb3, np.ones(window)/window, mode='valid')
            ax1.plot(rewards_smooth, color=colors['sb3'], linewidth=2, label='SB3 DQN')
        else:
            ax1.plot(rewards_sb3, color=colors['sb3'], linewidth=2, label='SB3 DQN')
        ax1.set_title('SB3 DQN - Rewards', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 3: Rewards DQN DeepMind
        ax2 = fig.add_subplot(gs[0, 2])
        if len(rewards_deepmind) >= window:
            rewards_smooth = np.convolve(rewards_deepmind, np.ones(window)/window, mode='valid')
            ax2.plot(rewards_smooth, color=colors['deepmind'], linewidth=2, label='DQN DeepMind')
        else:
            ax2.plot(rewards_deepmind, color=colors['deepmind'], linewidth=2, label='DQN DeepMind')
        ax2.set_title('DQN DeepMind - Rewards', fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 4: Steps comparés
        ax3 = fig.add_subplot(gs[1, 0])
        if len(steps_sb3) >= window:
            steps_smooth_s = np.convolve(steps_sb3, np.ones(window)/window, mode='valid')
            ax3.plot(steps_smooth_s, color=colors['sb3'], label='SB3 DQN')
        if len(steps_deepmind) >= window:
            steps_smooth_d = np.convolve(steps_deepmind, np.ones(window)/window, mode='valid')
            ax3.plot(steps_smooth_d, color=colors['deepmind'], label='DQN DeepMind')
        ax3.set_title('Comparaison Steps', fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 5: Loss comparées
        ax4 = fig.add_subplot(gs[1, 1])
        if len(losses_sb3) >= window:
            losses_smooth_s = np.convolve(losses_sb3, np.ones(window)/window, mode='valid')
            ax4.plot(losses_smooth_s, color=colors['sb3'], label='SB3 DQN')
        if len(losses_deepmind) >= window:
            losses_smooth_d = np.convolve(losses_deepmind, np.ones(window)/window, mode='valid')
            ax4.plot(losses_smooth_d, color=colors['deepmind'], label='DQN DeepMind')
        ax4.set_title('Comparaison Loss', fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 6: Epsilon
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.plot(results['sb3']['epsilons'], color=colors['sb3'], label='SB3 DQN')
        ax5.plot(results['deepmind']['epsilons'], color=colors['deepmind'], label='DQN DeepMind')
        ax5.set_title('Décroissance Epsilon', fontweight='bold')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # --- MODIFICATION COMMENCE ---
        
        # Subplot 7: Trajet SB3 DQN
        ax6 = fig.add_subplot(gs[2, 0])
        path_sb3 = results['sb3'].get('final_path', [])
        plot_path_on_grid(ax6, scenario, path_sb3, "Trajet Final (SB3 DQN)")
        
        # Subplot 8: Trajet DQN DeepMind
        ax7 = fig.add_subplot(gs[2, 1])
        path_deepmind = results['deepmind'].get('final_path', [])
        plot_path_on_grid(ax7, scenario, path_deepmind, "Trajet Final (DQN DeepMind)")

        # Subplot 9: Statistiques textuelles
        ax8 = fig.add_subplot(gs[2, 2])
        ax8.axis('off')
        
        mean_rewards_sb3 = np.mean(rewards_sb3[-50:])
        mean_rewards_deepmind = np.mean(rewards_deepmind[-50:])
        
        stats_text = f"""
    STATS FINALES (50 derniers épisodes)

    SB3 DQN:
      Reward: {mean_rewards_sb3:.2f}
      Succès: {results['sb3']['success_rate']:.1f}%
      
    DQN DeepMind (Custom):
      Reward: {mean_rewards_deepmind:.2f}
      Succès: {results['deepmind']['success_rate']:.1f}%
      Memory: {results['deepmind']['memory_size']}
      
    GAGNANT: {results.get('winner', 'N/A')}
        """
        ax8.text(0.1, 0.5, stats_text, fontsize=10, verticalalignment='center',
                fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.savefig(f'scenario_sb3_{scenario["id"]}_comparison.png', dpi=100, bbox_inches='tight')
        plt.close(fig) 
        print(f"✓ Graphique 'scenario_sb3_{scenario['id']}_comparison.png' sauvegardé.")
    except Exception as e:
        print(f"ERREUR lors de la génération du graphique pour scénario {scenario['id']}: {e}")
        import traceback
        traceback.print_exc()


# ===========================
# ENTRAÎNEMENT
# ===========================

# --- NOUVEAU: Callback pour SB3 ---
class SB3LogCallback(BaseCallback):
    """
    Callback pour Stable Baselines 3 afin de logguer les stats à chaque épisode.
    """
    def __init__(self, max_episodes, agent_name="Agent"):
        super(SB3LogCallback, self).__init__(verbose=0)
        self.max_episodes = max_episodes
        self.agent_name = agent_name
        self.episode_count = 0
        
        # Listes pour stocker les données
        self.rewards = []
        self.steps = []
        self.losses = []
        self.epsilons = []

    def _on_step(self) -> bool:
        # Vérifier si l'épisode est terminé (fonctionne avec DummyVecEnv)
        if self.locals['dones'][0]:
            self.episode_count += 1
            
            # Récupérer les infos de l'épisode
            info = self.locals['infos'][0].get('episode')
            if info:
                self.rewards.append(info['r'])
                self.steps.append(info['l'])
            
            # Essayer de logger la loss et l'epsilon
            try:
                # MODIFICATION: L'API du logger SB3 a changé.
                # 'get_scalar' n'existe plus, on utilise 'name_to_value.get()'
                loss_value = self.model.logger.name_to_value.get('train/loss')
                if loss_value is not None:
                    self.losses.append(loss_value)
                else:
                    self.losses.append(0) # Pas de loss si pas d'update
            except (KeyError, AttributeError): # Rendu plus robuste
                self.losses.append(0) # Pas encore de loss logguée
            
            self.epsilons.append(self.model.exploration_rate)

            # Affichage de la progression
            if (self.episode_count % (self.max_episodes // 5) == 0 or self.episode_count == self.max_episodes):
                if self.max_episodes >= 5 and info:
                    print(f"    [{self.agent_name} - Ep. {self.episode_count}/{self.max_episodes}] "
                          f"Reward: {info['r']:.2f}, Steps: {info['l']}, "
                          f"Avg Loss: {np.mean(self.losses[-20:]):.4f}, Epsilon: {self.model.exploration_rate:.3f}")

        # Continuer jusqu'à ce que le nombre d'épisodes soit atteint
        return self.episode_count < self.max_episodes

# --- NOUVELLE FONCTION AJOUTÉE ---
def train_sb3_agent(vec_env, non_vec_env, max_episodes, agent_name="Agent"):
    """
    Initialise et entraîne un agent DQN de Stable Baselines 3.
    """
    start_time_agent = time.time()
    
    # SB3 s'entraîne par 'timesteps'. Le callback arrêtera l'entraînement
    # après 'max_episodes'. Nous avons juste besoin d'une limite de timesteps 
    # suffisamment élevée pour ne pas arrêter l'entraînement prématurément.
    # Estimation: max_episodes * (steps_max_par_episode)
    max_steps_per_episode = non_vec_env.grid_width * non_vec_env.grid_height * 2
    total_timesteps_limit = max_episodes * max_steps_per_episode + 1000 # Ajout d'un buffer
    
    print(f"Entraînement SB3 pour ~{max_episodes} épisodes (max {total_timesteps_limit} timesteps)...")

    # Initialiser le callback
    callback = SB3LogCallback(max_episodes=max_episodes, agent_name=agent_name)

    # Initialiser le modèle SB3 DQN
    # Nous lions les hyperparamètres autant que possible
    model = SB3_DQN(
        "MlpPolicy",
        vec_env,
        learning_rate=ALPHA,
        buffer_size=MEMORY_CAPACITY,
        learning_starts=100, # Commencer à apprendre après 100 steps
        batch_size=BATCH_SIZE,
        gamma=GAMMA,
        train_freq=(1, "step"), # Entraîner à chaque step
        gradient_steps=1,
        # SB3 a sa propre gestion de l'update du target network (par défaut 10000 steps)
        # et de l'exploration (par défaut 0.1 fraction, final 0.05)
        # Nous les laissons par défaut pour une comparaison "standard"
        policy_kwargs=dict(net_arch=[HIDDEN_SIZE, HIDDEN_SIZE]), # 2 couches
        verbose=0,
        seed=RANDOM_SEED,
        device=device
    )
    
    # Entraîner le modèle
    try:
        model.learn(total_timesteps=total_timesteps_limit, callback=callback)
    except Exception as e:
        print(f"ERREUR pendant model.learn() de SB3: {e}")
        import traceback
        traceback.print_exc()

    end_time_agent = time.time()
    print(f"    -> Temps d'entraînement ({agent_name}): {end_time_agent - start_time_agent:.2f}s")
    
    # Récupérer les résultats du callback
    results = {
        'rewards': callback.rewards,
        'steps': callback.steps,
        'losses': callback.losses,
        'epsilons': callback.epsilons,
    }
    
    # Calculer le taux de succès (basé sur le reward final > 0)
    # Un succès est un reward de 10 (ou proche)
    successes = sum(1 for r in callback.rewards if r > 5) 
    success_rate = (successes / len(callback.rewards)) * 100 if callback.rewards else 0
    results['success_rate'] = success_rate

    return model, results
# --- FIN DE LA NOUVELLE FONCTION ---

# --- NOUVEAU: Fonction de test pour SB3 ---
def run_test_episode_sb3(model, env):
    """Exécute un épisode en mode test (exploitation) pour un agent SB3."""
    path = []
    
    # SB3 gère son propre reset
    state = env.reset() 
    if isinstance(state, tuple):
        state = state[0]

    path.append(state)
    done = False
    steps = 0
    max_steps = env.grid_width * env.grid_height * 3
    
    while not done and steps < max_steps:
        # deterministic=True -> mode exploitation
        action, _ = model.predict(state, deterministic=True) 
        
        # --- CORRECTION DE L'ERREUR INDEXERROR ---
        # Gérer le cas où 'action' est un array 0D (ex: array(2))
        # ou un array 1D (ex: array([2])) ou un int
        final_action = action
        if isinstance(action, np.ndarray):
            if action.ndim == 0:
                final_action = action.item() # Extraire la valeur d'un array 0D
            else:
                final_action = action[0] # Prendre le premier élément d'un array 1D
        # --- FIN CORRECTION ---
        
        next_state, reward, terminated, truncated, _ = env.step(final_action)
        
        done = terminated or truncated
        state = next_state
        path.append(state)
        steps += 1
    
    success = state in env.goal_states
    return path, success

# --- MODIFIÉ: Renommée pour plus de clarté ---
def run_test_episode_custom(agent, env):
    """Exécute un épisode en mode test (exploitation) pour notre agent custom."""
    path = []
    agent.epsilon = 0 # Mode exploitation pure
    
    state, _ = env.reset()
    path.append(state)
    done = False
    steps = 0
    max_steps = env.grid_width * env.grid_height * 3
    
    while not done and steps < max_steps:
        action = agent.select_action(state) # action sera la meilleure
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        state = next_state
        path.append(state)
        steps += 1
    
    success = state in env.goal_states
    return path, success

# --- MODIFIÉ: Renommée pour plus de clarté ---
def train_custom_deepmind(agent, env, max_episodes, agent_name="Agent"):
    """Entraîne notre agent custom (anciennement train_agent_on_scenario)"""
    rewards_per_episode = []
    steps_per_episode = []
    losses_per_episode = []
    epsilon_per_episode = []
    successes = 0
    
    start_time_agent = time.time()
    
    for episode in range(max_episodes):
        state, _ = env.reset()
        done = False
        total_reward, total_loss, steps, loss_count = 0, 0, 0, 0
        
        max_steps_per_episode = env.grid_width * env.grid_height * 2 
        
        while not done and steps < max_steps_per_episode:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            
            loss = agent.update(state, action, reward, next_state, terminated)
            
            if loss > 0:
                total_loss += loss
                loss_count += 1
            
            total_reward += reward
            state = next_state
            steps += 1
            
            if terminated or truncated:
                done = True
                if state in env.goal_states:
                    successes += 1
        
        agent.decay_epsilon()
        
        avg_loss = total_loss / loss_count if loss_count > 0 else 0
        rewards_per_episode.append(total_reward)
        steps_per_episode.append(steps)
        losses_per_episode.append(avg_loss)
        epsilon_per_episode.append(agent.epsilon)

        if (episode + 1) % (max_episodes // 5) == 0 or episode == max_episodes - 1:
            if max_episodes >= 5:
                print(f"    [{agent_name} - Ep. {episode + 1}/{max_episodes}] "
                      f"Reward: {total_reward:.2f}, Steps: {steps}, "
                      f"Avg Loss: {avg_loss:.4f}, Epsilon: {agent.epsilon:.3f}")
            elif episode == max_episodes - 1:
                print(f"    [{agent_name} - Ep. {episode + 1}/{max_episodes}] "
                      f"Reward: {total_reward:.2f}, Steps: {steps}, "
                      f"Avg Loss: {avg_loss:.4f}, Epsilon: {agent.epsilon:.3f}")

    end_time_agent = time.time()
    print(f"    -> Temps d'entraînement ({agent_name}): {end_time_agent - start_time_agent:.2f}s")
    
    success_rate = (successes / max_episodes) * 100 if max_episodes > 0 else 0
    
    return {
        'rewards': rewards_per_episode,
        'steps': steps_per_episode,
        'losses': losses_per_episode,
        'epsilons': epsilon_per_episode,
        'success_rate': success_rate
    }

# --- MODIFIÉ: Fonction principale du scénario ---
def run_scenario(scenario, max_episodes):
    """
    Exécute un scénario complet avec les deux agents
    MODIFIÉ: Compare SB3 DQN vs DQN DeepMind
    """
    print(f"\n{'='*70}")
    print(f"SCÉNARIO {scenario['id']}/{NUM_SCENARIOS}: {scenario['width']}x{scenario['height']}")
    print(f"Goals: {len(scenario['goals'])} (Mobiles: {scenario['moving_goals']})")
    print(f"Obstacles: {len(scenario['obstacles'])} (Fixes)")
    print(f"Move probability: {scenario['move_probability']:.2f}")
    print(f"{'='*70}")
    
    # 1. Créer l'environnement NON-vectorisé (pour custom agent et tests)
    env = GridWorldEnv(
        grid_width=scenario['width'],
        grid_height=scenario['height'],
        goal_states=scenario['goals'],
        obstacles=scenario['obstacles'],
        moving_goals=scenario['moving_goals'],
        moving_obstacles=scenario['moving_obstacles'],
        move_probability=scenario['move_probability']
    )
    
    # 2. Créer l'environnement VECTORISÉ (pour SB3)
    # Monitor est important pour que SB3 loggue les rewards/steps de l'épisode
    def make_env():
        env_sb3 = GridWorldEnv(
            grid_width=scenario['width'],
            grid_height=scenario['height'],
            goal_states=scenario['goals'],
            obstacles=scenario['obstacles'],
            moving_goals=scenario['moving_goals'],
            moving_obstacles=scenario['moving_obstacles'],
            move_probability=scenario['move_probability']
        )
        env_sb3 = Monitor(env_sb3) # Wrapper SB3 pour le logging
        return env_sb3
        
    vec_env = DummyVecEnv([make_env])
    
    
    # Patch pour notre agent custom
    try:
        env.state_space_size = env.observation_space.n
        env.action_space_size = env.action_space.n
    except AttributeError:
        print("ERREUR: L'environnement 'env' n'a pas les attributs 'observation_space.n' ou 'action_space.n'.")
        return {} 
    
    # === Agent 1: SB3 DQN ===
    print("\n[1/2] Entraînement SB3 DQN...")
    model_sb3, results_sb3 = train_sb3_agent(vec_env, env, max_episodes, "SB3 DQN")
    
    print(f"    -> Reward moyen final (50 derniers): {np.mean(results_sb3['rewards'][-50:]):.2f}")
    print(f"    -> Taux de succès: {results_sb3['success_rate']:.1f}%")
    
    # === Agent 2: DQN DeepMind (Custom) ===
    print("\n[2/2] Entraînement DQN DeepMind (Custom)...")
    agent_deepmind = DQNDeepMindAgent(env, alpha=ALPHA, gamma=GAMMA, epsilon=EPSILON,
                                     epsilon_decay=EPSILON_DECAY, epsilon_min=EPSILON_MIN,
                                     hidden_size=HIDDEN_SIZE, memory_capacity=MEMORY_CAPACITY,
                                     batch_size=BATCH_SIZE, target_update_freq=TARGET_UPDATE_FREQ)
    
    results_deepmind = train_custom_deepmind(agent_deepmind, env, max_episodes, "DQN DeepMind")
    results_deepmind['memory_size'] = len(agent_deepmind.memory)
    
    print(f"    -> Reward moyen final (50 derniers): {np.mean(results_deepmind['rewards'][-50:]):.2f}")
    print(f"    -> Taux de succès: {results_deepmind['success_rate']:.1f}%")
    
    # === Tests finaux ===
    print("\n[3/3] Exécution des tests finaux (exploitation)...")
    path_sb3, success_sb3_test = run_test_episode_sb3(model_sb3, env)
    print(f"    -> Chemin SB3 (longueur {len(path_sb3)}): {'Succès' if success_sb3_test else 'Echec'}")
    
    path_deepmind, success_deepmind_test = run_test_episode_custom(agent_deepmind, env)
    print(f"    -> Chemin DeepMind (longueur {len(path_deepmind)}): {'Succès' if success_deepmind_test else 'Echec'}")
    
    results_sb3['final_path'] = path_sb3
    results_deepmind['final_path'] = path_deepmind
    
    # Déterminer le gagnant
    mean_reward_sb3 = np.mean(results_sb3['rewards'][-50:])
    mean_reward_deepmind = np.mean(results_deepmind['rewards'][-50:])
    
    if mean_reward_deepmind > mean_reward_sb3:
        winner = 'DQN DeepMind'
    elif mean_reward_sb3 > mean_reward_deepmind:
        winner = 'SB3 DQN'
    else:
        winner = 'Égalité'
        
    print(f"\n✓ GAGNANT (Scénario {scenario['id']}): {winner}")
    
    return {
        'sb3': results_sb3, # Renommé de 'simple' à 'sb3'
        'deepmind': results_deepmind,
        'winner': winner
    }

# ===========================
# ANALYSE GLOBALE
# ===========================

def plot_global_summary(all_results, scenarios):
    """
    Trace un résumé global
    MODIFIÉ: Compare SB3 DQN vs DQN DeepMind
    """
    print("Génération du graphique de résumé global...")
    try:
        num_scenarios = len(scenarios)
        if num_scenarios == 0:
            print("Aucun résultat à afficher.")
            return

        fig = plt.figure(figsize=(16, 10))
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        fig.suptitle(f'RÉSUMÉ GLOBAL - COMPARAISON SB3 vs Custom ({num_scenarios} SCÉNARIOS)', 
                     fontsize=16, fontweight='bold')
        
        scenario_ids = [s['id'] for s in scenarios]
        
        # Données
        rewards_sb3 = [np.mean(all_results[i]['sb3']['rewards'][-50:]) for i in range(num_scenarios)]
        rewards_deepmind = [np.mean(all_results[i]['deepmind']['rewards'][-50:]) for i in range(num_scenarios)]
        success_sb3 = [all_results[i]['sb3']['success_rate'] for i in range(num_scenarios)]
        success_deepmind = [all_results[i]['deepmind']['success_rate'] for i in range(num_scenarios)]
        winners = [all_results[i]['winner'] for i in range(num_scenarios)]
        
        x = np.arange(num_scenarios)
        width = 0.35
        
        # 1. Rewards moyens
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.bar(x - width/2, rewards_sb3, width, label='SB3 DQN', color='green', alpha=0.7)
        ax1.bar(x + width/2, rewards_deepmind, width, label='DQN DeepMind', color='red', alpha=0.7)
        ax1.set_ylabel('Reward moyen final')
        ax1.set_title('Rewards finaux par scénario', fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(scenario_ids)
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y')
        
        # 2. Taux de succès
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.bar(x - width/2, success_sb3, width, label='SB3 DQN', color='green', alpha=0.7)
        ax2.bar(x + width/2, rewards_deepmind, width, label='DQN DeepMind', color='red', alpha=0.7)
        ax2.set_ylabel('Taux de succès (%)')
        ax2.set_title('Taux de succès par scénario', fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(scenario_ids)
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 3. Nombre de victoires
        ax3 = fig.add_subplot(gs[0, 2])
        win_counts = {'SB3 DQN': winners.count('SB3 DQN'), 
                      'DQN DeepMind': winners.count('DQN DeepMind'),
                      'Égalité': winners.count('Égalité')}
        ax3.bar(win_counts.keys(), win_counts.values(), color=['green', 'red', 'grey'], alpha=0.7)
        ax3.set_ylabel('Nombre de victoires')
        ax3.set_title('Nombre de scénarios gagnés', fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='y')
        for i, v in enumerate(win_counts.values()):
            ax3.text(i, v + 0.05, str(v), ha='center', fontweight='bold', fontsize=12)
        
        # 4. Statistiques globales
        ax4 = fig.add_subplot(gs[1, :])
        ax4.axis('off')
        
        stats_text = f"""
    STATISTIQUES GLOBALES ({num_scenarios} scénarios)

    SB3 DQN:
      Reward moyen: {np.mean(rewards_sb3):.2f}
      Succès moyen: {np.mean(success_sb3):.1f}%
      Victoires: {win_counts['SB3 DQN']}

    DQN DeepMind (Custom):
      Reward moyen: {np.mean(rewards_deepmind):.2f}
      Succès moyen: {np.mean(success_deepmind):.1f}%
      Victoires: {win_counts['DQN DeepMind']}
      
    Égalités: {win_counts['Égalité']}
      
    CHAMPION GLOBAL: {max(win_counts, key=win_counts.get)}
        """
        
        ax4.text(0.5, 0.5, stats_text, fontsize=12, verticalalignment='center', horizontalalignment='center',
                fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig('global_summary_sb3_comparison.png', dpi=100, bbox_inches='tight')
        print("✓ Graphique 'global_summary_sb3_comparison.png' sauvegardé.")
        plt.close(fig)

    except Exception as e:
        print(f"ERREUR lors de la génération du résumé global: {e}")

# ===========================
# MAIN
# ===========================

def main():
    """Fonction principale - Exécute N scénarios"""
    start_time_total = time.time()
    
    print("\n" + "="*70)
    print("COMPARAISON AUTOMATIQUE: SB3 DQN vs DQN DEEPMIND (Custom)")
    print(f"{NUM_SCENARIOS} SCÉNARIOS ALÉATOIRES - {MAX_EPISODES} EPISODES/SCÉNARIO")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  - Device: {device}")
    print(f"  - Seed: {RANDOM_SEED}")
    print(f"  - Hyperparams partagés (Alpha, Gamma, Mem, Batch):")
    print(f"    - Alpha (LR): {ALPHA}, Gamma: {GAMMA}")
    print(f"    - Memory: {MEMORY_CAPACITY}, Batch: {BATCH_SIZE}")
    print(f"  - Hyperparams Custom (Epsilon, Target Freq):")
    print(f"    - Epsilon: {EPSILON} -> {EPSILON_MIN} (Decay: {EPSILON_DECAY})")
    print(f"    - Target Freq: {TARGET_UPDATE_FREQ} episodes")
    print(f"  - SB3 utilise ses propres stratégies de decay et d'update.")
    
    # 1. Générer les scénarios
    print("\n[Phase 1/3] Génération des scénarios...")
    scenarios = generate_scenarios(NUM_SCENARIOS)
    
    # 2. Visualiser les scénarios
    print("\n[Phase 2/3] Visualisation des scénarios...")
    try:
        fig, axes = plt.subplots(1, NUM_SCENARIOS, figsize=(5 * NUM_SCENARIOS, 5))
        if NUM_SCENARIOS == 1: axes = [axes]
        fig.suptitle(f'CONFIGURATION DES {NUM_SCENARIOS} SCÉNARIOS', fontsize=16, fontweight='bold')
        
        for i, scenario in enumerate(scenarios):
            render_scenario_grid(scenario, axes[i], f"Scénario {scenario['id']}")
        
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig('all_scenarios_configuration.png', dpi=100, bbox_inches='tight')
        print("✓ Graphique 'all_scenarios_configuration.png' sauvegardé.")
        plt.close(fig)
    except Exception as e:
        print(f"ERREUR lors de la visualisation des scénarios: {e}")
    
    # 3. Exécuter tous les scénarios
    print("\n[Phase 3/3] Exécution des scénarios...")
    all_results = []
    
    for scenario in scenarios:
        results = run_scenario(scenario, MAX_EPISODES)
        if not results: 
            continue
        all_results.append(results)
        
        plot_scenario_comparison(results, scenario)
    
    # 4. Résumé global
    print("\n" + "="*70)
    print("GÉNÉRATION DU RÉSUMÉ GLOBAL...")
    print("="*70)
    if all_results:
        plot_global_summary(all_results, scenarios)
    else:
        print("Aucun résultat n'a été collecté.")

    # 5. Statistiques finales
    print("\n" + "="*70)
    print("STATISTIQUES FINALES")
    print("="*70)
    
    if all_results:
        wins_sb3 = sum(1 for r in all_results if r['winner'] == 'SB3 DQN')
        wins_deepmind = sum(1 for r in all_results if r['winner'] == 'DQN DeepMind')
        wins_tie = sum(1 for r in all_results if r['winner'] == 'Égalité')
        
        avg_rewards_sb3 = np.mean([np.mean(r['sb3']['rewards'][-50:]) for r in all_results])
        avg_rewards_deepmind = np.mean([np.mean(r['deepmind']['rewards'][-50:]) for r in all_results])
        avg_success_sb3 = np.mean([r['sb3']['success_rate'] for r in all_results])
        avg_success_deepmind = np.mean([r['deepmind']['success_rate'] for r in all_results])
        
        print("\nRÉSULTATS GLOBAUX:")
        print(f"\nSB3 DQN:")
        print(f"  - Victoires: {wins_sb3}/{NUM_SCENARIOS}")
        print(f"  - Reward moyen: {avg_rewards_sb3:.2f}")
        print(f"  - Taux de succès moyen: {avg_success_sb3:.1f}%")
        
        print(f"\nDQN DeepMind (Custom):")
        print(f"  - Victoires: {wins_deepmind}/{NUM_SCENARIOS}")
        print(f"  - Reward moyen: {avg_rewards_deepmind:.2f}")
        print(f"  - Taux de succès moyen: {avg_success_deepmind:.1f}%")
        
        print(f"\nÉgalités: {wins_tie}/{NUM_SCENARIOS}")
        
        print("\n" + "="*70)
        if wins_deepmind > wins_sb3:
            print("🏆 CHAMPION GLOBAL: DQN DEEPMIND (Custom)")
        elif wins_sb3 > wins_deepmind:
            print("🏆 CHAMPION GLOBAL: SB3 DQN")
        else:
            print("🤝 ÉGALITÉ PARFAITE")
        print("="*70)
    
    end_time_total = time.time()
    print(f"\nTemps d'exécution total: {end_time_total - start_time_total:.2f} secondes")
    print("EXPÉRIENCE TERMINÉE AVEC SUCCÈS!")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()

