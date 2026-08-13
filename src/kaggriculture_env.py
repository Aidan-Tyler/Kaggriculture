import numpy as np
from enum import Enum
import gymnasium as gym
from gymnasium.spaces import Dict,Discrete, Box
from kaggle_environments import make

farmer_actions = {
    0: "PASS",
    1: "PICKUP",
    2: "PLACE",
    3: "DROP",
    4: "PLANT",
    5: "WATER",
    6: "HARVEST",
    7: "FERTILIZE",
    8: "BUILD_COOP",
    9: "BUILD_PASTURE",
    10: "FEED",
    11: "COLLECT_FERTILIZER",
    12: "CARE",
    13: "DIG"
}
hand_actions = {
    0: "PASS",
    1: "PICKUP",
    2: "PLACE",
    3: "DROP",
    4: "PLANT",
    5: "WATER",
    6: "HARVEST",
    7: "FERTILIZE",
    8: "BUILD_COOP",
    9: "BUILD_PASTURE",
    10: "FEED",
    11: "COLLECT_FERTILIZER",
    12: "CARE",
    13: "DIG"
}

market_actions = {
    0: "BUY_SEED",
    1: "BUY_PRODUCT",
    2: "BUY_ANIMAL",
    3: "SELL",
    4: "HIRE",
    5: "BUY_LAND"
}

    

class WorldEnv(gym.Env):
    def __init__(self):
        super(WorldEnv, self).__init__()
        # Initialize Kaggle Environment
        kaggle_env = make("kaggriculture", debug = True)
        self.env = kaggle_env.train([None, "random"])
        self.columns = kaggle_env.configuration.
        self.trainer = None
        
        # Define Gymnasium Action Space
        self.action_space = Dict(
            {
                "farmer": Discrete(14),
                "hands": Discrete(14),
                "market": Discrete(6)
            }
        )
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Train against a built-in agent (e.g. "random")
        self.trainer = self.kaggle_env.train([None, "random"])
        
        # Kaggle reset returns raw Kaggle observation
        kaggle_obs = self.trainer.reset()
        
        gym_obs = self._process_obs(kaggle_obs)
        return gym_obs, {}
    
    def step(self, action):
        # 1. Convert Gym Dict action into format Kaggle engine understands
        kaggle_action = self._format_action_for_kaggle(action)
        
        # 2. Step the Kaggle trainer engine
        kaggle_obs, reward, done, info = self.trainer.step(kaggle_action)
        
        # 3. Format observation + action mask for next step
        gym_obs = self._process_obs(kaggle_obs)
        
        terminated = done
        truncated = False
        
        return gym_obs, reward, terminated, truncated, info
    
    def _process_obs(self, raw_obs):
        player = raw_obs["player"]
        me = raw_obs["farms"][player]
        step = raw_obs["step"] / 720
        day = raw_obs["day", 0] / 30
        hour = raw_obs["hour", 0] / 24
        
        farms = raw_obs.get("farms", [{}, {}])
        
        #My farm observation fields
        my_money = me["money"]
        my_tiles = me["tiles"]
        my_farmer = me["farmer"]
        my_farmer_x, my_farmer_y = my_farmer[0] / 10.0, my_farmer[1] / 10.0
        my_hands = my_farm.get("hands", 0)
        my_hires_today = my_farm.get("hires_today", 0) / 10.0
        my_quads = my_farm.get("unlocked_quadrants", [])
        quad_nw = 1.0 if "NW" in my_quads else 0.0
        quad_ne = 1.0 if "NE" in my_quads else 0.0
        quad_sw = 1.0 if "SW" in my_quads else 0.0
        quad_se = 1.0 if "SE" in my_quads else 0.0
        
        #Enemy farm observation fields
        enemy_farm = farms[1 - player_idx] if len(farms) > (1 - player_idx) else {}
        enemy_money = enemy_farm.get("money", 0) / 10000.0
        enemy_tiles = enemy_farm.get("tiles", 0)
        enemy_farmer = enemy_farm.get("farmer", [0,0])
        enemy_farmer_x, enemy_farmer_y = enemy_farmer[0] / 10.0, enemy_farmer[1] / 10.0
        enemy_hands = enemy_farm.get("hands", 0)
        enemy_hires_today = enemy_farm.get("hires_today", 0) / 10.0
        enemy_quads = enemy_farm.get("unlocked_quadrants", [])
        enemy_quad_nw = 1.0 if "NW" in enemy_quads else 0.0
        enemy_quad_ne = 1.0 if "NE" in enemy_quads else 0.0
        enemy_quad_sw = 1.0 if "SW" in enemy_quads else 0.0
        enemy_quad_se = 1.0 if "SE" in enemy_quads else 0.0
        
        #Private obersvation fields
        private_obs = raw_obs.get("private", {})
        shed_inv = private_obs.get("shed", {})
        seeds = private_obs.get("seeds", {})
        inventories = private_obs.get("inventories", 0)
        
        #Market observation fields
        market_obs = raw_obs.get("market", {})
        market_inv = market_obs.get("inventory", {})
        prices = market_obs.get("prices", {})
        
        #Town observations
        town_obs = raw_obs.get("town", {})
        shops = town_obs.get("unlocked_shops", [])
        
        feature_vector = np.array([
            step, day, hour,
            my_money, my_tiles, my_farmer_x, my_farmer_y, my_hands, my_hires_today,
            quad_nw, quad_ne, quad_sw, quad_se,
            enemy_money, enemy_tiles, enemy_farmer_x, enemy_farmer_y, enemy_hands, enemy_hires_today,
            enemy_quad_nw, enemy_quad_ne, enemy_quad_sw, enemy_quad_se,
            inventories,
            market_inv, prices,
            shops
            ])
        
        return feature_vector
    
    def _get_action_mask(self, gym_obs):
        """
        Calculates valid actions given observation
        """
        farmer_mask = np.ones(14, dtype=np.int8)
        hands_mask = np.ones(2, dtype=np.int8)
        market_mask = np.ones(6, dtype=np.int8)
        
        
        
        
        