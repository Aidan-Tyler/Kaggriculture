import gymnasium as gym
from gymnasium import Env
from gymnasium.spaces import Discrete, Box

from kaggle_environments import make

import numpy as np
import random
import os


class KaggricultureGymEnv(gym.Env):
    def __init__(self):
        super().__init__()
        
        # Kaggle Environment
        self.env = make("kaggriculture", debug = True)
        
        # Basline agent
        self.trainer = self.env.train([None, "random"])
        
        # Entity Dict
        self.entity = {
            0: "farmer",
            1: "hands",
            2: "market"
        }
        
        # Farmer and hand action dict
        self.farmer_action = {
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
        
        # Market action dict
        self.market_action = {
            0: "BUY_SEED",
            1: "BUY_PRODUCT",
            2: "BUY_ANIMAL",
            3: "SELL",
            4: "HIRE",
            5: "BUY_LAND"
        }
        self.action_space = Discrete(len(self.farmer_action))
        self.observation_space = Box(low = 0.0, high = np.inf, shape = (12,), dtype = np.float32)
        
    def step(self, action):
        kaggle_action = self._translate_action(action)
        obs, reward, done, info = self.trainer.step(kaggle_action)
        gym_obs = self._extract_features(obs)
        terminated = bool(done)
        truncated = False
        return gym_obs, float(reward), terminated, truncated, info
    
    def reset(self, seed = None, options = None):
        super().reset(seed = seed)
        raw_obs = self.trainer.reset()
        gym_obs = self._extract_features(raw_obs)
        return gym_obs, {}
    
    def _translate_action(self, macro_action):
        target_x = macro_action % 10
        target_y = macro_action // 10

        farmer_pos = self.current_raw_obs["farms"][self.player_idx]["farmer"]
        
        self.grid_map.update_from_obs(
            my_tiles = self.current_raw_obs["farms"][self.player_idx]["tiles"],
            hands_positions = self.current_raw_obs["farms"][self.player_idx]["hands"]
        )
        
        
            
        
    def _extract_features(self, raw_obs):
        player_idx = raw_obs.get("player", 0)
        step = raw_obs.get("step", 0) / 720
        day = raw_obs.get("day", 0) / 7
        hour = raw_obs.get("hour", 0) / 24
        
        farms = raw_obs.get("farms", [{}, {}])
        
        #My farm observation fields
        my_farm = farms[player_idx] if len(farms) > player_idx else {}
        my_money = my_farm.get("money", 0) / 10000.0
        my_tiles = my_farm.get("tiles", 0)
        my_farmer = my_farm.get("farmer", [0,0])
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
    
    
        

        