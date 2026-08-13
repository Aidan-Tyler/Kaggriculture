import numpy as np
import gymnasium as gym
from gymnasium.spaces import MultiBinary, MultiDiscrete, Box, Dict
from kaggle_environments import make

MAX_DAYS = 30
TURNS_PER_DAY = 24
UNIT_VERBS = 18    
MARKET_VERBS = 7
MAX_MONEY = 1000000
GRID_H, GRID_W = 10, 10
NUM_ITEMS = 12
NUM_SHOPS = 8
MAX_QTY = 100
MAX_HANDS = 12
TILE_FEATURES = 9

# Mapping for strings to integer IDs
ITEM_MAP = {"WHEAT": 0, "CARROT": 1, "TOMATO": 2, "STRAWBERRY": 3, "MELON": 4, "EGG": 5, "MILK": 6, "WOOL": 7, "FERTILIZER": 8}
SHOP_MAP = {"BAKERY": 0, "PIZZA_SHOP": 1, "BRUNCH_SPOT": 2, "YARN_STORE": 3, "ICE_CREAM_SHOP": 4, "PET_CAFE": 5, "SMOOTHIE_SHOP": 6, "FARMERS_MARKET": 7}
ANIMAL_MAP = {None: 0, "GOOSE": 1, "COW": 2, "SHEEP": 3}
UNIT_VERBS_LIST = [
    "PASS", "NORTH", "SOUTH", "EAST", "WEST", 
    "PICKUP", "PLACE", "DROP", "PLANT", "WATER", 
    "HARVEST", "FERTILIZE", "BUILD_COOP", "BUILD_PASTURE", 
    "FEED", "COLLECT_FERTILIZER", "CARE", "DIG"
]
ITEMS = [
    "WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON", 
    "EGG", "MILK", "WOOL", "FERTILIZER", 
    "COW", "GOOSE", "SHEEP"
]
MARKET_VERBS_LIST = [
    "PASS", "BUY_SEED", "BUY_PRODUCT", "BUY_ANIMAL", 
    "SELL", "HIRE", "BUY_LAND"
]

def decode_market_action(action_array):
    verb_idx, item_idx, qty = action_array
    verb = MARKET_VERBS_LIST[verb_idx]
    item = ITEMS[item_idx]
    
    if verb in ["PASS", "HIRE", "BUY_LAND"]:
        return [verb]
    elif verb in ["BUY_SEED", "BUY_PRODUCT", "BUY_ANIMAL", "SELL"]:
        return [verb, item, max(1, int(qty))]
    return ["PASS"]

def decode_unit_action(action_array):
    verb_idx = action_array[0]
    item_idx = action_array[1]
    qty = action_array[2]
    
    verb = UNIT_VERBS_LIST[verb_idx]
    item = ITEMS[item_idx]
    
    if verb in ["NORTH", "SOUTH", "EAST", "WEST", "PASS", "DROP", 
        "WATER", "HARVEST", "FERTILIZE", "BUILD_COOP", 
        "BUILD_PASTURE", "FEED", "COLLECT_FERTILIZER", "CARE", "DIG"]:
        return [verb]
    elif verb in ["PLANT"]:
        return [verb, item]
    elif verb in ["PICKUP", "PLACE"]:
        safe_qty = max(1, int(qty))
        return [verb, item, safe_qty]
    
    return ["PASS"]
        
class WorldEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.kaggle_env = make("kaggriculture", debug = True)
        self.env = self.kaggle_env.train([None, "random"])
        
        
        flat_nvec = [UNIT_VERBS, NUM_ITEMS, MAX_QTY]
        for _ in range(MAX_HANDS):
            flat_nvec.extend([UNIT_VERBS, NUM_ITEMS, MAX_QTY])
        flat_nvec.extend([MARKET_VERBS, NUM_ITEMS, MAX_QTY])
        self.action_space = MultiDiscrete(flat_nvec)
        
        
        
        self.spec = None
        self.metadata = None
        
        self.observation_space = Dict({
            # --- Global State ---
            # [player_id, step, day, hour]
            "global": Box(low=0, high=MAX_DAYS * TURNS_PER_DAY, shape=(4,), dtype=np.int32),
            
            # --- Farm Stats (My Farm, Opponent Farm) ---
            # [money, hires_today]
            "farm_stats": Box(low=0, high=MAX_MONEY, shape=(2,2), dtype=np.int32),
            
            # --- Tiles ---
            # PyTorch expects (Channels, Height, Width). 
            # We use 2 players * 5 features = 10 channels.
            "tiles": Box(low=-1, high=1000, shape=(2 * TILE_FEATURES, GRID_H, GRID_W), dtype=np.int32),
            
            # --- Unit Positions (Farmer + Hands) ---
            # Shape: (2 players, 1 farmer + MAX_HANDS, 2 coordinates (x,y))
            "positions": Box(low=-1, high=max(GRID_H, GRID_W), shape=(2, 1 + MAX_HANDS, 2), dtype=np.int32),
            
            # --- Quadrants (My Farm, Opponent Farm) ---
            # 4 booleans per player (NW, NE, SW, SE)
            "quadrants": MultiBinary((2, 4)),
            
            # --- Private Inventory (Me Only) ---
            "shed": Box(low=0, high=10000, shape=(NUM_ITEMS,), dtype=np.int32),
            "seeds": Box(low=0, high=10000, shape=(NUM_ITEMS,), dtype=np.int32),
            
            # Inventories carried by units: (1 farmer + MAX_HANDS, NUM_ITEMS)
            "unit_inventories": Box(low=0, high=MAX_QTY, shape=(1 + MAX_HANDS, NUM_ITEMS), dtype=np.int32),
            
            # --- Market & Town ---
            # Shape: (NUM_ITEMS, 2) -> Column 0: Inventory count, Column 1: Price
            "market": Box(low=0, high=10000, shape=(NUM_ITEMS, 2), dtype=np.int32),
            
            # Array of currently active shop IDs, padded to NUM_SHOPS
            "town": Box(low=0, high=NUM_SHOPS, shape=(NUM_SHOPS,), dtype=np.int32),
        })
    
    
    
    def translate_observation(self, raw_obs):
        me = raw_obs["player"]
        opp = 1 - me
        farm_order = [me, opp]
        
        # Tiles Tensor
        tiles_tensor = np.zeros((2 * TILE_FEATURES, GRID_H, GRID_W), dtype=np.int32)
        
        for i, p_idx in enumerate(farm_order):
            farm_tiles = raw_obs["farms"][p_idx]["tiles"]
            ch_offset = i * TILE_FEATURES

            for y in range(GRID_H):
                for x in range(GRID_W):
                    cell = farm_tiles[y][x]
                    if cell == "LOCKED":
                        tiles_tensor[ch_offset + 0][y][x] = 1
                    elif isinstance(cell, dict):
                        kind = cell.get("kind")
                        if kind == "PLANT":
                            tiles_tensor[ch_offset + 0, y, x] = 2
                            tiles_tensor[ch_offset + 1, y, x] = ITEM_MAP.get(cell["crop"], 0)
                            tiles_tensor[ch_offset + 2, y, x] = cell.get("planted_day", 0)
                            tiles_tensor[ch_offset + 3, y, x] = 1 if cell.get("watered_today") else 0
                            tiles_tensor[ch_offset + 4, y, x] = cell.get("consecutive_unwatered", 0)
                            tiles_tensor[ch_offset + 5, y, x] = cell.get("yield_units", 0)
                            tiles_tensor[ch_offset + 6, y, x] = cell.get("fertilized_until_day", -1)
                        elif kind == "WEED":
                            tiles_tensor[ch_offset + 0, y, x] = 3
                        elif kind == "COOP" or kind == "PASTURE":
                            tiles_tensor[ch_offset + 0, y, x] = 4
                            tiles_tensor[ch_offset + 1, y, x] = ANIMAL_MAP.get(cell["animal"], 0)
                            tiles_tensor[ch_offset + 2, y, x] = cell.get("placed_day",0)
                            tiles_tensor[ch_offset + 3, y, x] = cell.get("yield_units", 0)
                            tiles_tensor[ch_offset + 4, y, x] = 1 if cell.get("fed_today") else 0
                            tiles_tensor[ch_offset + 5, y, x] = cell.get("consecutive_unfed", 0)
                            tiles_tensor[ch_offset + 6, y, x] = 1 if cell.get("cared_today") else 0
                            tiles_tensor[ch_offset + 7, y, x] = 1 if cell.get("fertilizer_available") else 0
                            tiles_tensor[ch_offset + 8, y, x] = cell.get("pending_care_bonus", 0)
        
        # Unit Positions
        positions = np.full((2, 1 + MAX_HANDS, 2), -1, dtype=np.int32)
        for i, p_idx in enumerate(farm_order):
            farm = raw_obs["farms"][p_idx]
            positions[i, 0] = farm["farmer"]
            
            for h_idx, hand_pos in enumerate(farm.get("hands", [])):
                if h_idx < MAX_HANDS:
                    positions[i, h_idx + 1] = hand_pos
        
        # Market Array
        market_array = np.zeros((NUM_ITEMS, 2), dtype=np.int32)
        for item_str, qty in raw_obs["market"]["inventory"].items():
            market_array[ITEM_MAP[item_str], 0] = qty
        for item_str, price in raw_obs["market"]["prices"].items():
            market_array[ITEM_MAP[item_str], 1] = price
        
        # Shed Array
        shed_array = np.zeros(NUM_ITEMS, dtype=np.int32)
        for item, qty in raw_obs["private"]["shed"].items():
            shed_array[ITEM_MAP.get(item, 0)] = qty
        
        # Seed Array
        seeds_array = np.zeros(NUM_ITEMS, dtype=np.int32)
        for item, qty in raw_obs["private"]["seeds"].items():
            seeds_array[ITEM_MAP.get(item, 0)] = qty
            
        # Parse Town Shops
        town_array = np.zeros(NUM_SHOPS, dtype=np.int32)
        for i, shop_str in enumerate(raw_obs["town"]["unlocked_shops"]):
            if i< NUM_SHOPS:
                town_array[i] = SHOP_MAP.get(shop_str, 0)
        
        # Final Dict matching the observation_space
        return {
            "global": np.array([me, raw_obs["step"], raw_obs["day"], raw_obs["hour"]], dtype = np.int32),
            "farm_stats": np.array([
                [raw_obs["farms"][me]["money"], raw_obs["farms"][me]["hires_today"]],
                [raw_obs["farms"][opp]["money"], raw_obs["farms"][opp]["hires_today"]]
            ], dtype=np.int32),
            "tiles": tiles_tensor,
            "positions": positions,
            "quadrants": np.zeros((2,4), dtype = np.int8),
            "shed": shed_array,
            "seeds": seeds_array,
            "unit_inventories": np.zeros((1 + MAX_HANDS, NUM_ITEMS), dtype=np.int32),
            "market": market_array,
            "town": town_array      
        }
       
    def step(self, action):
        money_before = self.current_money()
        farmer_action = decode_unit_action(action[0:3])
        
        hands_action = []
        idx = 3
        for _ in range(MAX_HANDS):
            hand_arr = action[idx : idx+3]
            hands_action.append(decode_unit_action(hand_arr))
            idx += 3
            
        market_action = decode_market_action(action[idx : idx+3])
        
        kaggle_action = {
            "farmer": farmer_action,
            "hands": hands_action,
            "market": market_action
        }
        
        raw_output, kaggle_reward, done, info = self.env.step([kaggle_action])
        
        if isinstance(raw_output, list):
            self.current_raw_obs = raw_output[0].observation
        else:
            self.current_raw_obs = raw_output
        
        money_after = self.current_money()
        reward = float(money_after - money_before)
        
        # Reward for taking productive action
        if farmer_action[0] in ["PLANT", "WATER", "FEED", "CARE", "HARVEST"]:
            reward += 0.2
        if farmer_action[0] == "DIG":
            reward -= 0.1
        if farmer_action[0] == "PASS":
            reward -= 0.1
        
        # Reward at end of game
        if done:
            opp_money = self.current_raw_obs["farms"][1 - self.player_idx]["money"]
            if money_after > opp_money:
                reward += 500.0
            elif money_after < opp_money:
                reward -= 500.0
        
        obs = self.translate_observation(self.current_raw_obs)
        return obs, float(reward), done, False, info
       
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        raw_output = self.env.reset()

        if isinstance(raw_output, list):
            self.current_raw_obs = raw_output[0].observation
        else:
            self.current_raw_obs = raw_output 
            
        self.player_idx = self.current_raw_obs["player"]
        
        obs = self.translate_observation(self.current_raw_obs)
        return obs, {}
    
    def action_masks(self):
        mask = []
        
        # 1. Farmer Verbs
        farmer_verb_mask = [True] * 18
        pos = self.current_farmer_position()
        
        if pos[1] == 0:
            farmer_verb_mask[1] = False  # Block NORTH
        if pos[1] == 9:
            farmer_verb_mask[2] = False  # Block SOUTH
        if pos[0] == 9:
            farmer_verb_mask[3] = False  # Block EAST
        if pos[0] == 0:
            farmer_verb_mask[4] = False  # Block WEST
            
        mask.extend(farmer_verb_mask)
        
        # 2. Farmer Items and Quantities (pad with True)
        mask.extend([True] * NUM_ITEMS)
        mask.extend([True] * MAX_QTY)
        
        # 3. Hands (pad with True)
        for _ in range(MAX_HANDS):
            mask.extend([True] * 18)
            mask.extend([True] * NUM_ITEMS)
            mask.extend([True] * MAX_QTY)
            
        # 4. Market (pad with True)
        mask.extend([True] * MARKET_VERBS)
        mask.extend([True] * NUM_ITEMS)
        mask.extend([True] * MAX_QTY)
        
        return np.array(mask, dtype=bool)
        
    def current_money(self):
        return self.current_raw_obs["farms"][self.player_idx]["money"]
    def current_farmer_position(self):
        return self.current_raw_obs["farms"][self.player_idx]["farmer"]
    
    
        