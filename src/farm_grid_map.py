import heapq
import numpy as np

class FarmGridMap:
    def __init__(self, size = 10):
        self.size = size
        self.grid = np.zeros((size, size), dtype = int)
        self.navigated_to = np.zeros((size, size), dtype = int)
        
    def update_from_obs(self, my_tiles):
        self.grid.fill(0)
        
        for y in range(len(my_tiles)):
            for x in range(len(my_tiles[y])):
                tile = my_tiles[y][x]
                if tile == "LOCKED":
                    self.grid[y][x] = 1
    
    def is_walkable(self, x, y):
        return 0<=x<self.size and 0<=y<self.size and self.grid[y][x] == 0
    
    def get_next_direction(grid_map, start, target):
        if start == target:
            return "PASS"
        
        sx, sy = start
        tx, ty = target
        
        open_set = [(0 + abs(sx - tx) + abs(sy - ty), (sx, sy), [])]
        visited = set()
        
        directions = {
        "NORTH": (0, -1),
        "SOUTH": (0, 1),
        "EAST": (1, 0),
        "WEST": (-1, 0)
        }
        
        while open_set:
            _, (cx, cy), path = heapq.heappop(open_set)
            if (cx, cy) in visited:
                continue
            visited.append((cx, cy))
            
            if (cx, cy) == (tx, ty):
                return path[0] if path else "PASS"

            for dir_name, (dx, dy) in directions.items():
                nx, ny = cx + dx, cy + dy
                if grid_map.is_walkable(nx, ny) or (nx, ny) == (tx, ty):
                    f_score = len(path) + 1 + abs(nx - tx) + abs(ny - ty)
                    heapq.heappush(open_set, (f_score, (nx, ny), path + [dir_name]))
        
        return "PASS"
            
            