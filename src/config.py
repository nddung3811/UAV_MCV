# Global configuration parameters

SEED = 0
MAX_GEN = 200
POP_SIZE = 200
CROSS_PROB = 0.9
MUT_PROB = 0.2

# Problem constants (default for point3.mat)
N_POINT = 20
N_VEHICLE = 3
START_POINT = (300, 300)

# Legacy model: MCVs may reach their first appointment before the UAV horizon.
# Use "depot_at_zero" to require all MCVs to depart the depot at time zero.
MCV_START_POLICY = "prepositioned"

INSTANCE = "data/point3.mat"   # hoặc "data/point4.mat", "data/point5.mat"
