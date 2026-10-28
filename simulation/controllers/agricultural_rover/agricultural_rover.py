from controller import Robot

robot = Robot()
timestep = int(robot.getBasicTimeStep())

print("Agricultural Rover: Stability Test")

motor_names = [
    "front_left_wheel",
    "front_right_wheel",
    "rear_left_wheel",
    "rear_right_wheel"
]

motors = {}

for name in motor_names:
    motors[name] = robot.getDevice(name)
    motors[name].setPosition(float("inf"))
    motors[name].setVelocity(0.0)

# GPS is optional, but useful for checking stability.
gps = robot.getDevice("rover_gps")
if gps:
    gps.enable(timestep)

def set_speed(left, right):
    motors["front_left_wheel"].setVelocity(left)
    motors["rear_left_wheel"].setVelocity(left)
    motors["front_right_wheel"].setVelocity(right)
    motors["rear_right_wheel"].setVelocity(right)

print("Waiting for the rover to settle...")

# Keep the rover stationary for 2 seconds.
set_speed(0.0, 0.0)
for _ in range(int(2000 / timestep)):
    if robot.step(timestep) == -1:
        raise SystemExit

if gps:
    print("Position before movement:", gps.getValues())

print("Moving slowly forward...")

# Move slowly for 1 second only.
set_speed(0.3, 0.3)
for _ in range(int(1000 / timestep)):
    if robot.step(timestep) == -1:
        raise SystemExit

set_speed(0.0, 0.0)

print("Rover stopped.")

if gps:
    print("Final GPS position:", gps.getValues())

# Remain stopped so the simulation does not restart repeatedly.
while robot.step(timestep) != -1:
    set_speed(0.0, 0.0)